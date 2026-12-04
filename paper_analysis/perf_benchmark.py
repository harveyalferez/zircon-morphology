#!/usr/bin/env python
"""Performance benchmark for the detrital-zircon pipeline.

Runs the UNMODIFIED pipeline scripts (align -> extract -> cluster -> report) end
to end and measures, per stage, the wall-clock time, peak resident memory (RAM),
mean CPU utilisation, and peak GPU memory. It also runs an in-process
microbenchmark of the DINOv3 embedding to report the per-grain forward-pass cost.

Nothing in the zircon project is modified: the real scripts and input data are
read from ZIRCON_SRC, but a throwaway working directory with its own paths.py
redirects every OUTPUT into a temporary folder. Results are written to
perf_results.json and two figures (fig_perf_time.pdf, fig_perf_mem.pdf).

Run from paper_analysis/ with the tool's Python environment (needs psutil):
    python perf_benchmark.py            # full benchmark
    python perf_benchmark.py --figures  # figures only, from output/perf_results.json
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
HERE = Path(__file__).resolve().parent
ZIRCON_SRC = HERE.parent                      # repository root (the tool)
# The tool's Python environment and DINOv3 locations, read from its paths.py under a
# private module name, so that the benchmark workspace's own paths.py (which
# redirects every output) is the one the pipeline modules import.
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("_tool_paths", ZIRCON_SRC / "paths.py")
_tool_paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tool_paths)
PY = _tool_paths.PYTHON_ENV
DINOV3_REPO = _tool_paths.DINOV3_REPO
DINOV3_WEIGHTS = _tool_paths.DINOV3_WEIGHTS

# Same output convention as common.py (not imported here, see above).
RESULTS = Path(os.environ.get("PAPER_ANALYSIS_OUT", HERE / "output")).resolve()
FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

# Throwaway workspace (deletable after the run); override with BENCH_DIR.
BENCH = Path(os.environ.get("BENCH_DIR", RESULTS / "perf_bench")).resolve()
OUT = BENCH / "out"
SAMPLE_DT = 0.1                       # resource-sampling period (s)

SCRIPTS = ["paths.py", "align_by_points.py", "extract_zircon_images.py",
           "cluster_zircons.py", "make_report.py"]

PATHS_PY = f'''from pathlib import Path
BASE = Path(__file__).resolve().parent
SRC  = Path(r"{ZIRCON_SRC}")
SEM_DIR       = SRC / "SEM_images"
MOSAIC_DIR    = SRC / "scans_and_mosaics" / "mosaics"
DATA_DIR      = SRC / "scans_and_mosaics" / "scancsv"
ALIGNMENT_CSV = SRC / "alignment.csv"
REGIONS_CSV   = SRC / "regions.csv"
_OUT = BASE / "out"
ALIGNED_SEM_DIR     = _OUT / "aligned_sem_points"
CROPS_SEM_DIR       = _OUT / "image_per_marked_zircon"
CROPS_OPTICAL_DIR   = _OUT / "image_per_marked_zircon_mosaic"
CLUSTERS_DIR        = _OUT / "image_clusters"
CLUSTERS_REGION_DIR = _OUT / "image_clusters_per_region"
REPORT_PDF          = _OUT / "cluster_report.pdf"
PYTHON_ENV     = Path(r"{PY}")
DINOV3_REPO    = Path(r"{DINOV3_REPO}")
DINOV3_WEIGHTS = Path(r"{DINOV3_WEIGHTS}")
'''


def gpu_mem_used_mb():
    """Total GPU memory currently in use (MiB), or 0 if nvidia-smi is absent."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used",
             "--format=csv,noheader,nounits"], text=True, timeout=5)
        return float(out.strip().splitlines()[0])
    except Exception:
        return 0.0


def gpu_util_pct():
    """Instantaneous GPU utilization (%), or None if nvidia-smi is absent."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits"], text=True, timeout=5)
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


class GpuUtilSampler(threading.Thread):
    """Background sampler of GPU utilization (%) via nvidia-smi."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop = False
        self.samples = []

    def run(self):
        while not self.stop:
            u = gpu_util_pct()
            if u is not None:
                self.samples.append(u)
            # The nvidia-smi query latency itself paces the loop.


class Sampler(threading.Thread):
    """Background sampler of a process tree's RAM/CPU and the GPU's memory."""

    def __init__(self, pid, gpu_baseline):
        super().__init__(daemon=True)
        self.pid = pid
        self.gpu_baseline = gpu_baseline
        self.stop = False
        self.peak_rss = 0.0            # bytes
        self.cpu_samples = []          # percent (summed over the tree)
        self.peak_gpu = 0.0            # MiB above baseline

    def run(self):
        try:
            root = psutil.Process(self.pid)
        except psutil.NoSuchProcess:
            return
        procs = {}
        while not self.stop:
            rss = 0.0
            cpu = 0.0
            try:
                tree = [root] + root.children(recursive=True)
            except psutil.NoSuchProcess:
                tree = []
            for p in tree:
                try:
                    rss += p.memory_info().rss
                    if p.pid not in procs:
                        procs[p.pid] = p
                        p.cpu_percent(None)          # prime
                    cpu += p.cpu_percent(None)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            self.peak_rss = max(self.peak_rss, rss)
            if cpu > 0:
                self.cpu_samples.append(cpu)
            self.peak_gpu = max(self.peak_gpu, gpu_mem_used_mb() - self.gpu_baseline)
            time.sleep(SAMPLE_DT)


def measure_subprocess(cmd, cwd, log_path):
    """Run cmd, sampling resources; return metrics dict."""
    gpu0 = gpu_mem_used_mb()
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen([str(c) for c in cmd], cwd=str(cwd),
                                stdout=log, stderr=subprocess.STDOUT)
        smp = Sampler(proc.pid, gpu0)
        smp.start()
        proc.wait()
        smp.stop = True
        smp.join()
    dt = time.perf_counter() - t0
    return {
        "wall_s": round(dt, 2),
        "peak_ram_gb": round(smp.peak_rss / 2**30, 3),
        "mean_cpu_pct": round(float(np.mean(smp.cpu_samples)) if smp.cpu_samples else 0.0, 1),
        "peak_gpu_gb": round(max(0.0, smp.peak_gpu) / 1024.0, 3),
        "returncode": proc.returncode,
    }


def setup_bench():
    if BENCH.exists():
        shutil.rmtree(BENCH)
    OUT.mkdir(parents=True, exist_ok=True)
    for s in SCRIPTS:
        shutil.copy2(ZIRCON_SRC / s, BENCH / s)
    (BENCH / "paths.py").write_text(PATHS_PY)     # override the copied paths.py


def count_grains(crops_dir):
    return sum(1 for _ in crops_dir.glob("*/*.png"))


def embedding_microbench(crops_dir):
    """Time DINOv3 segmentation + embedding in-process on the real crops."""
    sys.path.insert(0, str(BENCH))
    import importlib
    cz = importlib.import_module("cluster_zircons")

    all_paths = sorted(crops_dir.glob("*/*.png"))
    # Stage: empty-black filter + pointed-grain isolation (segmentation).
    t0 = time.perf_counter()
    survivors = [p for p in all_paths if not cz.crop_is_empty(p)]
    imgs, kept = [], []
    for p in survivors:
        img, frac = cz.isolate_pointed_grain(p, dark=False)
        if frac >= cz.MIN_GRAIN_FRAC:
            imgs.append(img); kept.append(p)
    t_seg = time.perf_counter() - t0

    # Stage: DINOv3 forward pass (includes one-time model load). Peak GPU memory
    # is read from torch (the true allocation) because nvidia-smi cannot resolve
    # it under the GB10's unified memory; GPU utilization is sampled separately.
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    util = GpuUtilSampler(); util.start()
    t0 = time.perf_counter()
    emb, backbone = cz.embed_images(imgs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        gpu_gb = torch.cuda.max_memory_allocated() / 2**30
    else:
        gpu_gb = 0.0
    t_embed = time.perf_counter() - t0
    util.stop = True; util.join()
    gpu_util_peak = round(max(util.samples), 1) if util.samples else 0.0

    n = len(imgs)
    return {
        "n_crops": len(all_paths),
        "n_grains": n,
        "backbone": backbone,
        "seg_s": round(t_seg, 2),
        "seg_ms_per_crop": round(1000 * t_seg / max(1, len(all_paths)), 2),
        "embed_s": round(t_embed, 2),
        "embed_ms_per_grain": round(1000 * t_embed / max(1, n), 2),
        "embed_grains_per_s": round(n / t_embed, 1),
        "embed_peak_gpu_gb": round(gpu_gb, 3),
        "embed_gpu_util_peak_pct": gpu_util_peak,
    }, emb, kept


def make_figures(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = results["stages"]
    order = ["align", "extract", "cluster_global", "cluster_region", "report"]
    labels = {"align": "1. Align", "extract": "2. Extract\ncrops",
              "cluster_global": "3. Cluster\n(global)",
              "cluster_region": "4. Cluster\n(per region)", "report": "5. Report"}
    names = [labels[k] for k in order]
    times = [stages[k]["wall_s"] for k in order]
    ram = [stages[k]["peak_ram_gb"] for k in order]
    cores = [stages[k]["mean_cpu_pct"] / 100.0 for k in order]

    blue, orange = "#1f77b4", "#ff7f0e"

    # ---- Figure 1: wall-clock time per stage ----
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bars = ax.bar(names, times, color=blue, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Wall-clock time (s)")
    ax.set_title(f"Per-stage run time (full pipeline, {results['n_mounts']} mounts, "
                 f"total {results['total_wall_s']:.0f} s)")
    ax.grid(axis="y", ls=":", alpha=0.5)
    for b, t in zip(bars, times):
        ax.text(b.get_x() + b.get_width() / 2, t, f"{t:.0f}s",
                ha="center", va="bottom", fontsize=9)
    ax.margins(y=0.16)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_perf_time.pdf")
    plt.close(fig)

    # ---- Figure 2: peak RAM and CPU utilization per stage ----
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.8, 3.2))
    b1 = axa.bar(names, ram, color=blue, edgecolor="black", linewidth=0.5)
    axa.set_ylabel("Peak RAM (GB)")
    axa.set_title("(a) Peak resident memory")
    axa.grid(axis="y", ls=":", alpha=0.5); axa.margins(y=0.16)
    for b, v in zip(b1, ram):
        axa.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8)
    b2 = axb.bar(names, cores, color=orange, edgecolor="black", linewidth=0.5)
    axb.set_ylabel("Mean CPU utilization (cores)")
    axb.set_title("(b) CPU parallelism")
    axb.grid(axis="y", ls=":", alpha=0.5); axb.margins(y=0.16)
    for b, v in zip(b2, cores):
        axb.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=8)
    for ax in (axa, axb):
        for lab in ax.get_xticklabels():
            lab.set_fontsize(7)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_perf_mem.pdf")
    plt.close(fig)


def main():
    assert ZIRCON_SRC.exists(), ZIRCON_SRC
    gpu_name = ""
    try:
        gpu_name = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True).strip().splitlines()[0]
    except Exception:
        pass

    print(f"[bench] workspace: {BENCH}")
    setup_bench()
    logs = BENCH / "logs"; logs.mkdir(exist_ok=True)
    stages = {}

    print("[bench] stage 1/5: align ...")
    stages["align"] = measure_subprocess(
        [PY, "align_by_points.py"], BENCH, logs / "align.log")

    print("[bench] stage 2/5: extract crops ...")
    stages["extract"] = measure_subprocess(
        [PY, "extract_zircon_images.py"], BENCH, logs / "extract.log")

    crops_dir = OUT / "image_per_marked_zircon"
    n_grains_crops = count_grains(crops_dir)

    print("[bench] stage 3/5: cluster (global) ...")
    stages["cluster_global"] = measure_subprocess(
        [PY, "cluster_zircons.py", "--modality", "sem",
         "--input", str(crops_dir), "--output", str(OUT / "image_clusters")],
        BENCH, logs / "cluster_global.log")

    print("[bench] stage 4/5: cluster (per region) ...")
    stages["cluster_region"] = measure_subprocess(
        [PY, "cluster_zircons.py", "--modality", "sem", "--per-region",
         "--input", str(crops_dir),
         "--output", str(OUT / "image_clusters_per_region")],
        BENCH, logs / "cluster_region.log")

    print("[bench] stage 5/5: report ...")
    stages["report"] = measure_subprocess(
        [PY, "make_report.py"], BENCH, logs / "report.log")

    print("[bench] microbenchmark: DINOv3 embedding ...")
    micro, _emb, _paths = embedding_microbench(crops_dir)

    total = round(sum(s["wall_s"] for s in stages.values()), 2)
    results = {
        "gpu": gpu_name,
        "n_mounts": len(list((Path(ZIRCON_SRC) / "scans_and_mosaics" / "scancsv").glob("*.scancsv"))),
        "n_grain_crops": n_grains_crops,
        "total_wall_s": total,
        "stages": stages,
        "embedding_microbench": micro,
    }
    (RESULTS / "perf_results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    make_figures(results)
    print(f"[bench] wrote {RESULTS / 'perf_results.json'} and figures to {FIGURES}")
    print(f"[bench] you may delete the workspace: {BENCH}")


if __name__ == "__main__":
    if "--figures" in sys.argv:                # regenerate figures from saved JSON
        make_figures(json.loads((RESULTS / "perf_results.json").read_text()))
        print("[bench] figures regenerated from perf_results.json")
    else:
        main()
