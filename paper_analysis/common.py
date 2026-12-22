"""Shared, read-only helpers for the analyses of the paper.

Reproduces the exact grain list used by the pipeline (same empty-crop and
central-grain filters, same order as the embedding cache), and attaches per-grain
metadata: mount, region, spot name, spot diameter, whether the spot is a reference
zircon (FC-1, Sri Lanka, R33), the mount's pixel sizes, and the isolated-grain mask.

Nothing in the tool is modified: its modules are only imported, and its input and
output locations are read from its own paths.py.

Outputs of the analyses go to paper_analysis/output/ (cache/, figures/, tables/),
or to the folder given by the environment variable PAPER_ANALYSIS_OUT.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

HERE = Path(__file__).resolve().parent          # paper_analysis/
ZIRCON_SRC = HERE.parent                         # repository root (the tool)
sys.path.insert(0, str(ZIRCON_SRC))
import paths  # noqa: E402  (the tool's single source of filesystem locations)

CROPS = paths.CROPS_SEM_DIR
CROPS_OPT = paths.CROPS_OPTICAL_DIR
ALIGNED = paths.ALIGNED_SEM_DIR
MOSAIC = paths.MOSAIC_DIR
SCANCSV = paths.DATA_DIR
SEM = paths.SEM_DIR

OUT = Path(os.environ.get("PAPER_ANALYSIS_OUT", HERE / "output")).resolve()
CACHE = OUT / "cache"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"
for _d in (CACHE, FIGURES, TABLES):
    _d.mkdir(parents=True, exist_ok=True)

REGIONS = ["Southern Africa", "Middle East", "North America", "South America"]
FEATS = ["esd_um", "area_um2", "solidity", "circularity", "aspect",
         "eccentricity", "extent", "brightness", "frac"]

# Reference-zircon spot names in the Chromium spot lists: FC (FC-1), SL / SLM /
# SLF (Sri Lanka), R33.  Everything else is an unknown (detrital) grain.


def is_standard(name: str) -> bool:
    n = name.strip().upper()
    return bool(re.match(r"^(FC|SLM|SLF|SL|R33)(\s*\d+)?$", n))


def safe_filename(name):
    return name.replace('/', '_').replace('\\', '_').replace(':', '_')


def parse_align(path):
    a = ET.parse(path).getroot().find("Alignment")
    cx, cy = [float(v) for v in a.find("Center").text.split(",")]
    sw, sh = [float(v) for v in a.find("Size").text.split(",")]
    return cx, cy, sw, sh


def parse_scancsv(path, offset=True):
    """All selected spots with name, crop stem (unique per mount, as the tool names its
    crops), stage x/y (um; shifted by the mount's spot offset as in the tool unless
    offset=False; recorded values in x_raw/y_raw), spot size (um), shots, fluence."""
    import extract_zircon_images as ez
    out = []
    with open(path, encoding="latin-1") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or len(row) < 6:
                continue
            try:
                if int(row[2]) != 1:
                    continue
            except ValueError:
                continue
            x, y = [float(v) for v in row[5].split(",")][:2]
            abl = row[7] if len(row) > 7 else ""
            g = lambda rx, d=None: (re.search(rx, abl).group(1) if re.search(rx, abl) else d)
            out.append(dict(name=row[1], x=x, y=y,
                            size=float(g(r"Laser\.SpotSize\s*=\s*([\d.]+)", 15.0)),
                            shots=int(g(r"ShotCount=(\d+)", -1)),
                            fluence=float(g(r"Laser\.Fluence=([\d.]+)", "nan")),
                            reprate=float(g(r"Laser\.RepRate=([\d.]+)", "nan"))))
    ez.assign_crop_stems(out)
    off = ez.load_spot_offsets().get(Path(path).stem, (0.0, 0.0)) if offset else (0.0, 0.0)
    ez.apply_spot_offset(out, off)
    return out


def load_regions():
    m = {}
    with open(paths.REGIONS_CSV, newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if i and row and row[0].strip():
                m[row[0].strip()] = row[1].strip()
    return m


def crop_um_per_px():
    """mount -> pixel size (um/px) of the tool's SEM crops, from the crops_info.json
    written by extract_zircon_images.py (native mode: the common pixel size)."""
    f = CROPS / "crops_info.json"
    if not f.exists():
        return {}
    return {m: v["um_per_px"] for m, v in json.loads(f.read_text())["mounts"].items()}


def mount_info():
    """Per-mount acquisition/imaging parameters derived from the raw files."""
    regions = load_regions()
    cupp = crop_um_per_px()
    tf = json.loads((ALIGNED / "transforms.json").read_text())
    info = {}
    for base in sorted(regions):
        cx, cy, sw, sh = parse_align(MOSAIC / f"{base}.Align")
        mos = Image.open(MOSAIC / f"{base}.bmp")
        sem = Image.open(next(SEM.glob(f"{glob_escape(base)}.tif*")))
        ali = Image.open(next(ALIGNED.glob(f"{glob_escape(base)}.tif*")))
        mos_upp = sw / mos.size[0]
        scale = tf[base]["scale"]                    # mosaic px per raw SEM px
        spots = parse_scancsv(SCANCSV / f"{base}.scancsv")
        sizes = sorted({s["size"] for s in spots})
        info[base] = dict(
            region=regions[base],
            mosaic_px=list(mos.size), mosaic_um=[sw, sh], mosaic_um_per_px=mos_upp,
            sem_px=list(sem.size), sem_um_per_px=mos_upp * scale,
            sem_fov_um=[sem.size[0] * mos_upp * scale, sem.size[1] * mos_upp * scale],
            aligned_px=list(ali.size), aligned_um_per_px=sw / ali.size[0],
            crop_um_per_px=cupp.get(base, sw / ali.size[0]),
            spot_um=sizes, shots=sorted({s["shots"] for s in spots}),
            fluence=sorted({s["fluence"] for s in spots}),
            reprate=sorted({s["reprate"] for s in spots}),
            n_spots=len(spots), n_standard=sum(is_standard(s["name"]) for s in spots),
            rotation_deg=tf[base]["rotation_deg"])
    return info


def glob_escape(s):
    return re.sub(r"([\[\]*?])", r"[\1]", s)


def spot_lookup():
    """(mount, crop stem) -> spot dict."""
    lut = {}
    for p in SCANCSV.glob("*.scancsv"):
        base = p.stem
        for s in parse_scancsv(p):
            lut[(base, s["stem"])] = s
    return lut


def build_grain_table(force=False):
    """Reproduce the pipeline's filtered grain list and per-grain metadata.

    Returns a dict with: paths (list[str] relative to CROPS), mount, region, spot,
    standard (bool), spot_um, upp (um/px of the SEM crop), grid_upp (um/px of the
    optical-mosaic grid), excluded (list of dicts), Xn
    (L2-normalised cached DINOv3 embeddings), feats (N x 9 classical descriptors).
    Cached to output/cache/grains.npz.
    """
    CACHE.mkdir(exist_ok=True)
    out = CACHE / "grains.npz"
    if out.exists() and not force:
        z = np.load(out, allow_pickle=True)
        res = {k: z[k] for k in z.files}
        # Regions are metadata, not image content: always take them from regions.csv, so
        # that reassigning a mount does not require rebuilding the grain table.
        regions = load_regions()
        res["region"] = np.array([regions[m] for m in res["mount"]])
        mi_path = CACHE / "mount_info.json"
        if not mi_path.exists():
            mi_path.write_text(json.dumps(mount_info(), indent=2))
        else:
            mi = json.loads(mi_path.read_text())
            if any(v["region"] != regions[m] for m, v in mi.items()):
                for m in mi:
                    mi[m]["region"] = regions[m]
                mi_path.write_text(json.dumps(mi, indent=2))
        return res

    import cluster_zircons as cz
    from skimage import measure

    regions = load_regions()
    minfo = mount_info()
    lut = spot_lookup()
    all_paths = sorted(CROPS.glob("*/*.png"))
    keep, excl = [], []
    feats, masks_area = [], []
    for i, p in enumerate(all_paths):
        base = p.parent.name
        if cz.crop_is_empty(p):
            excl.append((base, p.stem, "empty_black", np.nan, np.nan)); continue
        iso, frac = cz.isolate_pointed_grain(p, dark=False)
        upp = minfo[base]["crop_um_per_px"]
        if frac < cz.MIN_GRAIN_FRAC:
            a = float(np.asarray(iso).any(2).sum())
            excl.append((base, p.stem, "no_central_grain", frac,
                         2 * np.sqrt(a / np.pi) * upp if a else 0.0)); continue
        keep.append(p)
        iso = np.asarray(iso); mask = iso.any(2)
        lbl = measure.label(mask)
        orig = np.asarray(Image.open(p).convert("RGB")).astype(float)
        gray = 0.299 * orig[..., 0] + 0.587 * orig[..., 1] + 0.114 * orig[..., 2]
        if lbl.max() == 0:
            feats.append([np.nan] * len(FEATS)); continue
        rp = max(measure.regionprops(lbl), key=lambda r: r.area)
        peri = rp.perimeter if rp.perimeter > 0 else np.nan
        circ = min(1.0, 4 * np.pi * rp.area / peri ** 2) if peri == peri else np.nan
        minor = rp.axis_minor_length if rp.axis_minor_length > 0 else np.nan
        feats.append([rp.equivalent_diameter_area * upp, rp.area * upp * upp, rp.solidity,
                      circ, rp.axis_major_length / minor if minor == minor else np.nan,
                      rp.eccentricity, rp.extent, float(gray[mask].mean()), frac])
        if (i + 1) % 500 == 0:
            print(f"\r[grains] {i + 1}/{len(all_paths)}", end="", flush=True)
    print()

    key = hashlib.md5("\n".join(str(p.relative_to(CROPS)) for p in keep).encode()).hexdigest()
    z = np.load(CROPS / ".embed_cache.npz", allow_pickle=True)
    assert str(z["key"]) == key and z["emb"].shape[0] == len(keep), "cache/path mismatch"
    emb = z["emb"]
    Xn = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    mount = np.array([p.parent.name for p in keep])
    spot = np.array([p.stem for p in keep])
    std = np.array([is_standard(lut[(m, s)]["name"]) if (m, s) in lut else False
                    for m, s in zip(mount, spot)])
    spot_um = np.array([lut[(m, s)]["size"] if (m, s) in lut else np.nan
                        for m, s in zip(mount, spot)])
    sx = np.array([lut[(m, s)]["x"] if (m, s) in lut else np.nan for m, s in zip(mount, spot)])
    sy = np.array([lut[(m, s)]["y"] if (m, s) in lut else np.nan for m, s in zip(mount, spot)])
    res = dict(paths=np.array([str(p.relative_to(CROPS)) for p in keep]), mount=mount,
               region=np.array([regions[m] for m in mount]), spot=spot, standard=std,
               spot_um=spot_um, stage_x=sx, stage_y=sy,
               upp=np.array([minfo[m]["crop_um_per_px"] for m in mount]),
               grid_upp=np.array([minfo[m]["aligned_um_per_px"] for m in mount]),
               emb=emb, Xn=Xn, feats=np.array(feats, float),
               excluded=np.array(excl, dtype=object),
               n_crops=len(all_paths))
    np.savez(out, **res)
    (CACHE / "mount_info.json").write_text(json.dumps(minfo, indent=2))
    return res


def kmeans2(X, seed=0):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X).labels_


def choose_k(X, kmin=2, kmax=10, seed=0):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    best = (-1, None, None)
    sils = {}
    for k in range(kmin, kmax + 1):
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X).labels_
        s = float(silhouette_score(X, lab, metric="cosine"))
        sils[k] = s
        if s > best[0]:
            best = (s, k, lab)
    return best[1], best[0], best[2], sils


def orient_large(lab, esd):
    """Return y (1 = larger-grain cluster) for a 2-cluster labelling."""
    ok = np.isfinite(esd)
    large = 0 if np.median(esd[ok & (lab == 0)]) > np.median(esd[ok & (lab == 1)]) else 1
    return (lab == large).astype(int)


def table2_metrics(lab, F, groups=None):
    """Table-2 statistics for one region's 2-cluster labelling.

    lab: cluster labels; F: N x 9 descriptor matrix (FEATS order); groups: mount
    ids for a grouped (leave-one-mount-out) descriptor AUC, if >1 mount.
    """
    from scipy.stats import mannwhitneyu
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import (GroupKFold, LeaveOneGroupOut, StratifiedKFold,
                                         cross_val_predict)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    ok = np.isfinite(F).all(1)
    F, lab = F[ok], lab[ok]
    g = groups[ok] if groups is not None else None
    esd = F[:, 0]
    y = orient_large(lab, esd)
    a, b = esd[y == 1], esd[y == 0]
    circ = F[:, 3]
    u, _ = mannwhitneyu(circ[y == 1], circ[y == 0], alternative="two-sided")
    cliffs = 2 * u / ((y == 1).sum() * (y == 0).sum()) - 1

    def sauc(v):
        r = roc_auc_score(y, v)
        return max(r, 1 - r)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    def cv_auc(cols, cv, grp=None):
        p = cross_val_predict(model, F[:, cols], y, cv=cv, groups=grp,
                              method="predict_proba")[:, 1]
        return float(roc_auc_score(y, p))

    allc = list(range(9))
    shape_only = [FEATS.index(f) for f in ("solidity", "circularity", "aspect",
                                           "eccentricity", "extent")]
    res = dict(n=int(len(y)), esd_ratio=float(np.median(a) / np.median(b)),
               size_auc=float(sauc(esd)), circ_delta=float(cliffs),
               bright_auc=float(sauc(F[:, 7])),
               desc_auc=cv_auc(allc, StratifiedKFold(5, shuffle=True, random_state=0)),
               shape_only_auc=cv_auc(shape_only, StratifiedKFold(5, shuffle=True, random_state=0)))
    if g is not None and len(set(g)) > 1:
        # LOMO is undefined when leaving out a mount leaves a single cluster to train on
        # (e.g. two mounts that each fall almost wholly in one cluster).
        if all(len(set(y[g != m])) == 2 for m in set(g)):
            res["desc_auc_lomo"] = cv_auc(allc, LeaveOneGroupOut(), g)
        res["n_mounts"] = int(len(set(g)))
    return res
