#!/usr/bin/env python
"""Layout helpers for Fig. 3 (used by make_fig_clusters.py).

Grain tiles: each grain is re-isolated from its full-resolution crop and scaled so
that every tile spans the same 210 um (the crop window for 15 um spots), with the
analyzed spot marked in red; the tool's own montages paste crops pixel for pixel, so
grains from coarse mounts would look smaller than they are.  Also provides the
cropping of the 3-D t-SNE map panels and the figure geometry constants.
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from paths import CLUSTERS_REGION_DIR, CROPS_SEM_DIR, DATA_DIR  # noqa: E402
from cluster_zircons import isolate_pointed_grain  # noqa: E402

REGIONS = ["Southern Africa", "Middle East", "North America", "South America"]

# Montage contents, matching cluster_zircons' --montage-max default.
N_PER_CLUSTER = 60

# From extract_zircon_images; duplicated because importing that module runs the
# whole extraction.  assert_one_scale() checks the figure still agrees with them.
SPOT_HALF_MULTIPLE = 7.0
DEFAULT_SPOT_UM = 15.0
EXPECTED_WINDOW_UM = 210.0      # the field of view the Fig. 4 caption states

# Re-packed montage grid: 10 x 6 holds the 60 grains per cluster montage.
PACK_COLS, PACK_ROWS, PACK_GAP = 10, 6, 1

# Side of one grain tile, px.  The tiles print ~0.2 in wide, so this is well
# above 600 dpi; the few crops coarser than this are the only ones upsampled.
TILE = 160

# Geometry of the montages written by cluster_zircons.montage() (--check only).
THUMB, PAD, CAP_H, BAND = 110, 3, 26, 22

# tab10 C0/C1, the colours scatter3d() gives cluster 0 and cluster 1.
CLUSTER_COLORS = ["#1f77b4", "#ff7f0e"]

# Figure layout, inches.  Width is elsarticle's \textwidth at preprint,12pt.
FIG_W = 5.42
LABEL_W = 0.30          # left strip holding the rotated region names
HEADER_H = 0.20         # column headers
COL_GAP = 0.05
ROW_GAP = 0.05
MAP_SCALE = 0.90        # map panel width as a multiple of the row height


def autocrop(arr: np.ndarray, thresh: int = 245, pad: int = 4) -> np.ndarray:
    """Trim near-white margins, leaving `pad` px of breathing room."""
    ink = arr.min(axis=2) < thresh
    if not ink.any():
        return arr
    rows, cols = np.where(ink.any(1))[0], np.where(ink.any(0))[0]
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad + 1, arr.shape[0])
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad + 1, arr.shape[1])
    return arr[r0:r1, c0:c1]


def load_map(region_dir: Path) -> np.ndarray:
    """The 3-D t-SNE map, cropped to the point cloud itself.

    The raw panel spends most of its area on the title, the legend and the empty
    3-D panes around the cloud; all of it is dropped, since the caption and the
    coloured column headers already say what the colours mean.
    """
    arr = np.asarray(Image.open(region_dir / "map_by_cluster.png").convert("RGB"))
    arr = arr[50:, :1130]                      # drop the title and the legend
    a = arr.astype(int)
    colored = (a.max(2) - a.min(2)) > 25       # the tab10 cluster points

    # Whiten everything that is not a point (or its black outline): cropping to
    # the cloud otherwise leaves a clipped corner of the 3-D box behind, which
    # reads as a stray tick mark at figure scale.
    near = np.asarray(Image.fromarray((colored * 255).astype(np.uint8))
                      .filter(ImageFilter.MaxFilter(5))) > 0
    arr = np.where(near[..., None], arr, np.uint8(255))

    rows, cols = np.where(colored.any(1))[0], np.where(colored.any(0))[0]
    pad = int(0.03 * max(arr.shape[:2]))
    r0, r1 = max(rows.min() - pad, 0), min(rows.max() + pad + 1, arr.shape[0])
    c0, c1 = max(cols.min() - pad, 0), min(cols.max() + pad + 1, arr.shape[1])
    return arr[r0:r1, c0:c1]


def load_embeddings() -> dict[str, np.ndarray]:
    """L2-normalized embeddings, keyed by crop path relative to the crop root.

    `embeddings.npy` has one row per surviving crop, in the order
    `cluster_zircons.main()` built: every crop under the crop root, sorted, minus
    the ones it logged in `excluded_crops.csv`.
    """
    excluded = {r["filename"] for r in
                csv.DictReader(open(CLUSTERS_REGION_DIR / "excluded_crops.csv"))}
    survivors = [str(p.relative_to(CROPS_SEM_DIR))
                 for p in sorted(CROPS_SEM_DIR.glob("*/*.png"))
                 if str(p.relative_to(CROPS_SEM_DIR)) not in excluded]
    emb = np.load(CLUSTERS_REGION_DIR / "embeddings.npy")
    if len(survivors) != emb.shape[0]:
        raise RuntimeError(f"{len(survivors)} surviving crops but "
                           f"{emb.shape[0]} embeddings — the crop folder and "
                           f"image_clusters_per_region/ are out of sync")
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    return dict(zip(survivors, emb))


def montage_members(region: str, cluster: int,
                    embeddings: dict[str, np.ndarray]) -> list[str]:
    """The crops `montage()` would show: nearest the centroid first."""
    rows = [r for r in csv.DictReader(
        open(CLUSTERS_REGION_DIR / region / "manifest.csv"))
        if int(r["cluster"]) == cluster]
    names = [r["filename"] for r in rows]
    X = np.stack([embeddings[n] for n in names])
    order = np.argsort(-(X @ X.mean(0)))
    return [names[i] for i in order[:N_PER_CLUSTER]]


def spot_diameters() -> dict[str, float]:
    """Ablation spot diameter (um) per mount, read from the .scancsv files.

    Mirrors `extract_zircon_images.parse_scancsv`, which cannot be imported
    because that module runs the whole extraction at import time.
    """
    rx = re.compile(r"Laser\.SpotSize\s*=\s*([\d.]+)")
    out: dict[str, float] = {}
    for path in sorted(DATA_DIR.glob("*.scancsv")):
        sizes = set()
        for i, row in enumerate(csv.reader(open(path, encoding="latin-1"))):
            if i == 0 or len(row) < 6:
                continue
            try:
                if int(row[2]) != 1:                  # column 2 = Selected
                    continue
            except ValueError:
                continue
            m = rx.search(row[7]) if len(row) > 7 else None
            sizes.add(float(m.group(1)) if m else DEFAULT_SPOT_UM)
        if len(sizes) == 1:
            out[path.stem] = sizes.pop()
        elif sizes:
            raise RuntimeError(f"{path.name}: mixed spot diameters {sorted(sizes)}; "
                               f"the figure assumes one window per mount")
    return out


def assert_one_scale(selected: set[str]) -> None:
    """Fail loudly if the figure stops being on a single physical scale.

    Each tile is drawn at the same size, which only means the same field of view
    while every grain shown comes from a mount with the same spot diameter — the
    crop window is 2 x SPOT_HALF_MULTIPLE x that diameter.  The caption states
    the resulting 210 um; if a future rebuild pulls in a grain from a mount with
    a different spot, the caption would quietly become wrong, so stop here
    instead.
    """
    diameters = spot_diameters()
    used = {}
    for name in selected:
        mount = Path(name).parent.name
        if mount not in diameters:
            raise RuntimeError(f"no .scancsv found for mount {mount!r}")
        used.setdefault(diameters[mount], set()).add(mount)
    if len(used) != 1:
        detail = "; ".join(f"{d:g} um: {sorted(m)}" for d, m in sorted(used.items()))
        raise RuntimeError(
            "the selected grains span more than one crop window, so the tiles "
            f"are not on one scale and the caption's {EXPECTED_WINDOW_UM:g} um is "
            f"wrong -- {detail}")
    diameter = next(iter(used))
    window = 2 * SPOT_HALF_MULTIPLE * diameter
    if abs(window - EXPECTED_WINDOW_UM) > 1e-6:
        raise RuntimeError(f"tiles span {window:g} um, but the caption in main.tex "
                           f"says {EXPECTED_WINDOW_UM:g} um")
    print(f"scale check: all {len(selected)} grains from {diameter:g} um-spot mounts "
          f"-> every tile spans {window:g} um")


def grain_tile(rel_path: str) -> np.ndarray:
    """One grain, isolated from its full-resolution crop and scaled to TILE.

    Every crop covers the same 210 um, so scaling them all to TILE puts the
    whole figure on one scale; the red circle marks the analyzed spot, as in
    `montage()`.
    """
    img, _ = isolate_pointed_grain(CROPS_SEM_DIR / rel_path)
    img = img.convert("RGB").resize((TILE, TILE), Image.LANCZOS)

    # Anchor the marker to the grain pixel nearest the grain's centroid, so it
    # always lands on the zircon even when the spot sits off-centre.
    lum = np.asarray(img.convert("L"))
    ys, xs = np.nonzero(lum > 12)
    if xs.size:
        j = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        cx, cy = int(xs[j]), int(ys[j])
    else:
        cx = cy = TILE // 2
    r = max(2, round(4 * TILE / THUMB))
    ImageDraw.Draw(img).ellipse([cx - r, cy - r, cx + r, cy + r],
                                outline=(255, 0, 0), width=max(1, r // 3))
    return np.asarray(img)


def build_montage(region: str, cluster: int,
                  embeddings: dict[str, np.ndarray]) -> np.ndarray:
    """A captionless PACK_COLS x PACK_ROWS sheet of one cluster's grains."""
    members = montage_members(region, cluster, embeddings)
    cell = TILE + PACK_GAP
    out = np.full((PACK_ROWS * cell - PACK_GAP, PACK_COLS * cell - PACK_GAP, 3),
                  255, dtype=np.uint8)
    for i, name in enumerate(members[:PACK_COLS * PACK_ROWS]):
        r, c = divmod(i, PACK_COLS)
        out[r * cell:r * cell + TILE, c * cell:c * cell + TILE] = grain_tile(name)
    return out


def build(out_path: Path) -> None:
    embeddings = load_embeddings()
    assert_one_scale({name for region in REGIONS for c in (0, 1)
                      for name in montage_members(region, c, embeddings)})
    maps, montages = [], []
    for region in REGIONS:
        maps.append(load_map(CLUSTERS_REGION_DIR / region))
        montages.append([build_montage(region, c, embeddings) for c in (0, 1)])

    # Solve the row height so the montages are limited equally by width and
    # height: the grains then print as large as the text block allows.
    mont_ar = montages[0][0].shape[1] / montages[0][0].shape[0]   # w / h
    map_ar = MAP_SCALE * float(np.mean([m.shape[1] / m.shape[0] for m in maps]))
    avail = FIG_W - LABEL_W - 2 * COL_GAP
    row_h = avail / (map_ar + 2 * mont_ar)
    map_w, mont_w = map_ar * row_h, mont_ar * row_h
    fig_h = len(REGIONS) * row_h + (len(REGIONS) - 1) * ROW_GAP + HEADER_H

    fig = plt.figure(figsize=(FIG_W, fig_h))
    xs = [LABEL_W, LABEL_W + map_w + COL_GAP,
          LABEL_W + map_w + mont_w + 2 * COL_GAP]
    widths = [map_w, mont_w, mont_w]
    headers = ["Morphology map", "Cluster 1", "Cluster 2"]
    header_colors = ["black"] + CLUSTER_COLORS

    for x, w, text, color in zip(xs, widths, headers, header_colors):
        fig.text((x + w / 2) / FIG_W, 1 - HEADER_H / fig_h * 0.62, text,
                 ha="center", va="center", fontsize=8.5, color=color,
                 fontweight="bold")

    for i, region in enumerate(REGIONS):
        y = fig_h - HEADER_H - (i + 1) * row_h - i * ROW_GAP
        panels = [maps[i], montages[i][0], montages[i][1]]
        # The montage panels are sized to their own aspect, so "auto" is exact;
        # the maps vary slightly region to region and are letterboxed instead.
        aspects = ["equal", "auto", "auto"]
        for x, w, img, aspect in zip(xs, widths, panels, aspects):
            ax = fig.add_axes([x / FIG_W, y / fig_h, w / FIG_W, row_h / fig_h])
            ax.imshow(img, interpolation="antialiased", aspect=aspect)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        fig.text((LABEL_W * 0.42) / FIG_W, (y + row_h / 2) / fig_h, region,
                 ha="center", va="center", rotation=90, fontsize=8.5,
                 fontweight="bold")

    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"wrote {out_path}  ({FIG_W:.2f} x {fig_h:.2f} in)")


def check() -> None:
    """Confirm the rebuilt selection matches the montages the pipeline shipped.

    Each rebuilt grain is laid out the way `montage()` would have — shrunk to fit
    110 px but never enlarged, centred on its grey canvas — and correlated with
    the cell it should occupy.  Anything below 0.9 means the selection or the
    ordering has drifted.
    """
    embeddings = load_embeddings()
    ok = True
    for region in REGIONS:
        for c in (0, 1):
            shipped = sorted((CLUSTERS_REGION_DIR / region).glob(f"cluster_{c:02d}_n*.png"))[0]
            arr = np.asarray(Image.open(shipped).convert("L")).astype(float)
            cols = (arr.shape[1] - PAD) // (THUMB + PAD)
            worst = 1.0
            for i, name in enumerate(montage_members(region, c, embeddings)):
                r, q = divmod(i, cols)
                x0 = PAD + q * (THUMB + PAD)
                y0 = BAND + PAD + r * (THUMB + CAP_H + PAD)
                want = arr[y0:y0 + THUMB, x0:x0 + THUMB]

                grain, _ = isolate_pointed_grain(CROPS_SEM_DIR / name)
                grain = grain.convert("L")
                grain.thumbnail((THUMB, THUMB))          # shrink only, as montage() does
                canvas = Image.new("L", (THUMB, THUMB), 245)
                canvas.paste(grain, ((THUMB - grain.width) // 2,
                                     (THUMB - grain.height) // 2))
                got = np.asarray(canvas).astype(float)
                worst = min(worst, float(np.corrcoef(want.ravel(), got.ravel())[0, 1]))
            flag = "ok " if worst > 0.9 else "BAD"
            ok &= worst > 0.9
            print(f"{flag} {region:14s} cluster {c}: worst cell r={worst:.3f} "
                  f"over {N_PER_CLUSTER} grains")
    print("selection matches the shipped montages" if ok else "SELECTION MISMATCH")
