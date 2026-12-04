#!/usr/bin/env python
"""Build Fig. 3 (figures/fig_results.pdf) for the analysis set:
unknown (detrital) grains only, from the 17 mounts analyzed with 15 um spots, so
every tile spans the same 210 um.  Read-only w.r.t. the pipeline.

Unlike the tool's per-region montages, the clusters, t-SNE maps and montages are recomputed here from the cached
DINOv3 embeddings for that grain set, the columns are ordered larger-grain /
smaller-grain cluster, and every montage carries a 50 um scale bar.
"""
from __future__ import annotations

from pathlib import Path

import hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import figure_helpers as M  # noqa: E402  (helpers only)
from common import CACHE, FIGURES, REGIONS, build_grain_table, kmeans2, orient_large  # noqa: E402
import cluster_zircons as cz  # noqa: E402

HERE = Path(__file__).resolve().parent
Z1401 = "#7 Z1401 BSE0000_stitch"
BAR_UM = 50.0


def analysis_mask(r):
    return (~r["standard"].astype(bool)) & (r["mount"] != Z1401)


def add_scale_bar(arr):
    """White 50 um bar with label in the bottom-right tile of a montage."""
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    cell = M.TILE + M.PACK_GAP
    x1 = M.PACK_COLS * cell - M.PACK_GAP - 10
    y = M.PACK_ROWS * cell - M.PACK_GAP - 14
    L = int(round(M.TILE * BAR_UM / M.EXPECTED_WINDOW_UM))
    from PIL import ImageFont
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    d.rectangle([x1 - L, y - 7, x1, y], fill=(255, 255, 255))
    d.text((x1, y - 12), f"{BAR_UM:g} µm", fill=(255, 255, 255), anchor="rd", font=font)
    return np.asarray(im)


def build(out_path):
    r = build_grain_table()
    mask = analysis_mask(r)
    work = CACHE / "fig4"
    maps, montages, ns = [], [], []
    for reg in REGIONS:
        idx = np.where(mask & (r["region"] == reg))[0]
        X = r["Xn"][idx]
        lab = kmeans2(X)
        y = orient_large(lab, r["feats"][idx, 0])           # 1 = larger-grain cluster
        d = work / reg
        d.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1("\n".join(r["paths"][idx]).encode()).hexdigest()
        stale = (not (d / "map_by_cluster.png").exists()
                 or not (d / "members.sha1").exists()
                 or (d / "members.sha1").read_text().strip() != key)
        if stale:                                           # region's grain set changed
            coords = cz.three_d_map(X, seed=0)
            # colour order: larger-grain cluster = C0 (blue), smaller = C1 (orange)
            cz.scatter3d(coords, list(1 - y), {0: "larger", 1: "smaller"},
                         d / "map_by_cluster.png", reg, "cluster")
            (d / "members.sha1").write_text(key + "\n")
        maps.append(M.load_map(d))
        mons = []
        for c in (1, 0):
            sel = idx[y == c]
            Xs = r["Xn"][sel]
            order = sel[np.argsort(-(Xs @ Xs.mean(0)))][:M.N_PER_CLUSTER]
            cell = M.TILE + M.PACK_GAP
            out = np.full((M.PACK_ROWS * cell - M.PACK_GAP, M.PACK_COLS * cell - M.PACK_GAP, 3),
                          255, np.uint8)
            for i, gi in enumerate(order):
                rr, cc = divmod(i, M.PACK_COLS)
                out[rr * cell:rr * cell + M.TILE, cc * cell:cc * cell + M.TILE] = \
                    M.grain_tile(str(r["paths"][gi]))
            mons.append(add_scale_bar(out))
        montages.append(mons)
        ns.append((int((y == 1).sum()), int((y == 0).sum())))

    mont_ar = montages[0][0].shape[1] / montages[0][0].shape[0]
    map_ar = M.MAP_SCALE * float(np.mean([m.shape[1] / m.shape[0] for m in maps]))
    avail = M.FIG_W - M.LABEL_W - 2 * M.COL_GAP
    row_h = avail / (map_ar + 2 * mont_ar)
    map_w, mont_w = map_ar * row_h, mont_ar * row_h
    fig_h = len(REGIONS) * row_h + (len(REGIONS) - 1) * M.ROW_GAP + M.HEADER_H
    fig = plt.figure(figsize=(M.FIG_W, fig_h))
    xs = [M.LABEL_W, M.LABEL_W + map_w + M.COL_GAP, M.LABEL_W + map_w + mont_w + 2 * M.COL_GAP]
    widths = [map_w, mont_w, mont_w]
    for x, w, text, color in zip(xs, widths,
                                 ["Morphology map", "Larger-grain cluster", "Smaller-grain cluster"],
                                 ["black"] + M.CLUSTER_COLORS):
        fig.text((x + w / 2) / M.FIG_W, 1 - M.HEADER_H / fig_h * 0.62, text, ha="center",
                 va="center", fontsize=8.5, color=color, fontweight="bold")
    for i, reg in enumerate(REGIONS):
        yb = fig_h - M.HEADER_H - (i + 1) * row_h - i * M.ROW_GAP
        for x, w, img, asp in zip(xs, widths, [maps[i]] + montages[i], ["equal", "auto", "auto"]):
            ax = fig.add_axes([x / M.FIG_W, yb / fig_h, w / M.FIG_W, row_h / fig_h])
            ax.imshow(img, interpolation="antialiased", aspect=asp)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        fig.text((M.LABEL_W * 0.42) / M.FIG_W, (yb + row_h / 2) / fig_h, reg, ha="center",
                 va="center", rotation=90, fontsize=8.5, fontweight="bold")
    fig.savefig(out_path, dpi=600)
    plt.close(fig)
    print(f"wrote {out_path}; cluster sizes (larger/smaller): {dict(zip(REGIONS, ns))}")


if __name__ == "__main__":
    build(FIGURES / "fig_results.pdf")
