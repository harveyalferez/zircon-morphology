#!/usr/bin/env python
"""Build Fig. 1 (figures/fig_overview.pdf): what the study shows.

(a) Detail of one aligned BSE mount image with the analyzed (unknown-grain) spots and
    one 210 um analysis window, with scale bar.
(b) Distribution of all analyzed grains along the dominant embedding axis (the line
    through the two k-means centroids), per region, with the k=2 boundary.
(c) Typical grains at evenly spaced positions along that axis (same 210 um field of view,
    50 um scale bar).  Among the grains within +-2% of each position, the three shown are
    those closest to the local 75th, 50th and 25th percentiles of circularity, each near the
    local median size; one grain per position would not show the trend, because circularity
    varies at each position about as much as it changes along the axis.
(d) Median grain size (equivalent diameter) in ten bins along the axis, per region.
Analysis set as in the paper: unknown grains, 17 mounts with 15 um spots.
Read-only.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from common import (ALIGNED, CROPS, FIGURES, MOSAIC, REGIONS, build_grain_table,  # noqa: E402
                    glob_escape, orient_large, parse_align)
import cluster_zircons as cz  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
Z1401 = "#7 Z1401 BSE0000_stitch"
COL = {"Southern Africa": "#7b3294", "Middle East": "#e66101", "North America": "#1b7837",
       "South America": "#2166ac"}
MOUNT_A, FOV_A = "#2 Z1003 BSE0000_stitch", 1200.0


def axis_projection(X):
    from sklearn.cluster import KMeans
    km = KMeans(2, n_init=10, random_state=0).fit(X)
    d = km.cluster_centers_[1] - km.cluster_centers_[0]
    d /= np.linalg.norm(d)
    mid = (km.cluster_centers_[0] + km.cluster_centers_[1]) / 2
    return (X - mid) @ d, km.labels_


def main():
    r = build_grain_table()
    mask = (~r["standard"].astype(bool)) & (r["mount"] != Z1401)
    fig = plt.figure(figsize=(7.2, 8.0))
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1.35, 1.0], hspace=0.38, wspace=0.35)

    # (a) mount detail
    ax = fig.add_subplot(gs[0, 0])
    cx, cy, sw, sh = parse_align(MOSAIC / f"{MOUNT_A}.Align")
    sem = Image.open(next(ALIGNED.glob(f"{glob_escape(MOUNT_A)}.tif*"))).convert("L")
    upp = sw / sem.size[0]
    n = int(FOV_A / upp)
    X0, Y0 = sem.size[0] // 2 - n // 2, sem.size[1] // 2 - n // 2
    ax.imshow(np.asarray(sem.crop((X0, Y0, X0 + n, Y0 + n))), cmap="gray",
              extent=[0, FOV_A, FOV_A, 0])
    sel = np.where((r["mount"] == MOUNT_A) & ~r["standard"].astype(bool))[0]
    px = (r["stage_x"][sel] - (cx - sw / 2)) / upp - X0
    py = (r["stage_y"][sel] - (cy - sh / 2)) / upp - Y0
    inn = (px > 0) & (py > 0) & (px < n) & (py < n)
    ax.scatter(px[inn] * upp, py[inn] * upp, s=6, c="red", lw=0)
    j = np.argmin(np.hypot(px[inn] * upp - FOV_A / 2, py[inn] * upp - FOV_A / 2))
    qx, qy = px[inn][j] * upp, py[inn][j] * upp
    ax.add_patch(plt.Rectangle((qx - 105, qy - 105), 210, 210, fill=False, ec="yellow", lw=1))
    ax.plot([FOV_A - 330, FOV_A - 80], [FOV_A - 70] * 2, color="white", lw=2.5)
    ax.text(FOV_A - 205, FOV_A - 100, "250 µm", color="white", ha="center", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("(a) BSE mount, analyzed spots", fontsize=8, loc="left")

    # (b) distribution along the dominant axis, per region
    axb = fig.add_subplot(gs[0, 1:])
    proj = {}
    for reg in REGIONS:
        idx = np.where(mask & (r["region"] == reg))[0]
        p, lab = axis_projection(r["Xn"][idx])
        y = orient_large(lab, r["feats"][idx, 0])
        if np.median(p[y == 1]) < 0:          # orient: larger-grain cluster positive
            p = -p
        proj[reg] = (idx, p)
        from scipy.stats import gaussian_kde
        xx = np.linspace(-0.6, 0.6, 300)
        axb.plot(xx, gaussian_kde(p)(xx), color=COL[reg], lw=1.4, label=f"{reg} (n={len(idx)})")
    axb.axvline(0, color="black", ls="--", lw=0.8)
    axb.text(0.02, 0.04, "← smaller-grain cluster", transform=axb.transAxes, fontsize=7)
    axb.text(0.98, 0.04, "larger-grain cluster →", transform=axb.transAxes, fontsize=7, ha="right")
    axb.set_xlabel("Position along dominant embedding axis (k = 2 boundary at 0)", fontsize=7.5)
    axb.set_ylabel("Density", fontsize=7.5)
    axb.tick_params(labelsize=7)
    axb.set_ylim(0, None)
    axb.set_xlim(-0.6, 0.6)
    axb.legend(fontsize=6.5, frameon=False, loc="upper left")
    axb.set_title("(b) Continuous variation, not discrete groups", fontsize=8, loc="left")

    # (c) grains along the axis (pooled)
    allidx = np.concatenate([proj[g][0] for g in REGIONS])
    allp = np.concatenate([(proj[g][1] - proj[g][1].mean()) / proj[g][1].std() for g in REGIONS])
    order = np.argsort(allp)
    q = np.linspace(0.03, 0.97, 9)
    CQ = (0.75, 0.50, 0.25)                    # rows: local circularity percentiles
    n, h = len(order), int(0.02 * len(order))
    circ_all, lesd_all = r["feats"][:, 3], np.log(r["feats"][:, 0])

    def pick(x, cq):
        c = int(x * (n - 1))
        w = allidx[order[max(0, c - h):c + h + 1]]          # grains within +-2% of x
        cw, lw = circ_all[w], lesd_all[w]
        iqr = lambda v: np.subtract(*np.nanpercentile(v, [75, 25]))
        d = (((cw - np.nanquantile(cw, cq)) / iqr(cw)) ** 2
             + ((lw - np.nanmedian(lw)) / iqr(lw)) ** 2)
        return w[np.nanargmin(d)]

    axc = fig.add_subplot(gs[1, :])
    T, G = 160, 6
    strip = np.full((3 * T + 2 * G, 9 * (T + G) - G, 3), 255, np.uint8)
    for row, cq in enumerate(CQ):
        for k, x in enumerate(q):
            im, _ = cz.isolate_pointed_grain(CROPS / str(r["paths"][pick(x, cq)]))
            y0, x0 = row * (T + G), k * (T + G)
            strip[y0:y0 + T, x0:x0 + T] = np.asarray(im.convert("RGB").resize((T, T)))
    L = T * 50 / 210
    x1, yb = strip.shape[1] - 10, strip.shape[0]
    strip[yb - 14:yb - 8, int(x1 - L):x1] = 255
    axc.imshow(strip)
    axc.text(x1 - L / 2, yb - 20, "50 µm", color="white", ha="center", fontsize=6.5)
    axc.set_xticks([(T + G) * k + T / 2 for k in range(9)])
    axc.set_xticklabels([f"{int(x * 100)}%" for x in q], fontsize=6.5)
    axc.set_yticks([(T + G) * i + T / 2 for i in range(3)])
    axc.set_yticklabels(["rounder", "typical", "less round"], fontsize=6.5)
    axc.tick_params(length=0)
    for s in axc.spines.values():
        s.set_visible(False)
    axc.set_title("(c) Typical grains along the axis (all regions; every tile 210 µm wide)",
                  fontsize=8, loc="left")

    # (d) size along the axis
    axd = fig.add_subplot(gs[2, :2])
    for reg in REGIONS:
        idx, p = proj[reg]
        esd = r["feats"][idx, 0]
        edges = np.quantile(p, np.linspace(0, 1, 11))
        b = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        med = [np.nanmedian(esd[b == i]) for i in range(10)]
        axd.plot(np.arange(10) + 0.5, med, "-o", ms=3, color=COL[reg], label=reg)
    axd.set_xlabel("Decile of position along the axis", fontsize=7.5)
    axd.set_ylabel("Median equivalent diameter (µm)", fontsize=7.5)
    axd.tick_params(labelsize=7)
    axd.set_title("(d) Grain size increases along the axis", fontsize=8, loc="left")
    axd.grid(ls=":", alpha=0.5)

    axe = fig.add_subplot(gs[2, 2])
    for reg in REGIONS:
        idx, p = proj[reg]
        circ = r["feats"][idx, 3]
        edges = np.quantile(p, np.linspace(0, 1, 11))
        b = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
        axe.plot(np.arange(10) + 0.5, [np.nanmedian(circ[b == i]) for i in range(10)], "-o",
                 ms=3, color=COL[reg])
    axe.set_xlabel("Decile along the axis", fontsize=7.5)
    axe.set_ylabel("Median circularity", fontsize=7.5)
    axe.tick_params(labelsize=7)
    axe.set_title("(e) Circularity", fontsize=8, loc="left")
    axe.grid(ls=":", alpha=0.5)

    fig.savefig(FIGURES / "fig_overview.pdf", bbox_inches="tight")
    print(f"wrote {FIGURES / 'fig_overview.pdf'}")


if __name__ == "__main__":
    main()
