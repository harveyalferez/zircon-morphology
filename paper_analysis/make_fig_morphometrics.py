#!/usr/bin/env python
"""Fig. 4 (fig_validation.pdf) and Fig. 5 (fig_texture.pdf) for the
analysis set (unknown grains, 17 mounts with 15 um spots).  Also writes
output/cache/primary_texture.json.  Read-only.

Fig. 5 shows, per feature, its predictability from (i) the DINOv3 embedding,
(ii) the nine classical descriptors, and (iii) the descriptors plus the acquisition
covariates (log mosaic-grid pixel size, log native SEM pixel size, mount identity), and,
as triangles, the within-mount predictability (mount means removed).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import CACHE, FIGURES, REGIONS, build_grain_table, kmeans2, orient_large  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from texture_features import NAME, TEX  # noqa: E402

Z1401 = "#7 Z1401 BSE0000_stitch"
MI = json.loads((CACHE / "mount_info.json").read_text())


def fig_validation(r, mask):
    from matplotlib.patches import Patch
    blue, orange = "#1f77b4", "#ff7f0e"
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.5))
    for ax, col, ylab, title in [(axa, 0, "Equivalent diameter (µm)", "(a) Size"),
                                 (axb, 3, "Circularity  (1 = circle)", "(b) Roundness")]:
        pos, ticks = 0, []
        for reg in REGIONS:
            idx = np.where(mask & (r["region"] == reg))[0]
            y = orient_large(kmeans2(r["Xn"][idx]), r["feats"][idx, 0])
            for c, colr in ((1, blue), (0, orange)):
                v = r["feats"][idx[y == c], col]
                bp = ax.boxplot(v[np.isfinite(v)], positions=[pos], widths=0.68, patch_artist=True,
                                showfliers=False, medianprops=dict(color="black", lw=1.2))
                for b in bp["boxes"]:
                    b.set(facecolor=colr, alpha=0.85, edgecolor="black", linewidth=0.5)
                pos += 1
            ticks.append(pos - 1.5)
            pos += 0.8
        ax.set_xticks(ticks)
        ax.set_xticklabels([g.replace(" ", "\n") for g in REGIONS], fontsize=8)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", ls=":", alpha=0.5)
    axa.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    axa.yaxis.set_major_locator(FixedLocator([30, 50, 100, 200]))
    axa.yaxis.set_major_formatter(ScalarFormatter())
    axa.yaxis.set_minor_formatter(NullFormatter())
    axa.legend(handles=[Patch(facecolor=blue, edgecolor="black", label="larger-grain cluster"),
                        Patch(facecolor=orange, edgecolor="black", label="smaller-grain cluster")],
               fontsize=8, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_validation.pdf")
    plt.close(fig)


def texture(r, mask):
    from texture_controls import predictability
    from sklearn.preprocessing import OneHotEncoder
    T0 = np.load(CACHE / "texture_measures.npz")["T0"]
    logg = np.log(r["grid_upp"])
    logs = np.log([MI[m]["sem_um_per_px"] for m in r["mount"]])
    oh = OneHotEncoder().fit_transform(r["mount"][:, None]).toarray()
    acq = np.column_stack([logg, logs, oh])
    m = mask
    res = dict(
        plain=predictability(r["Xn"][m], r["feats"][m], T0[m]),
        acq=predictability(r["Xn"][m], r["feats"][m], T0[m], extra=acq[m]),
        within=predictability(r["Xn"][m], r["feats"][m], T0[m], within=r["mount"][m]))
    # shape-twin test on the analysis set
    from scipy.stats import spearmanr
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    ok = m & np.isfinite(r["feats"]).all(1) & np.isfinite(T0).all(1)
    D = StandardScaler().fit_transform(r["feats"][ok])
    Ts = StandardScaler().fit_transform(T0[ok])
    X = r["Xn"][ok]
    dist, ind = NearestNeighbors(n_neighbors=2).fit(D).kneighbors(D)
    j = ind[:, 1]
    emb_d = 1 - (X * X[j]).sum(1)
    res["shape_twin"] = dict(
        n=int(ok.sum()),
        rho_emb_vs_texture=round(float(spearmanr(emb_d, np.linalg.norm(Ts - Ts[j], axis=1)).correlation), 3),
        rho_emb_vs_shape=round(float(spearmanr(emb_d, dist[:, 1]).correlation), 3))
    (CACHE / "primary_texture.json").write_text(json.dumps(res, indent=2))
    print({k: (v["texture_mean_emb"], v["texture_mean_desc"]) for k, v in res.items()
           if k != "shape_twin"}, res["shape_twin"])
    return res


def fig_texture(res):
    x = np.arange(len(TEX))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    pf = {k: res[k]["per_feature"] for k in ("plain", "acq", "within")}
    ax.bar(x - w, [pf["plain"][t][1] for t in TEX], w, color="#b0b0b0", ec="black", lw=0.4,
           label="classical descriptors")
    ax.bar(x, [pf["acq"][t][1] for t in TEX], w, color="#606060", ec="black", lw=0.4,
           label="descriptors + pixel size + mount")
    ax.bar(x + w, [pf["plain"][t][0] for t in TEX], w, color="#1f77b4", ec="black", lw=0.4,
           label="DINOv3 embedding")
    ax.scatter(x + w, [pf["within"][t][0] for t in TEX], marker="v", color="#00C000",
               edgecolor="black", linewidth=0.6, zorder=3, s=55, label="embedding, within mount")
    ax.scatter(x - w, [pf["within"][t][1] for t in TEX], marker="v", color="#E00000",
               edgecolor="black", linewidth=0.6, zorder=3, s=55, label="descriptors, within mount")
    ax.set_xticks(x)
    ax.set_xticklabels([NAME[t] for t in TEX], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("Predictability (5-fold CV Spearman $\\rho$)", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", ls=":", alpha=0.5)
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig_texture.pdf")
    plt.close(fig)


def main():
    r = build_grain_table()
    mask = (~r["standard"].astype(bool)) & (r["mount"] != Z1401)
    fig_validation(r, mask)
    fig_texture(texture(r, mask))
    print(f"wrote fig_validation.pdf and fig_texture.pdf to {FIGURES}")


if __name__ == "__main__":
    main()
