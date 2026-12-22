#!/usr/bin/env python
"""Compare clustering outcomes across data subsets, image-resolution variants and
representations (Tables 4-5, S4-S5).  Uses output/cache/emb_*.npz from
embed_variants.py.  Writes output/cache/variants_results.json.  Read-only.

For every (variant, subset, region) it reports: k chosen by cosine silhouette,
silhouette at that k, the Table-2 statistics of the k=2 split, the leave-one-
mount-out descriptor AUC, how well mount identity alone predicts cluster
membership (Cramer's V), and agreement (ARI) with the reference partition
(the primary DINOv3 embedding of the native 2.5 um/px crops, same grains, same subset).
The fine-grid subset (mounts whose optical-mosaic grid is <= 1.52 um/px) is
evaluated for the primary crops and for the quick-look mosaic-grid crops.
"""
from __future__ import annotations

import json
import warnings

import numpy as np

from common import CACHE, REGIONS, build_grain_table, choose_k, kmeans2, table2_metrics

warnings.filterwarnings("ignore")
MI = json.loads((CACHE / "mount_info.json").read_text())
FINE = {m for m, v in MI.items() if v["aligned_um_per_px"] <= 1.52}   # fine-grid mounts


def load(name, r):
    if name == "descriptors":
        from sklearn.preprocessing import StandardScaler
        F = r["feats"].copy()
        ok = np.isfinite(F).all(1)
        F[~ok] = np.nanmedian(F, 0)
        Z = StandardScaler().fit_transform(F)
        return Z / np.linalg.norm(Z, axis=1, keepdims=True), np.arange(len(F))
    if name == "dinov3":
        return r["Xn"], np.arange(len(r["Xn"]))
    z = np.load(CACHE / f"emb_{name}.npz")
    e = z["emb"]
    return e / np.linalg.norm(e, axis=1, keepdims=True), z["keep"]


def cramers_v(m, y):
    from scipy.stats import chi2_contingency
    ms = sorted(set(m))
    if len(ms) < 2:
        return None
    tab = np.array([[((m == a) & (y == c)).sum() for c in (0, 1)] for a in ms])
    chi2 = chi2_contingency(tab)[0]
    return round(float(np.sqrt(chi2 / tab.sum())), 3)


def run(r, X, rows, ref=None, tag=""):
    """rows: grain indices (into r) available for this variant/subset."""
    from sklearn.metrics import adjusted_rand_score
    res = {}
    for reg in REGIONS + ["All regions"]:
        sel = rows if reg == "All regions" else rows[r["region"][rows] == reg]
        if len(sel) < 20:
            continue
        Xs = X[sel]
        k, sil, _, sils = choose_k(Xs)
        lab = kmeans2(Xs)
        t2 = table2_metrics(lab, r["feats"][sel], r["mount"][sel])
        from common import orient_large
        y = orient_large(lab, r["feats"][sel, 0])
        row = dict(n=int(len(sel)), k=int(k), sil=round(sil, 3), sil_k2=round(sils[2], 3),
                   **{kk: round(v, 3) for kk, v in t2.items() if isinstance(v, float)},
                   cramers_v_mount=cramers_v(r["mount"][sel], y))
        if ref is not None and reg in ref:
            rsel, ry = ref[reg]
            common, ia, ib = np.intersect1d(sel, rsel, return_indices=True)
            row["ari_vs_ref"] = round(float(adjusted_rand_score(y[ia], ry[ib])), 3)
        res[reg] = row
        res[reg]["_sel"], res[reg]["_y"] = sel, y
        print(f"  {tag:28s} {reg:14s} n={len(sel):5d} k={k} sil={sil:.3f} ESDr={t2['esd_ratio']:.2f} "
              f"sizeAUC={t2['size_auc']:.2f} circδ={t2['circ_delta']:+.2f} "
              f"brAUC={t2['bright_auc']:.2f} desc={t2['desc_auc']:.2f} "
              f"LOMO={t2.get('desc_auc_lomo', float('nan')):.2f} V={row['cramers_v_mount']} "
              f"ARI={row.get('ari_vs_ref', '-')}")
    return res


def main():
    r = build_grain_table()
    std = r["standard"].astype(bool)
    allrows = np.arange(len(std))
    subsets = {
        "all": lambda rows: rows,
        "unknowns": lambda rows: rows[~std[rows]],
        "unknowns_no_Z1401": lambda rows: rows[~std[rows] & (r["mount"][rows] != "#7 Z1401 BSE0000_stitch")],
        "unknowns_fine_grid": lambda rows: rows[~std[rows] & np.isin(r["mount"][rows], list(FINE))],
    }
    out = {}
    ref = {}
    X0, _ = load("dinov3", r)
    for sname, f in subsets.items():
        print(f"[ref] dinov3 / {sname}")
        res = run(r, X0, f(allrows), tag=f"dinov3/{sname}")
        ref[sname] = {reg: (v["_sel"], v["_y"]) for reg, v in res.items()}
        out[f"dinov3|{sname}"] = res
    variant_subsets = {"grid606": ["all", "unknowns", "unknowns_no_Z1401"],
                       "mosaicgrid": ["all", "unknowns", "unknowns_no_Z1401", "unknowns_fine_grid"]}
    for v in ["grid606", "mosaicgrid", "dinov2_s", "clip_b16", "resnet50", "descriptors"]:
        X, keep = load(v, r)
        Xfull = np.full((len(std), X.shape[1]), np.nan)
        Xfull[keep] = X
        avail = np.zeros(len(std), bool); avail[keep] = True
        for sname in variant_subsets.get(v, ["all", "unknowns", "unknowns_no_Z1401"]):
            rows = subsets[sname](allrows)
            rows = rows[avail[rows]]
            print(f"[{v}] {sname}")
            out[f"{v}|{sname}"] = run(r, Xfull, rows, ref=ref[sname], tag=f"{v}/{sname}")

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(x) for k, x in o.items() if not str(k).startswith("_")}
        return o
    (CACHE / "variants_results.json").write_text(json.dumps(strip(out), indent=2))
    np.savez(CACHE / "variant_labels.npz",
             **{f"{k}|{reg}|sel": v[reg]["_sel"] for k, v in out.items() for reg in v},
             **{f"{k}|{reg}|y": v[reg]["_y"] for k, v in out.items() for reg in v})
    print("[variants] wrote output/cache/variants_results.json")


if __name__ == "__main__":
    main()
