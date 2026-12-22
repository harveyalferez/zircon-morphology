#!/usr/bin/env python
"""Texture and independent-segmentation controls (Section 4.6, Table S6).

1. Optical-mosaic descriptors: each grain is re-segmented on its OPTICAL mosaic crop
   (different instrument, threshold and mask) and its size/shape measured in um, as a
   candidate independent check of the DINOv3 clusters.  On these reflected-light
   mosaics the segmentation is not reliable (optical vs BSE equivalent diameter,
   Spearman rho = -0.08), so the check is reported only as attempted (Section S8).
2. Interior-texture predictability (as in Fig. 5) under acquisition controls:
   (a) as in the paper; (b) reference zircons removed; (c) descriptors augmented with
   the mount's pixel sizes and mount identity; (d) within-mount (mount means removed
   from embedding and features); (e) the fine-grid mounts only; (f) the quick-look
   mosaic-grid crops (embedding AND texture measured on them), and (g) the same within
   mounts.  (a)-(e) use the tool's native crops at a common 2.5 um/px.
Writes output/cache/texture_controls.json.  Read-only.
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from PIL import Image

from common import (CACHE, CROPS, CROPS_OPT, FEATS, HERE, REGIONS, build_grain_table,
                             kmeans2, orient_large)

warnings.filterwarnings("ignore")
sys.path.insert(0, str(HERE))
import cluster_zircons as cz  # noqa: E402
from texture_features import TEX, texture_feats  # noqa: E402

MI = json.loads((CACHE / "mount_info.json").read_text())
FINE = [m for m, v in MI.items() if v["aligned_um_per_px"] <= 1.52]


def shape_desc(mask, gray, upp, frac):
    from skimage import measure
    lbl = measure.label(mask)
    if lbl.max() == 0:
        return [np.nan] * 9
    rp = max(measure.regionprops(lbl), key=lambda q: q.area)
    peri = rp.perimeter or np.nan
    circ = min(1.0, 4 * np.pi * rp.area / peri ** 2) if peri == peri else np.nan
    minor = rp.axis_minor_length or np.nan
    return [rp.equivalent_diameter_area * upp, rp.area * upp * upp, rp.solidity, circ,
            rp.axis_major_length / minor if minor == minor else np.nan, rp.eccentricity,
            rp.extent, float(gray[mask].mean()), frac]


def measure_all(r, root, dark=False, upp_of=None, texture=True, rows=None):
    rows = np.arange(len(r["paths"])) if rows is None else rows
    D = np.full((len(r["paths"]), 9), np.nan)
    T = np.full((len(r["paths"]), len(TEX)), np.nan)
    for c, i in enumerate(rows):
        p = root / r["paths"][i]
        if not p.exists():
            continue
        iso, frac = cz.isolate_pointed_grain(p, dark=dark)
        mask = np.asarray(iso).any(2)
        if mask.sum() < 20:
            continue
        orig = np.asarray(Image.open(p).convert("RGB")).astype(float)
        gray = 0.299 * orig[..., 0] + 0.587 * orig[..., 1] + 0.114 * orig[..., 2]
        upp = upp_of(i, orig.shape[1])
        D[i] = shape_desc(mask, gray, upp, frac)
        if texture:
            t = texture_feats(gray, mask)
            if t:
                T[i] = [t[k] for k in TEX]
        if (c + 1) % 1000 == 0:
            print(f"\r  {c + 1}/{len(rows)}", end="", flush=True)
    print()
    return D, T


def predictability(Xemb, D, T, extra=None, within=None):
    from scipy.stats import spearmanr
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok = np.isfinite(D).all(1) & np.isfinite(T).all(1) & np.isfinite(Xemb).all(1)
    E = PCA(50, random_state=0).fit_transform(Xemb[ok])
    Dd, Tt = D[ok], T[ok]
    if extra is not None:
        Dd = np.column_stack([Dd, extra[ok]])
    if within is not None:            # remove mount means (acquisition offsets)
        g = within[ok]
        for a in set(g):
            s = g == a
            E[s] -= E[s].mean(0); Dd[s] -= Dd[s].mean(0); Tt[s] -= Tt[s].mean(0)
    m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    cv = lambda X, y: float(spearmanr(y, cross_val_predict(m, X, y, cv=5)).correlation)
    emb = [cv(E, Tt[:, j]) for j in range(Tt.shape[1])]
    dsc = [cv(Dd, Tt[:, j]) for j in range(Tt.shape[1])]
    return dict(n=int(ok.sum()), texture_mean_emb=round(float(np.mean(emb)), 3),
                texture_mean_desc=round(float(np.mean(dsc)), 3),
                per_feature={t: [round(a, 3), round(b, 3)] for t, a, b in zip(TEX, emb, dsc)})


def main():
    r = build_grain_table()
    std = r["standard"].astype(bool)
    cache = CACHE / "texture_measures.npz"
    if cache.exists():
        z = np.load(cache)
        T0, Dopt, Dn, Tn = z["T0"], z["Dopt"], z["Dn"], z["Tn"]
    else:
        print("[texture] SEM crops (texture)")
        _, T0 = measure_all(r, CROPS, upp_of=lambda i, w: r["upp"][i])
        print("[texture] optical-mosaic crops (independent segmentation)")
        Dopt, _ = measure_all(r, CROPS_OPT, dark=True, texture=False,
                              upp_of=lambda i, w: 14 * r["spot_um"][i] / w)
        print("[texture] mosaic-grid crops")
        Dn, Tn = measure_all(r, CACHE / "mosaicgrid_crops", upp_of=lambda i, w: r["grid_upp"][i])
        np.savez(cache, T0=T0, Dopt=Dopt, Dn=Dn, Tn=Tn)
    D0 = r["feats"]
    out = {}

    # --- 1. optical-mosaic (independent) descriptors vs DINOv3 clusters ---------
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    ok = np.isfinite(Dopt[:, 0]) & np.isfinite(D0[:, 0])
    out["optical_vs_sem_esd_spearman"] = round(float(spearmanr(Dopt[ok, 0], D0[ok, 0]).correlation), 3)
    out["optical_n"] = int(ok.sum())
    out["optical_per_mount"] = {}
    for m in sorted(set(r["mount"])):
        s_ = ok & (r["mount"] == m)
        if s_.sum() >= 10:
            out["optical_per_mount"][m] = dict(
                n=int(s_.sum()), rho=round(float(spearmanr(Dopt[s_, 0], D0[s_, 0]).correlation), 3),
                median_ratio=round(float(np.median(Dopt[s_, 0] / D0[s_, 0])), 2))
    out["optical"] = {}
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    for reg in REGIONS + ["All regions"]:
        sel = np.where(~std & ((r["region"] == reg) if reg != "All regions" else True))[0]
        lab = kmeans2(r["Xn"][sel])
        y = orient_large(lab, D0[sel, 0])
        cols = [0, 2, 3, 4, 5, 6]                 # size + outline shape (no brightness/frac)
        okk = np.isfinite(Dopt[sel][:, cols]).all(1)
        Xo, yo, go = Dopt[sel][okk][:, cols], y[okk], r["mount"][sel][okk]
        a = roc_auc_score(yo, Xo[:, 0])
        p = cross_val_predict(model, Xo, yo, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")[:, 1]
        row = dict(n=int(okk.sum()), size_auc_optical=round(float(max(a, 1 - a)), 3),
                   desc_auc_optical=round(float(roc_auc_score(yo, p)), 3))
        if len(set(go)) > 1 and all(len(set(yo[go != m])) == 2 for m in set(go)):
            p = cross_val_predict(model, Xo, yo, cv=LeaveOneGroupOut(), groups=go,
                                  method="predict_proba")[:, 1]
            row["desc_auc_optical_lomo"] = round(float(roc_auc_score(yo, p)), 3)
        out["optical"][reg] = row
        print(f"  optical {reg:14s} {row}")

    # --- 2. texture predictability under controls -------------------------------
    logg = np.log(r["grid_upp"])
    logs = np.log([MI[m]["sem_um_per_px"] for m in r["mount"]])
    from sklearn.preprocessing import OneHotEncoder
    oh = OneHotEncoder().fit_transform(r["mount"][:, None]).toarray()
    unk = ~std
    fine = np.isin(r["mount"], FINE)
    Xmg = np.full_like(r["Xn"], np.nan)
    z = np.load(CACHE / "emb_mosaicgrid.npz")
    e = z["emb"] / np.linalg.norm(z["emb"], axis=1, keepdims=True)
    Xmg[z["keep"]] = e
    tests = {
        "a_paper_setting": (r["Xn"], D0, T0, None, None, np.ones(len(unk), bool)),
        "b_unknowns": (r["Xn"], D0, T0, None, None, unk),
        "c_unknowns_plus_pixel_and_mount": (r["Xn"], D0, T0,
                                            np.column_stack([logg, logs, oh]), None, unk),
        "d_unknowns_within_mount": (r["Xn"], D0, T0, None, r["mount"], unk),
        "e_unknowns_fine_grid": (r["Xn"], D0, T0, None, None, unk & fine),
        "f_unknowns_mosaicgrid": (Xmg, Dn, Tn, None, None, unk),
        "g_unknowns_mosaicgrid_within_mount": (Xmg, Dn, Tn, None, r["mount"], unk),
    }
    out["texture"] = {}
    for name, (X, D, T, extra, within, m) in tests.items():
        res = predictability(X[m], D[m], T[m], None if extra is None else extra[m],
                             None if within is None else within[m])
        out["texture"][name] = res
        print(f"  texture {name:36s} n={res['n']} emb={res['texture_mean_emb']} "
              f"desc={res['texture_mean_desc']}")
    # --- 3. which grains have measurable texture (analysis set) ------------------
    # The GLCM features need the largest square inscribed in the grain to be at least
    # 12 x 12 px (half-side >= 6 px, i.e. 30 um at 2.5 um/px); grains without it have
    # no texture vector and drop out of every texture analysis.
    from scipy import ndimage
    from scipy.stats import mannwhitneyu
    aset = unk & (r["mount"] != "#7 Z1401 BSE0000_stitch")
    halfpx = np.full(len(unk), np.nan)
    for i in np.where(aset)[0]:
        iso, _ = cz.isolate_pointed_grain(CROPS / r["paths"][i], dark=False)
        dt = ndimage.distance_transform_edt(np.asarray(iso).any(2))
        halfpx[i] = int(dt.max() / 1.42)
    has = aset & np.isfinite(T0).all(1)
    esd = D0[:, 0]
    q = lambda v: [round(float(x), 1) for x in np.percentile(v, [25, 50, 75])]
    cov = dict(n_analysis_set=int(aset.sum()), n_texture=int(has.sum()),
               min_half_px=6, upp=2.5,
               n_excluded_below_min_patch=int((aset & ~has & (halfpx < 6)).sum()),
               n_excluded_other=int((aset & ~has & (halfpx >= 6)).sum()),
               esd_retained_q=q(esd[has]), esd_excluded_q=q(esd[aset & ~has]),
               esd_max_excluded=round(float(np.nanmax(esd[aset & ~has])), 1),
               esd_min_retained=round(float(np.nanmin(esd[has])), 1),
               mwu_p=float(mannwhitneyu(esd[has], esd[aset & ~has]).pvalue),
               excluded_per_mount={m: [int((aset & ~has & (r["mount"] == m)).sum()),
                                       int((aset & (r["mount"] == m)).sum())]
                                   for m in sorted(set(r["mount"][aset]))})
    # robustness: larger minimum patch, and within grain-size classes
    rob = {}
    for h in (6, 8, 10, 12):
        m = has & (halfpx >= h)
        rob[f"min_half_{h}px"] = dict(
            all=predictability(r["Xn"][m], D0[m], T0[m]),
            within_mount=predictability(r["Xn"][m], D0[m], T0[m], within=r["mount"][m]))
    t1, t2 = np.percentile(esd[has], [100 / 3, 200 / 3])
    for name, m in (("size_small", has & (esd < t1)), ("size_medium", has & (esd >= t1) & (esd < t2)),
                    ("size_large", has & (esd >= t2))):
        rob[name] = dict(esd_range=[round(float(esd[m].min()), 1), round(float(esd[m].max()), 1)],
                         all=predictability(r["Xn"][m], D0[m], T0[m]),
                         within_mount=predictability(r["Xn"][m], D0[m], T0[m], within=r["mount"][m]))
    for k, v in rob.items():
        for w in ("all", "within_mount"):
            v[w].pop("per_feature", None)
        print(f"  texture robustness {k:14s} n={v['all']['n']:5d} "
              f"emb={v['all']['texture_mean_emb']:.2f} desc={v['all']['texture_mean_desc']:.2f} | "
              f"within emb={v['within_mount']['texture_mean_emb']:.2f} "
              f"desc={v['within_mount']['texture_mean_desc']:.2f}")
    out["texture_coverage"] = cov
    out["texture_robustness"] = rob
    print("  texture coverage", {k: v for k, v in cov.items() if k != "excluded_per_mount"})
    (CACHE / "texture_controls.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
