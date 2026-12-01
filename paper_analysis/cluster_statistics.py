#!/usr/bin/env python
"""Analyses that need only the cached DINOv3 embeddings (no GPU).

Reference zircons, cluster distribution across mounts and pixel size,
cluster-structure statistics (Gaussian and permutation null models, GMM BIC, seed
and bootstrap stability), grouped cross-validation and shape-only descriptors,
quality-filter bias, and spot/grain duplication (Tables 2-3, S1, S3).
Writes output/cache/stats_results.json.  Read-only w.r.t. the project.

    python cluster_statistics.py            # all grains retained by the tool
    python cluster_statistics.py --primary  # analysis set (Tables 2-3)
"""
from __future__ import annotations

import json
import warnings
from collections import Counter

import numpy as np

from common import (CACHE, FEATS, REGIONS, build_grain_table, choose_k, kmeans2,
                             orient_large, table2_metrics)

warnings.filterwarnings("ignore")


def region_idx(r, region, mask=None):
    m = (r["region"] == region) if region != "All regions" else np.ones(len(r["region"]), bool)
    if mask is not None:
        m &= mask
    return np.where(m)[0]


def per_region_table(r, mask=None, Xn=None, label=""):
    """Clustering and descriptor statistics per region for the grains selected by mask."""
    Xn = r["Xn"] if Xn is None else Xn
    out = {}
    for reg in REGIONS + ["All regions"]:
        idx = region_idx(r, reg, mask)
        k, sil, lab, sils = choose_k(Xn[idx])
        lab2 = kmeans2(Xn[idx])
        t2 = table2_metrics(lab2, r["feats"][idx], r["mount"][idx])
        y = orient_large(lab2, r["feats"][idx, 0])
        t2 = {kk: v for kk, v in t2.items() if kk not in ("n", "n_mounts")}
        out[reg] = dict(n=int(len(idx)), n_mounts=int(len(set(r["mount"][idx]))), k=int(k),
                        silhouette=round(sil, 3),
                        sizes=sorted([int((lab2 == c).sum()) for c in (0, 1)]),
                        **{kk: round(v, 3) if isinstance(v, float) else v for kk, v in t2.items()})
        out[reg]["_labels_large"] = y.tolist()
        print(f"  {label:10s} {reg:14s} n={len(idx):5d} k={k} sil={sil:.3f} "
              f"ESDr={t2['esd_ratio']:.2f} sizeAUC={t2['size_auc']:.2f} "
              f"circδ={t2['circ_delta']:+.2f} brAUC={t2['bright_auc']:.2f} "
              f"descAUC={t2['desc_auc']:.2f} LOMO={t2.get('desc_auc_lomo', float('nan')):.2f} "
              f"shapeAUC={t2['shape_only_auc']:.2f}")
    return out


def ari_between(r, labA, labB, idx_common_A, idx_common_B):
    from sklearn.metrics import adjusted_rand_score
    return float(adjusted_rand_score(labA[idx_common_A], labB[idx_common_B]))


# --------------------------------------------------------------------------
def standards_analysis(r, base):
    """Reference zircons: share, cluster membership, and re-clustering without them."""
    std = r["standard"].astype(bool)
    res = dict(n_total=int(len(std)), n_standard=int(std.sum()),
               pct_standard=round(100 * std.mean(), 1), per_region={})
    for reg in REGIONS + ["All regions"]:
        idx = region_idx(r, reg)
        y = np.array(base[reg]["_labels_large"])
        s = std[idx]
        res["per_region"][reg] = dict(
            n_std=int(s.sum()), pct_std=round(100 * s.mean(), 1),
            std_in_large=int((s & (y == 1)).sum()), std_in_small=int((s & (y == 0)).sum()),
            unk_in_large=int((~s & (y == 1)).sum()), unk_in_small=int((~s & (y == 0)).sum()))
        print(f"  standards {reg:14s} {res['per_region'][reg]}")
    print("[stats] re-clustering without reference zircons")
    res["unknowns_only"] = per_region_table(r, mask=~std, label="unk-only")
    # agreement of unknown grains' labels with and without standards
    for reg in REGIONS + ["All regions"]:
        idx = region_idx(r, reg)
        y_all = np.array(base[reg]["_labels_large"])[~std[idx]]
        y_unk = np.array(res["unknowns_only"][reg]["_labels_large"])
        from sklearn.metrics import adjusted_rand_score
        res["unknowns_only"][reg]["ari_vs_full"] = round(float(adjusted_rand_score(y_all, y_unk)), 3)
        res["unknowns_only"][reg]["agreement"] = round(float((y_all == y_unk).mean()), 3)
    return res


def mount_distribution(r, base, mask=None):
    """Per-mount cluster shares; prediction of cluster from pixel size / mount alone."""
    from scipy.stats import chi2_contingency
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import OneHotEncoder
    mi = json.loads((CACHE / "mount_info.json").read_text())
    res = {"per_mount": {}, "per_region": {}}
    for reg in REGIONS:
        idx = region_idx(r, reg, mask)
        y = np.array(base[reg]["_labels_large"])
        m = r["mount"][idx]
        for mm in sorted(set(m)):
            s = m == mm
            res["per_mount"][mm] = dict(region=reg, n=int(s.sum()),
                                        pct_large=round(100 * y[s].mean(), 1),
                                        grid_um_per_px=round(mi[mm]["aligned_um_per_px"], 3),
                                        sem_um_per_px=round(mi[mm]["sem_um_per_px"], 3),
                                        spot_um=mi[mm]["spot_um"][0])
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        logit = LogisticRegression(max_iter=2000)
        grid = np.log(np.array([mi[x]["aligned_um_per_px"] for x in m]))[:, None]
        semp = np.log(np.array([mi[x]["sem_um_per_px"] for x in m]))[:, None]
        oh = OneHotEncoder().fit_transform(m[:, None]).toarray()
        row = dict(n_mounts=int(len(set(m))))
        for name, X in (("grid_px", grid), ("sem_px", semp), ("mount_id", oh)):
            if len(set(m)) < 2:
                row[name] = None; continue
            p = cross_val_predict(logit, X, y, cv=cv, method="predict_proba")[:, 1]
            row[name] = round(float(roc_auc_score(y, p)), 3)
        if len(set(m)) > 1:
            tab = np.array([[((m == mm) & (y == c)).sum() for c in (0, 1)] for mm in sorted(set(m))])
            chi2, p, dof, _ = chi2_contingency(tab)
            n = tab.sum()
            row.update(chi2=round(float(chi2), 1), chi2_p=float(p),
                       cramers_v=round(float(np.sqrt(chi2 / n)), 3))
        res["per_region"][reg] = row
        print(f"  mount-dist {reg:14s} {row}")
    return res


def cluster_statistics(r, n_null=20, n_boot=50, mask=None):
    """Gaussian-null silhouette, GMM BIC (k=1..6), seed and
    bootstrap stability of the k=2 partition."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(0)
    res = {}
    for reg in REGIONS + ["All regions"]:
        idx = region_idx(r, reg, mask)
        X = r["Xn"][idx]
        lab = kmeans2(X)
        obs = float(silhouette_score(X, lab, metric="cosine"))
        # Null 1: Gaussian with the same mean and covariance (no cluster structure),
        # L2-normalised like the real embeddings, clustered the same way.
        mu, C = X.mean(0), np.cov(X, rowvar=False)
        null_g = []
        for i in range(n_null):
            G = rng.multivariate_normal(mu, C, size=len(X), method="eigh")
            G /= np.linalg.norm(G, axis=1, keepdims=True)
            lg = KMeans(2, n_init=10, random_state=i).fit(G).labels_
            null_g.append(float(silhouette_score(G, lg, metric="cosine")))
        # Null 2: each feature independently permuted (destroys correlations).
        null_p = []
        for i in range(n_null):
            P = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
            P /= np.linalg.norm(P, axis=1, keepdims=True)
            lp = KMeans(2, n_init=10, random_state=i).fit(P).labels_
            null_p.append(float(silhouette_score(P, lp, metric="cosine")))
        # GMM BIC on a 10-D PCA projection, k = 1..6.
        Z = PCA(10, random_state=0).fit_transform(X)
        bic = {k: float(GaussianMixture(k, covariance_type="full", n_init=3,
                                        random_state=0).fit(Z).bic(Z)) for k in range(1, 7)}
        # Stability: 50 seeds (n_init=1) and 50 bootstrap resamples.
        seeds = [KMeans(2, n_init=1, random_state=s).fit(X).labels_ for s in range(50)]
        ari_seed = [adjusted_rand_score(lab, s) for s in seeds]
        ari_boot = []
        for b in range(n_boot):
            bi = rng.choice(len(X), len(X), replace=True)
            km = KMeans(2, n_init=10, random_state=b).fit(X[bi])
            ari_boot.append(adjusted_rand_score(lab, km.predict(X)))
        # Bimodality of the projection onto the line joining the two centroids.
        km = KMeans(2, n_init=10, random_state=0).fit(X)
        d = km.cluster_centers_[1] - km.cluster_centers_[0]
        proj = X @ (d / np.linalg.norm(d))
        from scipy.stats import kurtosis, skew
        g, kk = skew(proj), kurtosis(proj)          # excess kurtosis
        n = len(proj)
        bc = (g ** 2 + 1) / (kk + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
        res[reg] = dict(sil_obs=round(obs, 3),
                        sil_null_gauss_mean=round(float(np.mean(null_g)), 3),
                        sil_null_gauss_max=round(float(np.max(null_g)), 3),
                        sil_null_perm_mean=round(float(np.mean(null_p)), 3),
                        sil_null_perm_max=round(float(np.max(null_p)), 3),
                        gmm_bic=bic, gmm_best_k=int(min(bic, key=bic.get)),
                        ari_seed_min=round(float(np.min(ari_seed)), 3),
                        ari_seed_median=round(float(np.median(ari_seed)), 3),
                        ari_boot_median=round(float(np.median(ari_boot)), 3),
                        ari_boot_p05=round(float(np.percentile(ari_boot, 5)), 3),
                        bimodality_coeff=round(float(bc), 3))
        print(f"  stats {reg:14s} {res[reg]}")
    return res


def filter_bias(r):
    """Exclusions per mount; size implied by the 2 % frame filter."""
    ex = r["excluded"]
    mi = json.loads((CACHE / "mount_info.json").read_text())
    res = {}
    for mm in sorted(mi):
        e = [x for x in ex if x[0] == mm]
        win = 14 * mi[mm]["spot_um"][0]
        kept = r["mount"] == mm
        esd = r["feats"][kept, 0]
        esd_ex = np.array([float(x[4]) for x in e if x[2] == "no_central_grain"], float)
        res[mm] = dict(region=mi[mm]["region"], window_um=win,
                       min_esd_um=round(float(win * np.sqrt(4 * 0.02 / np.pi)), 1),
                       n_crops=int(kept.sum() + len(e)),
                       n_empty=int(sum(x[2] == "empty_black" for x in e)),
                       n_no_grain=int(sum(x[2] == "no_central_grain" for x in e)),
                       n_kept=int(kept.sum()),
                       pct_excluded=round(100 * len(e) / (kept.sum() + len(e)), 1),
                       esd_kept_median=round(float(np.nanmedian(esd)), 1),
                       esd_excluded_median=(round(float(np.nanmedian(esd_ex)), 1)
                                            if len(esd_ex) else None))
    return res


def duplicates(r):
    """Unknown spots whose isolated grains coincide (two spots, one grain)."""
    res = {}
    total = 0
    for mm in sorted(set(r["mount"])):
        s = np.where((r["mount"] == mm) & ~r["standard"].astype(bool))[0]
        xy = np.column_stack([r["stage_x"][s], r["stage_y"][s]])
        esd = r["feats"][s, 0]
        n = 0
        for i in range(len(s)):
            d = np.hypot(*(xy[i + 1:] - xy[i]).T)
            j = np.where(d < 0.5 * np.maximum(esd[i], esd[i + 1:]))[0]
            for jj in j:
                jj = i + 1 + jj
                if abs(esd[i] - esd[jj]) / max(esd[i], esd[jj]) < 0.10:
                    n += 1
        res[mm] = n
        total += n
    res["total_pairs"] = total
    return res


def main():
    r = build_grain_table()
    r["standard"] = r["standard"].astype(bool)
    print("[stats] baseline (reproduces Tables 1-2)")
    base = per_region_table(r, label="baseline")
    out = dict(baseline=base)
    print("[stats] reference zircons")
    out["standards"] = standards_analysis(r, base)
    print("[stats] cluster distribution across mounts")
    out["mount_distribution"] = mount_distribution(r, base)
    print("[stats] filter bias")
    out["filter_bias"] = filter_bias(r)
    for k, v in out["filter_bias"].items():
        print(f"  {k:32s} {v}")
    out["duplicates"] = duplicates(r)
    print(f"  duplicate pairs: {out['duplicates']}")
    print("[stats] cluster-structure statistics")
    out["cluster_stats"] = cluster_statistics(r)

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
        return o
    (CACHE / "stats_results.json").write_text(json.dumps(strip(out), indent=2, default=float))
    # keep labels for other scripts
    np.savez(CACHE / "baseline_labels.npz",
             **{reg: np.array(base[reg]["_labels_large"]) for reg in base})
    print("[stats] wrote output/cache/stats_results.json")


def main_primary():
    """Same statistics on the analysis set: unknown grains, 15-um-spot mounts."""
    r = build_grain_table()
    r["standard"] = r["standard"].astype(bool)
    mask = ~r["standard"] & (r["mount"] != "#7 Z1401 BSE0000_stitch")
    print("[primary] Tables 1-2")
    base = per_region_table(r, mask=mask, label="primary")
    out = dict(tables=base)
    out["mount_distribution"] = mount_distribution(r, base, mask)
    print("[primary] cluster-structure statistics")
    out["cluster_stats"] = cluster_statistics(r, mask=mask)

    def strip(o):
        if isinstance(o, dict):
            return {k: strip(v) for k, v in o.items() if not str(k).startswith("_")}
        return o
    (CACHE / "primary_results.json").write_text(json.dumps(strip(out), indent=2, default=float))
    print("[primary] wrote output/cache/primary_results.json")


if __name__ == "__main__":
    import sys
    main_primary() if "--primary" in sys.argv else main()
