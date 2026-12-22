#!/usr/bin/env python
"""Write the LaTeX tables of the manuscript and supplement from the analysis
results (output/cache/*.json, grains.npz).  Output: tables/*.tex.  Read-only.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from common import CACHE, REGIONS, TABLES, build_grain_table, parse_scancsv, SCANCSV, is_standard

OUT = TABLES
Z1401 = "#7 Z1401 BSE0000_stitch"
# Mount / grain counts used in captions; filled in main() from the data.
CNT = {}

# Geological context of the samples (Supplementary Table S2), supplied by L. Pompe
# (Reviewer requested details - LP.docx, Dec. 2026).  Region is taken from regions.csv.
GEOLOGY = {
    "#1 SA2": ("Sandstone", "Fluvial", "Peninsula Fm", "Ordovician"),
    "#5 SA3": ("Sandstone", "Fluvial", "Adelaide Fm", "Permian"),
    "#6 SA1": ("Sandstone", "Shallow marine", "Wittenberg Gp", "Devonian"),
    "#2 Nubian SS": ("Sandstone", "Fluvial--shallow marine", "Umm Ishrin Sandstone", "Cambrian"),
    "#1 Z2602": ("Sandstone", "Lacustrine", "Green River Fm", "Eocene"),
    "#2 Z2801": ("Sandstone", "Fluvial--shallow marine", "Tapeats Fm", "Cambrian"),
    "#3 Z2702": ("Sandstone", "Fluvial", "Bridger Fm", "Eocene"),
    "#4 WY02": ("Sandstone", "Fluvial--shallow marine", "Lance Fm", "Cretaceous"),
    "#4 Z2703": ("Quartzite", "Fluvial--shallow marine", "Uinta Mountain Gp", "Neoproterozoic"),
    "#6 ASF-22C": ("Sandstone", "Eolian", "Coconino Fm", "Permian"),
    "#7 Z1401": ("Shale", "Marine", "Mancos Gp", "Cretaceous"),
    "#2 Z1003": ("Sandstone", "Eolian", "Entrada Fm", "Jurassic"),
    "#1 Z1206": ("Sandstone", "Eolian", "Navajo Fm (Carmel)", "Jurassic"),
    "#3 BO04": ("Sandstone", "Fluvial", "Luribay Fm", "Paleogene"),
    "#3 Z0701": ("Sandstone", "Eolian", "Navajo Fm (Navajo)", "Jurassic"),
    "#4 Z0814": ("Sandstone", "Eolian", "Navajo Fm (giant pipe)", "Jurassic"),
    "#5 B23.03D": ("Sandstone", "Lacustrine", "El Molino Fm", "Cretaceous"),
}
REG_ABBR = {"Southern Africa": "AF", "Middle East": "ME", "North America": "NA", "South America": "SA"}


def short(m):
    return m.replace(" BSE0000_stitch", "").replace(" BSE_stitch", "")


def tex_esc(s):
    return s.replace("#", r"\#").replace("_", r"\_")


def mount_table(r, mi):
    """Main-text Table 1: data and imaging conditions per mount."""
    ex = Counter((e[0], e[2]) for e in r["excluded"])
    rows = []
    order = sorted(mi, key=lambda m: (REGIONS.index(mi[m]["region"]), m))
    for m in order:
        v = mi[m]
        sp = parse_scancsv(SCANCSV / f"{m}.scancsv")
        n_std = sum(is_standard(s["name"]) for s in sp)
        kept_unk = int(((r["mount"] == m) & ~r["standard"].astype(bool)).sum())
        rows.append(
            f"{tex_esc(short(m))} & {REG_ABBR[v['region']]} & {len(sp) - n_std} / {n_std} & "
            f"{v['spot_um'][0]:g} & {v['mosaic_um_per_px']:.2f} & "
            f"{v['sem_px'][0]}$\\times${v['sem_px'][1]} & {v['sem_fov_um'][0] / 1000:.1f}$\\times$"
            f"{v['sem_fov_um'][1] / 1000:.1f} & {v['sem_um_per_px']:.2f} & "
            f"{v['aligned_um_per_px']:.2f} & {kept_unk} \\\\")
    body = "\n".join(rows)
    tot_unk = int((~r["standard"].astype(bool)).sum())
    return (r"""\begin{table}[tbp]
  \centering
  \caption{Data and imaging conditions per mount. Spots: selected Chromium spots on
  unknown (detrital) grains / reference zircons (FC-1, Sri Lanka, R33). Spot: laser spot
  diameter recorded in the spot list. Mosaic: pixel size of the Chromium optical mosaic.
  SEM image: size of the stitched BSE image and its field of view (FOV). SEM px: native
  BSE pixel size, from the mosaic pixel size and the fitted similarity scale. The tool's
  crops are resampled from the native BSE image at a common 2.5\,$\mu$m/px for every mount.
  Mosaic grid: pixel size of the BSE image warped into the mosaic grid (capped at
  12{,}288\,px per side), from which the quick-look crops of the sensitivity analysis are
  cut. Grains: unknown grains retained after the quality filters.
  Region: AF Southern Africa, ME Middle East, NA North America, SA South America.}
  \label{tab:mounts}
  \scriptsize
  \setlength{\tabcolsep}{2.6pt}
  \begin{tabular}{llrrrrrrrr}
    \toprule
    Mount & Reg. & Spots & Spot & Mosaic & SEM image & FOV & SEM px & Mosaic grid & Grains \\
     & & unk./std. & ($\mu$m) & ($\mu$m/px) & (px) & (mm) & ($\mu$m/px) & ($\mu$m/px) & \\
    \midrule
""" + body + r"""
    \midrule
    \multicolumn{9}{l}{Total (""" + str(CNT["mounts"]) + r""" mounts)} & """ + str(tot_unk) + r""" \\
    \bottomrule
  \end{tabular}
\end{table}
""")


def f2(x, nd=2):
    return "---" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def sgn(x):
    return "---" if x is None else (f"$-{abs(x):.2f}$" if x < 0 else f"$+{x:.2f}$")


REGS = REGIONS + ["All regions"]


def oriented_sizes(r, g):
    """(n larger-grain cluster, n smaller-grain cluster) for the analysis set."""
    from common import kmeans2, orient_large
    mask = (~r["standard"].astype(bool)) & (r["mount"] != Z1401)
    if g != "All regions":
        mask &= r["region"] == g
    idx = np.where(mask)[0]
    y = orient_large(kmeans2(r["Xn"][idx]), r["feats"][idx, 0])
    return int((y == 1).sum()), int((y == 0).sum())


def tab_clusters(P, r):
    """Main Table 2: clustering and cluster-structure statistics (analysis set)."""
    T, S = P["tables"], P["cluster_stats"]
    rows = []
    for g in REGS:
        t, s = T[g], S[g]
        # orientation from a recomputation; counts from the saved results (a grain on the
        # boundary can flip between runs because of floating-point non-determinism)
        ol, _ = oriented_sizes(r, g)
        a0, a1 = t["sizes"]
        nl, ns = (a0, a1) if abs(ol - a0) <= abs(ol - a1) else (a1, a0)
        rows.append(f"{g} & {t['n_mounts']} & {t['n']} & {t['k']} & {nl} / {ns} & "
                    f"{s['sil_obs']:.2f} & {s['sil_null_gauss_mean']:.2f} ({s['sil_null_gauss_max']:.2f}) & "
                    f"{s['gmm_best_k']} & {s['ari_seed_median']:.2f} & {s['ari_boot_median']:.2f} "
                    f"({s['ari_boot_p05']:.2f}) \\\\" + (" \\midrule" if g == "South America" else ""))
    return (r"""\begin{table}[tbp]
  \centering
  \caption{Clustering of the analysis set (unknown grains from the """ + str(CNT["as_mounts"]) + r""" mounts with 15\,$\mu$m
  spots). $k$: number of clusters selected by the mean cosine silhouette ($k=2,\dots,10$).
  Sizes: grains in the larger-grain / smaller-grain cluster. Sil.: observed cosine
  silhouette of the $k=2$ partition. Null sil.: mean (maximum) silhouette of the same
  procedure applied to 20 Gaussian samples with the embedding's mean and covariance
  (no cluster structure). GMM $k$: number of components (1--6) minimizing the BIC of a
  full-covariance Gaussian mixture on the 10 leading principal components. Stability:
  median adjusted Rand index (ARI) between the reported partition and 50 single-start
  $k$-means runs with different seeds, and median (5th percentile) ARI over 50 bootstrap
  resamples.}
  \label{tab:clusters}
  \scriptsize
  \setlength{\tabcolsep}{2.5pt}
  \begin{tabular}{lrrrrrrrrr}
    \toprule
    Region & Mounts & Grains & $k$ & Sizes & Sil. & Null sil. & GMM $k$ & \multicolumn{2}{c}{Stability (ARI)} \\
    \cmidrule(lr){9-10}
     & & & & & & & & seeds & bootstrap \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def tab_validation(V):
    rows = []
    for g in REGS:
        v = V[g]
        rows.append(f"{g} & {v['esd_ratio']:.2f} & {v['size_auc']:.2f} & {sgn(v['circ_delta'])} & "
                    f"{v['bright_auc']:.2f} & {v['desc_auc']:.2f} & {f2(v.get('desc_auc_lomo'))} & "
                    f"{v['shape_only_auc']:.2f} & {f2(v.get('cramers_v_mount'))} \\\\"
                    + (" \\midrule" if g == "South America" else ""))
    return (r"""\begin{table}[tbp]
  \centering
  \caption{Classical morphometrics of the two clusters (analysis set). ESD ratio: median
  equivalent diameter of the larger-grain cluster over that of the smaller-grain cluster.
  Size AUC, Bright.\ AUC: single-descriptor separability of the clusters by equivalent
  diameter and by mean BSE brightness. Circ.\ $\delta$: Cliff's $\delta$ of circularity,
  larger- versus smaller-grain cluster (negative: larger grains less circular). Desc.\
  AUC: cross-validated AUC of a logistic model predicting cluster membership from the
  nine descriptors, with grain-level stratified five-fold (5-fold) and leave-one-mount-out
  (LOMO) splits; Shape AUC uses only the five outline-shape descriptors. $V$: Cram\'er's
  $V$ between cluster and mount. Definitions in Supplementary Section~S3.}
  \label{tab:validation}
  \small
  \setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{lrrrrrrrr}
    \toprule
     & ESD & Size & Circ. & Bright. & \multicolumn{2}{c}{Desc.\ AUC} & Shape & \\
    \cmidrule(lr){6-7}
    Region & ratio & AUC & $\delta$ & AUC & 5-fold & LOMO & AUC & $V$ \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def tab_sensitivity(VR, main=True):
    """Main Table 4 (compact: All regions + per-region size AUC) or full supplement table."""
    variants = [("dinov3|all", "(1) All grains"),
                ("dinov3|unknowns", f"(2) Unknowns, {CNT['mounts']} mounts"),
                ("dinov3|unknowns_no_Z1401", "(3) Analysis set"),
                ("grid606|unknowns_no_Z1401", "(4) (3) at 6.06\\,$\\mu$m/px"),
                ("mosaicgrid|unknowns_no_Z1401", "(5) (3), mosaic-grid crops"),
                ("mosaicgrid|unknowns", "(6) (2), mosaic-grid crops"),
                ("mosaicgrid|unknowns_fine_grid", "(7) (6), fine-grid mounts")]
    if main:
        rows = []
        for key, lab in variants:
            v = VR[key]
            a = v["All regions"]
            sz = "/".join(f2(v[g]["size_auc"]) if g in v else "---" for g in REGIONS)
            rows.append(f"{lab} & {a['n']} & {a['k']} & {a['sil']:.2f} & {sz} & "
                        f"{sgn(a['circ_delta'])} & {a['bright_auc']:.2f} & {f2(a.get('cramers_v_mount'))} & "
                        f"{f2(a.get('ari_vs_ref'))} \\\\")
        return (r"""\begin{table}[tbp]
  \centering
  \caption{Sensitivity of the clustering to reference zircons, crop window and image
  resolution. (1) all """ + str(CNT["all"]) + r""" grains retained by the tool, including reference zircons; (2) unknown grains of all """ + str(CNT["mounts"]) + r""" mounts; (3) analysis set (unknown grains, """ + str(CNT["as_mounts"]) + r"""
  mounts with 15\,$\mu$m spots); rows (1)--(3) use the tool's crops, resampled from the
  native BSE images at 2.5\,$\mu$m/px; (4) analysis set with every isolated grain
  downsampled further to 6.06\,$\mu$m/px; (5) analysis set cut from the BSE image warped
  into each mount's optical-mosaic grid (0.50--6.06\,$\mu$m/px; the quick-look mode);
  (6) as (2), mosaic-grid crops; (7) as (6), only the """ + str(CNT["fine"]) + r""" mounts with a mosaic grid
  $\le$""" + f"{CNT['fine_max']:.2f}" + r"""\,$\mu$m/px. Columns refer to all regions pooled, except Size AUC, given per region
  (AF / ME / NA / SA). $V$: Cram\'er's $V$ between cluster and mount. ARI: agreement with
  the partition of the same grains from the 2.5\,$\mu$m/px crops (rows 4--7). Per-region values
  in Supplementary Table~S4.}
  \label{tab:sensitivity}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{lrrrcrrrr}
    \toprule
    Data / images & $n$ & $k$ & Sil. & Size AUC (AF/ME/NA/SA) & Circ.\ $\delta$ & Bright. & $V$ & ARI \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    rows = []
    for key, lab in variants:
        v = VR[key]
        rows.append(r"\multicolumn{10}{l}{\textit{" + lab + r"}} \\")
        for g in REGS:
            if g not in v:
                continue
            a = v[g]
            rows.append(f"\\quad {g} & {a['n']} & {a['k']} & {a['sil_k2']:.2f} & {a['esd_ratio']:.2f} & "
                        f"{a['size_auc']:.2f} & {sgn(a['circ_delta'])} & {a['bright_auc']:.2f} & "
                        f"{f2(a.get('desc_auc_lomo'))} & {f2(a.get('cramers_v_mount'))} \\\\")
    return (r"""\begin{table}[p]
  \centering
  \caption{Full results of the sensitivity analyses (Table~4 of the main text), per
  region. Sil.: cosine silhouette of the $k=2$ partition. LOMO: leave-one-mount-out
  descriptor AUC. $V$: Cram\'er's $V$ between cluster and mount.}
  \label{tab:s-sensitivity}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{lrrrrrrrrr}
    \toprule
    Subset / region & $n$ & $k$ & Sil. & ESD ratio & Size AUC & Circ.\ $\delta$ & Bright.\ AUC & LOMO & $V$ \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


BACKBONES = [("dinov3", "DINOv3 ViT-S/16", "self-sup."),
             ("dinov2_s", "DINOv2 ViT-S/14", "self-sup."),
             ("clip_b16", "CLIP ViT-B/16", "image--text"),
             ("resnet50", "ResNet-50", "supervised"),
             ("descriptors", "Descriptors (9)", "hand-crafted")]


def tab_backbones(VR, main=True):
    if main:
        rows = []
        for key, name, kind in BACKBONES:
            v = VR[f"{key}|unknowns_no_Z1401"]
            sz = "/".join(f2(v[g]["size_auc"]) for g in REGIONS)
            vv = "/".join(f2(v[g].get("cramers_v_mount")) for g in ("Southern Africa", "North America", "South America"))
            ari = "---" if key == "dinov3" else f2(v["All regions"].get("ari_vs_ref"))
            rows.append(f"{name} & {kind} & {sz} & {vv} & {v['All regions']['sil']:.2f} & {ari} \\\\")
        return (r"""\begin{table}[tbp]
  \centering
  \caption{Comparison of image representations on the analysis set (unknown grains of the """ + str(CNT["as_mounts"]) + r""" mounts
  with 15\,$\mu$m spots; $k=2$ per region). Size AUC per region (AF / ME / NA / SA). $V$: Cram\'er's $V$ between
  cluster and mount (AF / NA / SA; the Middle East has one mount). Sil.: cosine silhouette
  of the pooled $k=2$ partition (for the descriptors: standardized, then L2-normalized
  like the embeddings). Training: self-supervised on images, image--text contrastive, supervised
  on ImageNet labels, or hand-crafted. ARI: agreement with the DINOv3 partition (pooled). Full results in
  Supplementary Table~S5.}
  \label{tab:backbones}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{llcccc}
    \toprule
    Representation & Training & Size AUC (AF/ME/NA/SA) & $V$ (AF/NA/SA) & Sil. & ARI \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    rows = []
    for key, name, kind in BACKBONES:
        v = VR[f"{key}|unknowns_no_Z1401"]
        rows.append(r"\multicolumn{9}{l}{\textit{" + name + r"}} \\")
        for g in REGS:
            a = v[g]
            rows.append(f"\\quad {g} & {a['k']} & {a['sil_k2']:.2f} & {a['esd_ratio']:.2f} & "
                        f"{a['size_auc']:.2f} & {sgn(a['circ_delta'])} & {a['bright_auc']:.2f} & "
                        f"{f2(a.get('cramers_v_mount'))} & "
                        f"{'---' if key == 'dinov3' else f2(a.get('ari_vs_ref'))} \\\\")
    return (r"""\begin{table}[p]
  \centering
  \caption{Comparison of image representations, per region (analysis set: unknown grains, """ + str(CNT["as_mounts"]) + r""" mounts).
  $k$: silhouette-selected number of clusters; all other columns refer to the $k=2$
  partition. ARI: agreement with the DINOv3 partition of the same region.}
  \label{tab:s-backbones}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{lrrrrrrrr}
    \toprule
    Representation / region & $k$ & Sil. & ESD ratio & Size AUC & Circ.\ $\delta$ & Bright.\ AUC & $V$ & ARI \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def supp_mount_details(r, mi, P, S):
    """Per-mount laser settings, spot/crop/filter counts, reference zircons, cluster share."""
    from common import parse_scancsv, SCANCSV
    FB = S["filter_bias"]
    MD = P["mount_distribution"]["per_mount"]
    order = sorted(mi, key=lambda m: (REGIONS.index(mi[m]["region"]), m))
    rows = []
    for m in order:
        v, fb = mi[m], FB[m]
        sp = parse_scancsv(SCANCSV / f"{m}.scancsv")
        kept = r["mount"] == m
        std_kept = int((kept & r["standard"].astype(bool)).sum())
        share = f"{MD[m]['pct_large']:.0f}" if m in MD else "---"
        rows.append(f"{tex_esc(short(m))} & {v['fluence'][0]:.2f} & {v['reprate'][0]:g} & {v['shots'][0]} & "
                    f"{len(sp)} & {fb['n_crops']} & {fb['n_empty']} & {fb['n_no_grain']} & "
                    f"{fb['min_esd_um']:.0f} & {std_kept} & {int(kept.sum()) - std_kept} & {share} \\\\")
    t1 = (r"""\noindent\Cref{tab:s-mounts} lists, per mount, the laser settings recorded in the
Chromium spot list, the number of selected spots and crops, the crops removed by each
quality filter, the smallest grain that can pass the 2\% frame-fraction filter (as an
equivalent diameter, $D_{\min}=W\sqrt{0.08/\pi}$ for a crop window of side $W$), the
retained reference-zircon and unknown grains, and the share of the mount's analyzed grains
assigned to the larger-grain cluster of its region. Sample-level geological information
is given in \cref{tab:s-geology}.

\begin{table}[p]
  \centering
  \caption{Per-mount acquisition settings, filtering and cluster shares. Fluence
  (J\,cm$^{-2}$), repetition rate (Hz) and shots: ablation settings recorded in the
  \texttt{.scancsv} file. Spots: selected spots. Crops: crops written (one per selected
  spot). Empty / No grain: crops removed by the empty-crop and the 2\% frame-fraction
  filters. $D_{\min}$: smallest equivalent diameter that passes the frame-fraction filter.
  Std.\ / Unk.: retained reference-zircon and unknown grains. Large (\%): share of the
  mount's analysis-set grains in the larger-grain cluster of its region.}
  \label{tab:s-mounts}
  \scriptsize
  \setlength{\tabcolsep}{1.9pt}
  \begin{tabular}{lrrrrrrrrrrr}
    \toprule
    Mount & Fluence & Rate & Shots & Spots & Crops & Empty & No grain & $D_{\min}$ ($\mu$m) & Std. & Unk. & Large (\%) \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[p]
  \centering
  \caption{Geological context of the samples (lithology, depositional environment,
  stratigraphic unit and age).}
  \label{tab:s-geology}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{ll>{\raggedright\arraybackslash}p{1.5cm}>{\raggedright\arraybackslash}p{2.1cm}>{\raggedright\arraybackslash}p{2.9cm}l}
    \toprule
    Mount & Region & Lithology & Depositional env. & Stratigraphic unit & Age \\
    \midrule
""" + "\n".join(f"{tex_esc(short(m))} & {mi[m]['region']} & " + " & ".join(GEOLOGY[short(m)]) + " \\\\" for m in order) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    return t1


def supp_stats(P, S):
    rows = []
    for lab, src in ((f"Analysis set (unknowns, {CNT['as_mounts']} mounts)", P["cluster_stats"]),
                     (f"All {CNT['all']} grains retained by the tool, incl.\\ reference zircons", S["cluster_stats"])):
        rows.append(r"\multicolumn{9}{l}{\textit{" + lab + r"}} \\")
        for g in REGS:
            s = src[g]
            bic = s["gmm_bic"]
            dbic = float(bic["1"]) - float(bic["2"]) if "1" in bic else float(bic[1]) - float(bic[2])
            rows.append(f"\\quad {g} & {s['sil_obs']:.3f} & {s['sil_null_gauss_mean']:.3f} & "
                        f"{s['sil_null_gauss_max']:.3f} & {s['sil_null_perm_mean']:.3f} & "
                        f"{s['gmm_best_k']} & {dbic:.0f} & {s['bimodality_coeff']:.2f} & "
                        f"{s['ari_seed_min']:.2f} / {s['ari_boot_p05']:.2f} \\\\")
    return (r"""\noindent For each region, the observed cosine silhouette of the $k=2$ $k$-means
partition is compared with two null models that contain no cluster structure: (i) 20
samples from a multivariate Gaussian with the embedding's mean and covariance and (ii) 20
copies of the embedding with each of the 384 dimensions independently permuted across
grains (which destroys all correlations). Each null sample is L2-normalized and clustered
exactly as the data. A Gaussian mixture (full covariance, 1--6 components) is fitted to
the 10 leading principal components and scored by the Bayesian information criterion
(BIC); $\Delta$BIC$_{1-2}>0$ favors two components over one. The bimodality coefficient
$b=(g^2+1)/(\kappa+3(n-1)^2/((n-2)(n-3)))$ of the projection onto the line through the two
centroids ($g$: skewness, $\kappa$: excess kurtosis) exceeds 0.555 for bimodal
distributions. Stability is the minimum ARI over 50 seeds and the 5th-percentile ARI over
50 bootstrap resamples.

\begin{table}[tbp]
  \centering
  \caption{Cluster-structure statistics. Sil.: observed cosine silhouette ($k=2$). Gauss
  mean/max and Perm mean: silhouettes under the Gaussian and the permutation null models.
  GMM $k$: BIC-optimal number of mixture components. $b$: bimodality coefficient.}
  \label{tab:s-stats}
  \scriptsize
  \setlength{\tabcolsep}{1.8pt}
  \begin{tabular}{lrrrrrrrr}
    \toprule
    Data / region & Sil. & Gauss mean & Gauss max & Perm mean & GMM $k$ & $\Delta$BIC$_{1-2}$ & $b$ & ARI min / p05 \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}

\noindent\textbf{Reference zircons.} """ + standards_text(S) + "\n")


def standards_text(S):
    st = S["standards"]
    pr = st["per_region"]
    s = (f"Of the {CNT['all']} grains retained by the tool, {st['n_standard']} "
         f"({st['pct_standard']}\\%) were reference zircons. Per region: " +
         "; ".join(f"{g} {pr[g]['n_std']} ({pr[g]['pct_std']}\\%), of which {pr[g]['std_in_large']} "
                   f"in the larger-grain cluster" for g in REGIONS) +
         f". In total, {pr['All regions']['std_in_large']} of the {st['n_standard']} reference "
         f"zircons fell in the larger-grain cluster. Re-clustering without them changed the "
         f"assignments of the unknown grains by ARI " +
         ", ".join(f"{st['unknowns_only'][g]['ari_vs_full']:.2f} ({g})" for g in REGIONS) + ".")
    return s


def supp_texture_controls(TC, PT):
    lab = {"a_paper_setting": f"All {CNT['all']} grains retained by the tool",
           "b_unknowns": f"Unknowns, {CNT['mounts']} mounts",
           "c_unknowns_plus_pixel_and_mount": "Unknowns; descriptors + pixel sizes + mount identity",
           "d_unknowns_within_mount": "Unknowns; within mount (mount means removed)",
           "e_unknowns_fine_grid": f"Unknowns, {CNT['fine']} mounts with mosaic grid $\\le$" + f"{CNT['fine_max']:.2f}" + "\\,$\\mu$m/px",
           "f_unknowns_mosaicgrid": "Unknowns; mosaic-grid crops",
           "g_unknowns_mosaicgrid_within_mount": "Unknowns; mosaic-grid crops, within mount"}
    rows = [f"{lab[k]} & {v['n']} & {v['texture_mean_emb']:.2f} & {v['texture_mean_desc']:.2f} \\\\"
            for k, v in TC["texture"].items()]
    rows.insert(0, r"\multicolumn{4}{l}{\textit{Analysis set (unknowns, " + str(CNT["as_mounts"]) + r" mounts)}} \\")
    rows.insert(1, f"\\quad As in Fig.~5 & {PT['plain']['n']} & {PT['plain']['texture_mean_emb']:.2f} & "
                   f"{PT['plain']['texture_mean_desc']:.2f} \\\\")
    rows.insert(2, f"\\quad Descriptors + pixel sizes + mount & {PT['acq']['n']} & "
                   f"{PT['acq']['texture_mean_emb']:.2f} & {PT['acq']['texture_mean_desc']:.2f} \\\\")
    rows.insert(3, f"\\quad Within mount & {PT['within']['n']} & {PT['within']['texture_mean_emb']:.2f} & "
                   f"{PT['within']['texture_mean_desc']:.2f} \\\\")
    rows.insert(4, r"\multicolumn{4}{l}{\textit{Other subsets}} \\")
    return (r"""\noindent Mean predictability (five-fold cross-validated Spearman $\rho$) of the six
interior-texture features from the DINOv3 embedding and from the classical
descriptors, under controls for acquisition. ``Pixel sizes + mount identity'' adds the
log mosaic-grid pixel size, the log native SEM pixel size and a one-hot mount indicator to
the descriptors; ``within mount'' subtracts each mount's mean from the embedding, the
descriptors and the texture features before fitting. Unless stated otherwise, the
embedding and the texture features are measured on the tool's crops, resampled from the
native BSE images at a common 2.5\,$\mu$m\,px$^{-1}$; ``mosaic-grid crops'' measures both on
the quick-look crops cut from the BSE image warped into each mount's optical-mosaic grid.

\begin{table}[tbp]
  \centering
  \caption{Interior-texture predictability under acquisition controls (mean over the six
  texture features).}
  \label{tab:s-texctrl}
  \small
  \begin{tabular}{p{7.2cm}rrr}
    \toprule
    Setting & $n$ & Embedding & Descriptors \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}

\noindent\textbf{Shape twins.} Among pairs of nearest neighbors in descriptor space (analysis
set, $n=""" + str(PT["shape_twin"]["n"]) + r"""$), the embedding distance correlates with the
interior-texture difference at Spearman $\rho=""" + f"{PT['shape_twin']['rho_emb_vs_texture']:.2f}" +
            r"""$ and with the residual shape difference at $\rho=""" +
            f"{PT['shape_twin']['rho_emb_vs_shape']:.2f}" + r"""$.

\noindent\textbf{Independent segmentation.} We attempted to re-measure each grain on its
reflected-light mosaic crop with the tool's optical isolation mode, to obtain descriptors
from an independent mask. This segmentation is not reliable on these mosaics (Spearman
$\rho=""" + f"{TC['optical_vs_sem_esd_spearman']:.2f}" + r"""$ between optical and BSE equivalent
diameters over """ + str(TC["optical_n"]) + r""" grains; per mount """ + _rng([v["rho"] for v in TC["optical_per_mount"].values()]) +
            r"""), so it could not be used. The optical equivalent diameters were a median of """ +
            _rng([v["median_ratio"] for v in TC["optical_per_mount"].values()], 1) + r""" times the BSE ones:
in reflected light many grains differ little in brightness from the epoxy, and the optical
threshold merges the grain with its surroundings or with neighbouring grains (Fig.~\ref{fig:s-regcheck},
yellow outlines). The BSE grains themselves lie on their optical counterparts (Section~\ref{sec:s-registration}).
""" + texture_coverage_text(TC))


def _rng(v, nd=2):
    v = sorted(v)
    f = (lambda x: f"${x:+.{nd}f}$".replace("+", "") if x >= 0 else f"$-{abs(x):.{nd}f}$") if nd == 2 else (lambda x: f"{x:.{nd}f}")
    return f"{f(v[0])} to {f(v[-1])}"


def texture_coverage_text(TC):
    c, rb = TC["texture_coverage"], TC["texture_robustness"]
    q, e = c["esd_retained_q"], c["esd_excluded_q"]
    rows = []
    lab = {"min_half_6px": "$\\ge$12$\\times$12\\,px (30\\,$\\mu$m; as used)",
           "min_half_8px": "$\\ge$16$\\times$16\\,px (40\\,$\\mu$m)",
           "min_half_10px": "$\\ge$20$\\times$20\\,px (50\\,$\\mu$m)",
           "min_half_12px": "$\\ge$24$\\times$24\\,px (60\\,$\\mu$m)"}
    for k, v in rb.items():
        name = lab.get(k) or (k.replace("size_", "").capitalize() + f" grains ({v['esd_range'][0]:.0f}--{v['esd_range'][1]:.0f}\\,$\\mu$m)")
        if k == "size_small":
            rows.append(r"\multicolumn{6}{l}{\textit{Size terciles of the retained grains (minimum patch as used)}} \\")
        a, w = v["all"], v["within_mount"]
        rows.append(f"\\quad {name} & {a['n']} & {a['texture_mean_emb']:.2f} & {a['texture_mean_desc']:.2f} & "
                    f"{w['texture_mean_emb']:.2f} & {w['texture_mean_desc']:.2f} \\\\")
    rows.insert(0, r"\multicolumn{6}{l}{\textit{Minimum GLCM patch (largest inscribed square)}} \\")
    return (r"""
\noindent\textbf{Grains with measurable texture.} The GLCM features are computed on the largest
square inscribed in the grain, which must measure at least 12$\times$12 pixels (30\,$\mu$m at
2.5\,$\mu$m per pixel); """ + str(c["n_excluded_below_min_patch"]) + r""" of the """ + str(c["n_analysis_set"]) +
            r""" grains of the analysis set have a smaller inscribed square, and """ + str(c["n_excluded_other"]) +
            r""" others no valid texture vector, so the texture analyses use """ + str(c["n_texture"]) + r""" grains.
The excluded grains are the small ones: median equivalent diameter """ + f"{e[1]:.0f}" + r"""\,$\mu$m
(interquartile range """ + f"{e[0]:.0f}--{e[2]:.0f}" + r"""), against """ + f"{q[1]:.0f}" + r"""\,$\mu$m
(""" + f"{q[0]:.0f}--{q[2]:.0f}" + r""") for the retained grains. \Cref{tab:s-texsize} repeats the
comparison with larger minimum patches and within thirds of the retained grains' size distribution.

\begin{table}[tbp]
  \centering
  \caption{Interior-texture predictability (mean Spearman $\rho$ over the six features) by
  minimum GLCM patch and by grain size (analysis set). All: across mounts; within: mount means
  removed. Emb.: DINOv3 embedding; Desc.: nine classical descriptors.}
  \label{tab:s-texsize}
  \scriptsize
  \begin{tabular}{lrrrrr}
    \toprule
    Grains & $n$ & Emb.\ (all) & Desc.\ (all) & Emb.\ (within) & Desc.\ (within) \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")


def supp_registration(RG, SO=None, RI=None):
    order = sorted([m for m in RG if not m.startswith("_")],
                   key=lambda m: (REGIONS.index(RG[m]["region"]), m))
    rows = [f"{tex_esc(short(m))} & {REG_ABBR[RG[m]['region']]} & {RG[m]['um_per_px']:.2f} & "
            f"{RG[m]['n_checked']} & {RG[m]['n_low_correlation']} & {RG[m]['n_peak_at_limit']} & "
            f"{f2(RG[m]['median_ncc'])} & {RG[m]['n_reliable']} & {f2(RG[m]['median_um'], 1)} & "
            f"{f2(RG[m]['p90_um'], 1)} \\\\" for m in order]
    p, pw = RG["_pooled"], RG["_pooled_wide"]
    nlow = sum(RG[m]["n_low_correlation"] for m in order)
    nlim = sum(RG[m]["n_peak_at_limit"] for m in order)
    txt = (r"""\noindent\textbf{Check points.} Registration error was measured at independent check
points: up to 60 unknown-grain spots per mount located more than 300\,$\mu$m from both
manual control grains. At each, the gradient-magnitude (grain-outline) image of a 300\,$\mu$m
window of the warped BSE image was matched to the optical mosaic by normalized
cross-correlation (NCC) over shifts of up to $\pm$60\,$\mu$m; the shift at the correlation peak
is the local misregistration. Raw intensities cannot be compared across the two modalities, so
outlines are used. A check point was discarded if its peak correlation was below 0.3 (no
reliable outline match) or if the peak lay at the $\pm$60\,$\mu$m search limit. Of the """ +
           str(p["n_checked"]) + r""" check points, """ + str(nlow) + r""" were discarded for low
correlation and """ + str(nlim) + r""" for a peak at the search limit (\cref{tab:s-registration}).
Low correlations occur where the grains have little reflected-light contrast against the epoxy
or are densely packed, so that the optical outlines are weak (median peak NCC per mount in
\cref{tab:s-registration}). The """ + str(p["n"]) + r""" reliable check points have a median
misregistration of """ + f"{p['median_um']:.1f}" + r"""\,$\mu$m and a 90th percentile of """ +
           f"{p['p90_um']:.1f}" + r"""\,$\mu$m; """ + f"{p['pct_below_38um']:.1f}" +
           r"""\% are below 38\,$\mu$m, the radius of the central window in which the tool selects
the analyzed grain in a 210\,$\mu$m crop. To test whether the $\pm$60\,$\mu$m limit hid larger
errors, the search was repeated over $\pm$120\,$\mu$m: """ + (
        (r"""no check point had its peak beyond $\pm$60\,$\mu$m, and the reliable check points and their
statistics were unchanged.""") if (pw["n"] == p["n"] and abs(pw["median_um"] - p["median_um"]) < 0.05)
        else (str(pw["n"]) + r""" check points were then reliable, with a median of """ +
              f"{pw['median_um']:.1f}" + r"""\,$\mu$m, a 90th percentile of """ + f"{pw['p90_um']:.1f}" +
              r"""\,$\mu$m and """ + f"{pw['pct_below_38um']:.1f}" + r"""\% below 38\,$\mu$m.""")) + r"""

\begin{table}[tbp]
  \centering
  \caption{Registration error of the two-point BSE-to-mosaic alignment at independent
  check points. Grid: pixel size of the aligned image. Checked: check points evaluated.
  Low $r$ / At limit: discarded for a peak correlation below 0.3 / for a peak at the
  $\pm$60\,$\mu$m search limit. NCC: median peak correlation. Reliable: check points
  retained. Median and P90: misregistration ($\mu$m).}
  \label{tab:s-registration}
  \scriptsize
  \setlength{\tabcolsep}{3pt}
  \begin{tabular}{llrrrrrrrr}
    \toprule
    Mount & Reg. & Grid ($\mu$m/px) & Checked & Low $r$ & At limit & NCC & Reliable & Median & P90 \\
    \midrule
""" + "\n".join(rows) + r"""
    \midrule
    All & & & """ + str(p["n_checked"]) + f" & {nlow} & {nlim} & & {p['n']} & {p['median_um']:.1f} & {p['p90_um']:.1f}" + r""" \\
    \bottomrule
  \end{tabular}
\end{table}
""")
    if SO is not None:
        so_rows = []
        for m in sorted(SO, key=lambda m: (REGIONS.index(SO[m]["region"]), m)):
            v = SO[m]
            ci = v["offset_ci95_um"]
            so_rows.append(
                f"{tex_esc(short(m))} & {REG_ABBR[v['region']]} & {v['n']} & {v['coverage']:.2f} & "
                f"{v['null_best_on_grain_max']:.2f} & {v['on_grain_unshifted']:.2f} & "
                f"$({v['offset_um'][0]:+.0f}, {v['offset_um'][1]:+.0f})$ & "
                f"{ci[0][0]:+.0f}..{ci[0][1]:+.0f}, {ci[1][0]:+.0f}..{ci[1][1]:+.0f} & "
                f"{v['on_grain_at_offset']:.2f} & {'yes' if v['tool_offset_applied'] else 'no'} & "
                f"{v['corrected_on_grain']:.2f} \\\\")
        app = [m for m in SO if SO[m]["tool_offset_applied"]]
        txt += (r"""
\noindent\textbf{Spot offset.} The check points test the registration of the BSE image to the
optical mosaic, not the position of the spots on these images. Analysts place spots on grains,
so with a correct mapping almost every spot on an unknown grain should fall on a grain (of any
mineral) and not on epoxy, which is black in the BSE images (gray level $\le$24 of 255). For
every mount, a 300\,$\mu$m BSE window was cut around each unknown-grain spot (2.5\,$\mu$m per
pixel) and the fraction of spots on a grain was measured at the recorded spot positions and
after every whole-mount shift of up to $\pm$90\,$\mu$m (\cref{tab:s-spotoffset}). In """ +
                str(len(app)) + r""" mounts only """ + _rng([SO[m]["on_grain_unshifted"] * 100 for m in app], 0) +
                r"""\% of the recorded positions fell on a grain, in several of them hardly more than for
random positions (grain coverage of the windows; null: best shift for spots placed at random,
20 draws), whereas one whole-mount shift of """ + _rng([SO[m]["offset_len_um"] for m in app], 0) +
                r"""\,$\mu$m placed """ + _rng([SO[m]["on_grain_at_offset"] * 100 for m in app], 0) +
                r"""\% of the spots on grains, with tight bootstrap intervals; in the other mounts the
recorded positions were already on grains and the best shift was at most """ +
                f"{max(SO[m]['offset_len_um'] for m in SO if m not in app):.0f}" + r"""\,$\mu$m. The BSE
images are registered to the optical mosaics with a median error of about 15\,$\mu$m (above), so
offsets of this size lie between the recorded spot coordinates and the images, not in the
BSE-to-mosaic registration; at the corrected positions the spots also fall on grains in the
optical mosaics (visual inspection below). In mounts \#3 Z0701 and \#4 Z0814, whose mosaics
were imaged after ablation, the ablation pits lie at the spot positions. Such offsets arise
because the offset between the laser camera and the mount is not fixed: before each run the
spot list, with the positions targeted earlier on the pre-made mosaic, is re-aligned by hand to
the live view of the mount, and the mosaics themselves can be slightly offset, so the offset can
differ between mounts, even within one tray. The tool now estimates this offset for every
mount when it registers the images (the shift that places the spots deepest inside grains) and
applies it when it raises the fraction of spots on a grain by at least three percentage points;
all results of the paper use the corrected positions. After correction, the spots of every mount
fall on grains (last column).

\begin{table}[tbp]
  \centering
  \caption{Offset between the recorded spot positions and the images. $n$: unknown-grain
  spots evaluated. Cover: fraction of the windows covered by grains (chance level). Null: best
  on-grain fraction over all shifts for spots placed at random. On grain: fraction of spots on
  a grain at the recorded positions. Offset: whole-mount shift (stage $x$, $y$; $\mu$m) and its
  95\% bootstrap interval. At offset: fraction on a grain after the shift. Applied: offset
  applied by the tool. Corrected: fraction on a grain at the positions the tool uses.}
  \label{tab:s-spotoffset}
  \scriptsize
  \setlength{\tabcolsep}{2.2pt}
  \resizebox{\textwidth}{!}{%
  \begin{tabular}{llrrrrrlrlr}
    \toprule
    Mount & Reg. & $n$ & Cover & Null & On grain & Offset & 95\% interval & At offset & Applied & Corrected \\
    \midrule
""" + "\n".join(so_rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")
    if RI is not None:
        t = RI["_total"]["kept"]
        tr = RI["_total"].get("removed", {})
        txt += (r"""
\noindent\textbf{Visual inspection.} For every mount, """ + str(RI["_n_per_mount"]) + r""" analyzed
spots were drawn at random (all of them where fewer remained), and the BSE crop that the tool
analyzes was compared with the optical-mosaic crop of the same 210\,$\mu$m window, which is cut at
the spot's stage position and does not depend on the registration; the outline of the grain isolated
in the BSE crop was drawn on both (Fig.~\ref{fig:s-regcheck}). Of the """ + str(t["n"]) + r""" inspected
spots, the BSE grain coincided with the grain under the spot in the optical mosaic in """ +
                str(t["same"] + t.get("merged", 0)) + r""" (in """ + str(t.get("merged", 0)) + r""" of them the
isolated outline also took in a touching neighbor, a segmentation and not a registration error), was displaced by a fraction of its size in """ + str(t["offset"]) +
                r""", lay on another grain in """ + str(t["different"]) + r""" and could not be judged in """ +
                str(t["unclear"]) + r""" (per mount in \cref{tab:s-regvisual}).""" +
                ("" if not tr else (r""" Of """ + str(tr["n"]) + r""" crops removed by the 2\% frame-fraction filter,
inspected in the same way, """ + str(tr["same"] + tr.get("merged", 0)) + r""" showed the same grain in both images and """ +
                str(tr["offset"]) + r""" a slightly displaced one.""")) + "\n")
        rows = []
        for m in sorted([k for k in RI if not k.startswith("_")],
                        key=lambda m: (REGIONS.index(RI[m]["region"]), m)):
            k = RI[m]["kept"]
            rows.append(f"{tex_esc(short(m))} & {REG_ABBR[RI[m]['region']]} & {k['n']} & {k['same']} & "
                        f"{k.get('merged', 0)} & {k['offset']} & {k['different']} & {k['unclear']} \\\\")
        txt += (r"""
\begin{table}[tbp]
  \centering
  \caption{Visual check of the analyzed grains: BSE grain outline compared with the
  optical-mosaic crop at the same spot. Same: outline on the grain under the spot. Merged:
  as Same, but the outline also takes in a touching neighbor. Offset: same grain, outline
  displaced by less than the grain size. Other: outline on another grain or on epoxy
  (all in \#7 Z1401, where the tool isolated a larger neighbor of the small grain under the
  spot).}
  \label{tab:s-regvisual}
  \scriptsize
  \begin{tabular}{llrrrrrr}
    \toprule
    Mount & Reg. & Inspected & Same & Merged & Offset & Other & Unclear \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
\end{table}
""")
    return txt


SF_MODELS = [("dinov3", "DINOv3 ViT-S/16", "self-sup."),
             ("dinov2_s", "DINOv2 ViT-S/14", "self-sup."),
             ("deit_s", "DeiT-S/16", "supervised"),
             ("clip_b16", "CLIP ViT-B/16", "image--text"),
             ("resnet50", "ResNet-50", "supervised"),
             ("desc", "Descriptors (7)", "hand-crafted")]


def _ci(c):
    if c is None:
        return ""
    s = lambda x: f"$-${abs(x):.2f}" if round(x, 2) < 0 else f"+{abs(round(x, 2)):.2f}"
    return f" ({s(c[0])}, {s(c[1])})"


def _sf_cells(SF, key, mode, tw_ci):
    """Texture, shape, shape-twin cells (value and DINOv3-lead interval) of one row."""
    k = f"{key}|{mode}"
    cells = []
    for t in ("texture", "shape"):
        v = SF[t].get(k if key != "desc" else "desc|orig")
        if v is None:
            cells.append("---"); continue
        c = v.get("ci_dinov3_minus_this")
        if isinstance(c, dict):
            c = c.get(mode)
        cells.append(f"{v['mean_rho']:.2f}{_ci(c)}")
    tw = SF["shape_twins_within_mount"]
    if key == "desc" or k not in tw:
        cells.append("---")
    else:
        v = tw[k]
        rho, c = (v["rho"], v.get("ci_dinov3_minus_this")) if isinstance(v, dict) else (v, tw_ci.get(k))
        cells.append(f"{rho:.2f}{_ci(c)}")
    return cells


def _ref_cell(D, key, mode):
    b = D["reference_type"]["balanced_accuracy"].get(f"{key}|{mode}")
    if b is None:
        return "---"
    bc = b.get("ci_dinov3_minus_this")
    if isinstance(bc, dict):
        bc = bc.get(mode)
    return f"{b['bacc']:.2f}{_ci(bc)}"


def tab_sizefree(SF):
    """Main-text table: size-free comparison on the tool's 2.5 um/px crops."""
    tw_ci = SF.get("shape_twins_ci_dinov3_minus_this", {})
    rows = [f"{name} & {kind} & " + " & ".join(_sf_cells(SF, key, "orig", tw_ci))
            + f" & {_ref_cell(SF, key, 'orig')}" + r" \\"
            for key, name, kind in SF_MODELS]
    return (r"""\begin{table}[tbp]
  \centering
  \caption{Size-free comparison of image representations (""" + f"{SF['n']} unknown grains, {SF['n_mounts']}" + r"""
  mounts; the tool's 2.5\,$\mu$m-per-pixel isolated grains). Texture and shape: mean
  Spearman $\rho$ between the six interior-texture features, or the five outline-shape
  descriptors, and their out-of-fold ridge predictions, with log size (and its square) and
  mount regressed out of the representation and the target and whole mounts held out.
  Shape twins: within-mount Spearman $\rho$ between embedding distance and texture difference
  for each grain and its nearest neighbor in descriptor space. In parentheses: 95\% interval
  of DINOv3's lead over that representation (mount-cluster bootstrap, 1000 resamples).
  Ref.\ type: balanced accuracy of FC-1 vs.\ Sri Lanka vs.\ R33 reference zircons, with
  each mount's mean and log size removed (leave-one-mount-out on the """ + str(len(SF["reference_type"]["mounts"])) + r""" mounts that carry
  all three; """ + str(SF["reference_type"]["n"]) + r""" grains; chance 0.33).
  Descriptors (7): the classical descriptors without the two size measures. Full results in
  Supplementary Table~S6.}
  \label{tab:sizefree}
  \scriptsize
  \setlength{\tabcolsep}{2pt}
  \resizebox{\textwidth}{!}{%
  \begin{tabular}{llcccc}
    \toprule
    Representation & Training & Texture & Shape & Shape twins & Ref.\ type \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")


def supp_sizefree(SF, FU=None):
    """Supplementary table: both planned input modes, plus the post-hoc native crops."""
    tw_ci = SF.get("shape_twins_ci_dinov3_minus_this", {})
    blocks = [("orig", "Tool's 2.5\\,$\\mu$m-per-pixel crops (planned)", SF),
              ("norm", "Rescaled to fill the frame (planned)", SF)]
    if FU is not None:
        blocks.append(("nat", "Cut at each mount's native pixel size, rescaled (post hoc)", FU))
    rows = []
    for mode, title, D in blocks:
        rows.append(r"\multicolumn{6}{l}{\textit{" + title + r"}} \\")
        ba = D["reference_type"]["balanced_accuracy"]
        for key, name, kind in SF_MODELS:
            if key == "desc" and mode != "orig":
                continue
            k = f"{key}|{mode}"
            leak = D["size_leakage_rho"].get(k)
            b = ba.get(k)
            bc = None if b is None else b.get("ci_dinov3_minus_this")
            if isinstance(bc, dict):
                bc = bc.get(mode)
            cells = _sf_cells(D, key, mode, tw_ci)
            rows.append(f"\\quad {name} & {f2(leak)} & " + " & ".join(cells)
                        + f" & {'---' if b is None else format(b['bacc'], '.2f')}{_ci(bc)} \\\\")
    return (r"""\begin{table}[p]
  \centering
  \caption{Size-free comparison of image representations, all tests (""" + f"{SF['n']} unknown grains, {SF['n_mounts']}" + r"""
  mounts). Size: Spearman $\rho$ between log equivalent diameter and its out-of-fold
  prediction from the representation (mount removed); high values mean that size remains
  readable. Texture, shape and shape twins as in Table~6 of the main text.
  Ref.\ type: balanced accuracy of FC-1 vs.\ Sri Lanka vs.\ R33 reference zircons
  (leave-one-mount-out on the """ + str(len(SF["reference_type"]["mounts"])) + r""" mounts that carry all three;
  """ + str(SF["reference_type"]["n"]) + r""" grains; chance 0.33). In parentheses: 95\% interval of DINOv3's lead,
  in the same input mode (mount-cluster bootstrap). The last block was computed after
  the planned results had been seen (Section~\ref{sec:s-sizefree}).}
  \label{tab:s-sizefree}
  \scriptsize
  \setlength{\tabcolsep}{2.5pt}
  \resizebox{\textwidth}{!}{%
  \begin{tabular}{lccccc}
    \toprule
    Representation & Size & Texture & Shape & Shape twins & Ref.\ type \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}}
\end{table}
""")


def main():
    OUT.mkdir(exist_ok=True)
    r = build_grain_table()
    mi = json.loads((CACHE / "mount_info.json").read_text())
    CNT.update(all=int(len(r["mount"])), mounts=len(mi),
               as_mounts=sum(1 for m, v in mi.items() if v["spot_um"] == [15.0]),
               fine=sum(1 for v in mi.values() if v["aligned_um_per_px"] <= 1.52),
               fine_max=max(v["aligned_um_per_px"] for v in mi.values() if v["aligned_um_per_px"] <= 1.52))
    (OUT / "tab_mounts.tex").write_text(mount_table(r, mi))
    P = json.loads((CACHE / "primary_results.json").read_text())
    S = json.loads((CACHE / "stats_results.json").read_text())
    VR = json.loads((CACHE / "variants_results.json").read_text())
    TC = json.loads((CACHE / "texture_controls.json").read_text())
    PT = json.loads((CACHE / "primary_texture.json").read_text())
    RG = json.loads((CACHE / "registration_results.json").read_text())
    V = VR["dinov3|unknowns_no_Z1401"]
    (OUT / "tab_clusters.tex").write_text(tab_clusters(P, r))
    (OUT / "tab_validation.tex").write_text(tab_validation(V))
    (OUT / "tab_sensitivity.tex").write_text(tab_sensitivity(VR, True))
    (OUT / "tab_backbones.tex").write_text(tab_backbones(VR, True))
    (OUT / "supp_mount_details.tex").write_text(supp_mount_details(r, mi, P, S))
    (OUT / "supp_stats.tex").write_text(supp_stats(P, S))
    (OUT / "supp_sensitivity.tex").write_text(tab_sensitivity(VR, False))
    (OUT / "supp_backbones.tex").write_text(tab_backbones(VR, False))
    (OUT / "supp_texture_controls.tex").write_text(supp_texture_controls(TC, PT))
    SO = json.loads((CACHE / "spot_offset.json").read_text()) if (CACHE / "spot_offset.json").exists() else None
    RI = (json.loads((CACHE / "registration_inspection.json").read_text())
          if (CACHE / "registration_inspection.json").exists() else None)
    (OUT / "supp_registration.tex").write_text(supp_registration(RG, SO, RI))
    if (CACHE / "size_free.json").exists():                 # size_free_comparison.py
        SF = json.loads((CACHE / "size_free.json").read_text())
        fu = CACHE / "size_free_followup.json"                # size_free_followup.py (post hoc)
        FU = json.loads(fu.read_text()) if fu.exists() else None
        (OUT / "tab_sizefree.tex").write_text(tab_sizefree(SF))
        (OUT / "supp_sizefree.tex").write_text(supp_sizefree(SF, FU))
    print(f"wrote {len(list(OUT.glob('*.tex')))} tables to {OUT}")


if __name__ == "__main__":
    main()
