#!/usr/bin/env python
"""Build a PDF report of the per-region zircon morphology clusters.

Reads image_clusters_per_region/ (montages + per_region_index.json) and writes
cluster_report.pdf: a title page followed by one page per cluster montage,
grouped by region.

Run with the computervision env (needs matplotlib):
  python make_report.py                     # env from paths.PYTHON_ENV
"""
import json
import textwrap
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

from paths import CLUSTERS_REGION_DIR as PS, REPORT_PDF as OUT
TITLE = ("A Tool to Discover Morphological Patterns in Detrital Zircons "
         "Using Self-Supervised Computer Vision")

A4 = (8.27, 11.69)          # portrait inches


def main():
    idx_path = PS / "per_region_index.json"
    idx = json.load(open(idx_path)) if idx_path.exists() else {}
    meta = idx.get("regions", {})
    backbone = idx.get("backbone", "DINOv3 ViT-S/16 (self-supervised)")
    regions = sorted(d.name for d in PS.iterdir() if d.is_dir())
    total = sum(m.get("n_crops", 0) for m in meta.values())

    with PdfPages(OUT) as pdf:
        # ---- title page ----
        fig = plt.figure(figsize=A4)
        fig.text(0.5, 0.78, textwrap.fill(TITLE, 34), ha="center", va="center",
                 fontsize=22, weight="bold")
        sub = (
            "Per-region morphological clustering of detrital-zircon "
            "SEM (BSE) images\n\n"
            f"Backbone:  {backbone}\n"
            "Embeddings clustered with KMeans on L2-normalised features;\n"
            "number of clusters k chosen automatically by silhouette score\n"
            "(k = 1 cannot be returned; each region's silhouette is compared with\n"
            "that of structureless Gaussian data with the same covariance).\n"
            "Reference zircons (FC-1, Sri Lanka, R33) are excluded by spot label.\n"
            "Each grain is isolated (background masked) before embedding; the red\n"
            "marker shows the analysed zircon.\n\n"
            f"Regions: {len(regions)}      Grains clustered: {total}\n\n"
            f"{date.today().isoformat()}"
        )
        fig.text(0.5, 0.42, sub, ha="center", va="center", fontsize=11.5)
        pdf.savefig(fig); plt.close(fig)

        # ---- one page per cluster montage, grouped by region ----
        for r in regions:
            m = meta.get(r, {})
            k = m.get("k"); sil = m.get("silhouette_cosine")
            hdr = r
            extra = []
            if m.get("n_samples") is not None:
                extra.append(f"{m['n_samples']} samples")
            if k is not None:
                extra.append(f"k={k}")
            if isinstance(sil, (int, float)):
                extra.append(f"silhouette={sil:.3f}")
            gmax = m.get("silhouette_gaussian_null_max")
            if isinstance(gmax, (int, float)):
                extra.append(f"Gaussian null max={gmax:.3f}"
                             + ("" if m.get("silhouette_above_gaussian_null")
                                else " — not above null: continuous variation"))
            if extra:
                hdr += "   (" + ", ".join(extra) + ")"
            # First page of the region's section: the 2-D cluster map, then the
            # per-cluster montages.
            pages = []
            cmap = PS / r / "map_by_cluster.png"
            if cmap.exists():
                pages.append((cmap, "cluster map (3-D embedding)"))
            pages += [(mp, None) for mp in sorted((PS / r).glob("cluster_*.png"))]
            for mp, note in pages:
                img = Image.open(mp)
                fig = plt.figure(figsize=A4)
                ax = fig.add_axes([0.03, 0.02, 0.94, 0.92])
                ax.imshow(img); ax.axis("off")
                fig.suptitle(hdr + (f"   —  {note}" if note else ""),
                             fontsize=11, y=0.985)
                pdf.savefig(fig, dpi=150); plt.close(fig)

        d = pdf.infodict()
        d["Title"] = TITLE
        d["Subject"] = "Detrital-zircon morphology clusters (per region)"

    npages = 1 + sum(len(list((PS / r).glob("cluster_*.png")))
                     + (1 if (PS / r / "map_by_cluster.png").exists() else 0)
                     for r in regions)
    print(f"wrote {OUT}  ({npages} pages, {len(regions)} regions)")


if __name__ == "__main__":
    main()
