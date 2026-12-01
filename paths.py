"""Single source of truth for every filesystem path used across the pipeline.

Import this module instead of hard-coding paths, e.g.:

    from paths import BASE, SEM_DIR, ALIGNED_SEM_DIR

Project paths are all RELATIVE to this file's own location (`BASE`), so the
project folder can be moved or cloned anywhere and everything still resolves.

A few paths point at things OUTSIDE the project — the Python environment that
has torch/scikit-image/matplotlib, and the DINOv3 code + pretrained weights.
Those cannot be made relative to the project; they are centralised here (resolved
under the user's home where possible) so there is still just one place to edit.
"""
from pathlib import Path

# Project root = the directory this file lives in.
BASE = Path(__file__).resolve().parent

# --- inputs ---------------------------------------------------------------
SEM_DIR       = BASE / "SEM_images"
MOSAIC_DIR    = BASE / "scans_and_mosaics" / "mosaics"
DATA_DIR      = BASE / "scans_and_mosaics" / "scancsv"
ALIGNMENT_CSV = BASE / "alignment.csv"
REGIONS_CSV   = BASE / "regions.csv"

# --- pipeline outputs -----------------------------------------------------
ALIGNED_SEM_DIR     = BASE / "aligned_sem_points"           # align_by_points.py
CROPS_SEM_DIR       = BASE / "image_per_marked_zircon"          # extract (SEM)
CROPS_OPTICAL_DIR   = BASE / "image_per_marked_zircon_mosaic"   # extract (optical)
CLUSTERS_DIR        = BASE / "image_clusters"                   # global clusters
CLUSTERS_REGION_DIR = BASE / "image_clusters_per_region"        # per-region clusters
REPORT_PDF          = BASE / "cluster_report.pdf"

# --- external dependencies (outside the project; edit here if they move) --
# Python interpreter of the env with torch / scikit-image / matplotlib.
PYTHON_ENV     = Path.home() / "miniforge3" / "envs" / "computervision" / "bin" / "python"
# DINOv3 source repo (a sibling of this project) and its cached weights.
DINOV3_REPO    = BASE.parent / "dinov3"
DINOV3_WEIGHTS = (Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
                  / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
