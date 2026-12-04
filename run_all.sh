#!/usr/bin/env bash
# Zircon SEM morphology pipeline.
#   1. align_by_points.py         SEM -> mosaic pixel grid   (reads alignment.csv)
#   2. extract_zircon_images.py   crop every marked zircon (SEM resampled from the raw
#                                 SEM at a common 2.5 um/px; optical from the mosaic)
#   3. cluster_zircons.py         DINOv3 + KMeans, global clusters
#   4. cluster_zircons.py --per-sample / --per-region   clusters per sample and per region
#   5. make_report.py             PDF report of the per-region clusters
#
# Usage:
#   bash run_all.sh        # shows a menu to pick where to start
#   bash run_all.sh 5      # non-interactive: start from step 5 (report only)
# Running "from step X" runs steps X..5.  Edit alignment.csv before step 1 if
# any SEM/mosaic point pairs changed.
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"                       # project root = this script's dir
CV="$(python3 -c 'import paths; print(paths.PYTHON_ENV)')"  # torch/scipy/skimage/matplotlib env (from paths.py)

step1() {
    echo "########## 1/5  align SEM to mosaics ##########"
    "$CV" align_by_points.py
}

step2() {
    echo "########## 2/5  extract crops ##########"
    rm -rf image_per_marked_zircon image_per_marked_zircon_mosaic  # also drops stale embed cache
    "$CV" extract_zircon_images.py                                 # native SEM crops, 2.5 um/px
}

step3() {
    echo "########## 3/5  cluster SEM (global) ##########"
    rm -rf image_clusters                                          # clear stale montages/subdirs
    "$CV" cluster_zircons.py --modality sem
}

step4() {
    echo "########## 4/5  cluster SEM (per sample + per region) ##########"
    rm -rf image_clusters/per_sample                               # clear stale per-sample montages
    "$CV" cluster_zircons.py --modality sem --per-sample --output image_clusters/per_sample
    rm -rf image_clusters_per_region                              # clear stale per-region montages
    "$CV" cluster_zircons.py --modality sem --per-region --output image_clusters_per_region
}

step5() {
    echo "########## 5/5  build PDF report (per region) ##########"
    "$CV" make_report.py
}

# --- pick the starting step (CLI arg wins; otherwise show a menu) ---
start="${1:-}"
if [ -z "$start" ]; then
    echo "Zircon pipeline — choose where to start:"
    echo "  1) Full pipeline   (align -> extract -> cluster -> per-sample -> report)"
    echo "  2) From step 2     (extract crops onward)"
    echo "  3) From step 3     (cluster global onward)"
    echo "  4) From step 4     (cluster per-sample onward)"
    echo "  5) Step 5 only     (build PDF report)"
    read -rp "Enter 1-5 [1]: " start
    start="${start:-1}"
fi

case "$start" in
    1|2|3|4|5) ;;
    *) echo "Invalid choice: '$start' (expected 1-5)"; exit 1 ;;
esac

if [ "$start" -le 1 ]; then step1; fi
if [ "$start" -le 2 ]; then step2; fi
if [ "$start" -le 3 ]; then step3; fi
if [ "$start" -le 4 ]; then step4; fi
if [ "$start" -le 5 ]; then step5; fi

echo "########## done -> image_clusters/ (+ per_sample/), cluster_report.pdf ##########"
