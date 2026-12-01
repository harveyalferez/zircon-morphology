#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Installer for the zircon SEM morphology pipeline.
#
# Running this in a terminal will:
#   1. install Miniforge (conda + Python) if conda is not already present;
#   2. create the 'computervision' conda environment (Python 3.12);
#   3. install every library the pipeline needs (numpy, scipy, scikit-image,
#      scikit-learn, matplotlib, Pillow, PyTorch + torchvision);
#   4. clone the DINOv3 code repo next to the project.
#
# The DINOv3 *weights* are gated by Meta and cannot be downloaded automatically;
# the script prints where to place them at the end.
#
# Usage:
#   bash install.sh
# ---------------------------------------------------------------------------
set -euo pipefail

ENV_NAME=computervision
PY_VER=3.12
PROJECT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

log() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }

# --------------------------------------------------------------------------
# 1. conda (bundles Python)
# --------------------------------------------------------------------------
find_conda() {
    if command -v conda >/dev/null 2>&1; then command -v conda; return; fi
    for d in "$HOME/miniforge3" "$HOME/miniconda3" "$HOME/anaconda3" /opt/conda; do
        [ -x "$d/bin/conda" ] && { echo "$d/bin/conda"; return; }
    done
}

CONDA="$(find_conda || true)"
if [ -z "${CONDA:-}" ]; then
    log "conda not found — installing Miniforge (conda + Python)"
    os="$(uname -s)"; arch="$(uname -m)"
    case "$os-$arch" in
        Linux-x86_64)   file=Miniforge3-Linux-x86_64.sh ;;
        Linux-aarch64)  file=Miniforge3-Linux-aarch64.sh ;;
        Darwin-x86_64)  file=Miniforge3-MacOSX-x86_64.sh ;;
        Darwin-arm64)   file=Miniforge3-MacOSX-arm64.sh ;;
        *) echo "Unsupported platform: $os-$arch — install Miniforge manually:"
           echo "  https://conda-forge.org/download/"; exit 1 ;;
    esac
    url="https://github.com/conda-forge/miniforge/releases/latest/download/$file"
    tmp="$(mktemp -d)"
    echo "downloading $url"
    if command -v curl >/dev/null 2>&1; then curl -fsSL "$url" -o "$tmp/miniforge.sh"
    elif command -v wget >/dev/null 2>&1; then wget -qO "$tmp/miniforge.sh" "$url"
    else echo "need 'curl' or 'wget' to download Miniforge"; exit 1; fi
    bash "$tmp/miniforge.sh" -b -p "$HOME/miniforge3"
    rm -rf "$tmp"
    CONDA="$HOME/miniforge3/bin/conda"
    "$CONDA" init bash >/dev/null 2>&1 || true
fi
log "using conda: $CONDA"

# make 'conda activate' usable inside this non-interactive script
CONDA_BASE="$("$CONDA" info --base)"
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"

# --------------------------------------------------------------------------
# 2. the 'computervision' environment
# --------------------------------------------------------------------------
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    log "conda env '$ENV_NAME' already exists — reusing it"
else
    log "creating conda env '$ENV_NAME' (Python $PY_VER)"
    conda create -y -n "$ENV_NAME" "python=$PY_VER"
fi
conda activate "$ENV_NAME"
log "env Python: $(python -c 'import sys; print(sys.executable)')"

# ensure git is available (needed to clone DINOv3)
command -v git >/dev/null 2>&1 || conda install -y git

# --------------------------------------------------------------------------
# 3. libraries
# --------------------------------------------------------------------------
log "installing scientific stack (versions match the tested environment)"
python -m pip install --upgrade pip
python -m pip install \
    "numpy==2.4.*" "pillow==12.2.*" "scipy==1.17.*" \
    "scikit-image==0.26.*" "scikit-learn==1.8.*" "matplotlib==3.10.*"

log "installing PyTorch + torchvision (tested with torch 2.12)"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "NVIDIA GPU detected — installing the default (CUDA) build."
    echo "  For a specific CUDA version use the selector at https://pytorch.org/get-started/locally/"
    python -m pip install torch torchvision
else
    echo "no NVIDIA GPU detected — installing the CPU build."
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

# --------------------------------------------------------------------------
# 4. DINOv3 code repo (locations come from paths.py — single source of truth)
# --------------------------------------------------------------------------
DINOV3_REPO="$(cd "$PROJECT_DIR" && python -c 'import paths; print(paths.DINOV3_REPO)')"
DINOV3_WEIGHTS="$(cd "$PROJECT_DIR" && python -c 'import paths; print(paths.DINOV3_WEIGHTS)')"
if [ -d "$DINOV3_REPO" ]; then
    log "DINOv3 repo already present: $DINOV3_REPO"
else
    log "cloning DINOv3 repo -> $DINOV3_REPO"
    git clone --depth 1 https://github.com/facebookresearch/dinov3 "$DINOV3_REPO" \
        || echo "WARN: clone failed — clone facebookresearch/dinov3 to $DINOV3_REPO manually"
fi
mkdir -p "$(dirname "$DINOV3_WEIGHTS")"

# --------------------------------------------------------------------------
log "installation complete"
cat <<EOF

Environment '$ENV_NAME' is ready.

  Activate it:   conda activate $ENV_NAME
  Run pipeline:  bash run_all.sh

IMPORTANT — the DINOv3 ViT-S/16 weights are gated by Meta and cannot be
downloaded automatically:
  1. Accept the license / request access:
       https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m
  2. Download the checkpoint and place it exactly here (paths.py -> DINOV3_WEIGHTS):
       $DINOV3_WEIGHTS
EOF
