#!/usr/bin/env python
"""Analyses that re-embed grains (GPU).  Read-only with respect to the tool.

Variants (each saved to output/cache/emb_<name>.npz with the grain keys used):
  orig        the tool's crops as used in the paper: resampled from the raw SEM
              image at a common 2.5 um/px (check: must match the tool's cache)
  grid606     every isolated grain downsampled further to 6.06 um/px, the coarsest
              optical-mosaic grid
  mosaicgrid  the tool's quick-look crops (extract_zircon_images.py --sem-grid
              mosaic): cut from the SEM warped into each mount's optical-mosaic
              grid, 0.50-6.06 um/px, then isolated and embedded as in the pipeline
Comparison of representations on the 'orig' images (Table 5):
  dinov2_s    DINOv2 ViT-S/14 (self-supervised)          facebook/dinov2-small
  clip_b16    CLIP ViT-B/16 (language-supervised)        openai/clip-vit-base-patch16
  resnet50    ResNet-50, ImageNet-supervised             torchvision IMAGENET1K_V2

    python embed_variants.py [variant ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from common import CACHE, CROPS, HERE, build_grain_table

Image.MAX_IMAGE_PIXELS = None
import cluster_zircons as cz  # noqa: E402  (application module, imported only)

GRID_COARSEST = 6.063  # um/px, the coarsest optical-mosaic grid


def isolated_orig(r):
    imgs = []
    for i, p in enumerate(r["paths"]):
        iso, _ = cz.isolate_pointed_grain(CROPS / p, dark=False)
        imgs.append(iso)
    return imgs


def downsample(imgs, upp, target):
    out = []
    for im, u in zip(imgs, upp):
        if u >= target - 1e-6:
            out.append(im); continue
        f = u / target
        w, h = max(1, round(im.width * f)), max(1, round(im.height * f))
        out.append(im.resize((w, h), Image.BOX))
    return out


def mosaicgrid_crops(out_dir):
    """Cut the tool's quick-look crops (SEM on the optical-mosaic grid) into out_dir."""
    import subprocess
    subprocess.run([sys.executable, str(HERE.parent / "extract_zircon_images.py"),
                    "--sem-grid", "mosaic", "--sem-only", "--sem-out", str(out_dir)],
                   cwd=HERE.parent, check=True, stdout=subprocess.DEVNULL)


def isolate_dir(r, root):
    keep, imgs = [], []
    for i, p in enumerate(r["paths"]):
        f = root / p
        if cz.crop_is_empty(f):
            continue
        iso, frac = cz.isolate_pointed_grain(f, dark=False)
        if frac < cz.MIN_GRAIN_FRAC:
            continue
        keep.append(i); imgs.append(iso)
    return np.array(keep), imgs


def embed_hf(imgs, name):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "dinov2_s":
        from transformers import AutoModel
        model = AutoModel.from_pretrained("facebook/dinov2-small").eval().to(dev)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        f = lambda x: model(pixel_values=x).pooler_output
    elif name == "clip_b16":
        from transformers import CLIPModel
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").eval().to(dev)
        mean, std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
        f = lambda x: model.vision_model(pixel_values=x).pooler_output
    elif name == "resnet50":
        import torchvision
        m = torchvision.models.resnet50(weights="IMAGENET1K_V2")
        m.fc = torch.nn.Identity()
        model = m.eval().to(dev)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        f = lambda x: model(x)
    tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224),
                             transforms.ToTensor(), transforms.Normalize(mean, std)])

    class DS(Dataset):
        def __len__(self): return len(imgs)
        def __getitem__(self, i): return tf(imgs[i].convert("RGB"))
    feats = []
    with torch.inference_mode():
        for x in DataLoader(DS(), batch_size=128, num_workers=8):
            feats.append(f(x.to(dev)).float().cpu().numpy())
    return np.concatenate(feats)


def main(variants):
    r = build_grain_table()
    orig = None
    for v in variants:
        out = CACHE / f"emb_{v}.npz"
        if out.exists():
            print(f"[skip] {out.name} exists"); continue
        keep = np.arange(len(r["paths"]))
        if v in ("orig", "grid606", "dinov2_s", "clip_b16", "resnet50"):
            orig = orig or isolated_orig(r)
        if v == "orig":
            emb, _ = cz.embed_images(orig)
            c = np.corrcoef(emb.ravel(), r["emb"].ravel())[0, 1]
            cos = np.sum(emb / np.linalg.norm(emb, axis=1, keepdims=True)
                         * r["Xn"], axis=1)
            print(f"[orig] corr with cached embeddings = {c:.5f}; min cosine = {cos.min():.4f}")
        elif v == "grid606":
            emb, _ = cz.embed_images(downsample(orig, r["upp"], GRID_COARSEST))
        elif v == "mosaicgrid":
            root = CACHE / "mosaicgrid_crops"
            if not root.exists():
                mosaicgrid_crops(root)
            keep, imgs = isolate_dir(r, root)
            print(f"[mosaicgrid] {len(keep)} of {len(r['paths'])} grains pass the filters")
            emb, _ = cz.embed_images(imgs)
        else:
            emb = embed_hf(orig, v)
        np.savez(out, emb=emb, keep=keep)
        print(f"[saved] {out.name} {emb.shape}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["orig", "grid606", "mosaicgrid", "dinov2_s", "clip_b16", "resnet50"])
