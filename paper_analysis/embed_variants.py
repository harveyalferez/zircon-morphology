#!/usr/bin/env python
"""Analyses that re-embed grains (GPU).  Read-only with respect to the tool.

Variants (each saved to output/cache/emb_<name>.npz with the grain keys used):
  orig        pipeline crops as used in the paper (check: must match the cache)
  grid606     every isolated grain downsampled to the coarsest grid, 6.06 um/px
  native250   every grain re-cropped from the RAW SEM image (not the mosaic-grid
              warp), with the SAME 210 um window for all 18 mounts (incl. the
              40 um-spot mount) and a common 2.5 um/px (>= every native SEM pixel
              size), then isolated and embedded exactly as in the pipeline.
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

from common import (ALIGNED, CACHE, CROPS, MOSAIC, SEM, build_grain_table,
                             glob_escape, parse_align)

Image.MAX_IMAGE_PIXELS = None
import cluster_zircons as cz  # noqa: E402  (application module, imported only)

COMMON_UPP = 2.5      # um/px, coarser than every native SEM pixel (max 2.50)
WINDOW_UM = 210.0     # 14 x 15 um spot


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


def native_crops(r, out_dir):
    """Re-crop every retained grain's spot from the raw SEM image at COMMON_UPP."""
    from scipy import ndimage
    tf = json.loads((ALIGNED / "transforms.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    N = int(round(WINDOW_UM / COMMON_UPP))            # 84 px
    OS = 4                                            # oversample, then box-reduce
    n = N * OS
    off = (np.arange(n) - (n - 1) / 2) * (COMMON_UPP / OS)   # um offsets
    for mount in sorted(set(r["mount"])):
        sel = np.where(r["mount"] == mount)[0]
        cx, cy, sw, sh = parse_align(MOSAIC / f"{mount}.Align")
        mw, mh = Image.open(MOSAIC / f"{mount}.bmp").size
        ux, uy = sw / mw, sh / mh
        T = np.array(tf[mount]["matrix"]); Ti = np.linalg.inv(T)
        sem = np.asarray(Image.open(next(SEM.glob(f"{glob_escape(mount)}.tif*"))).convert("L"),
                         float)
        for i in sel:
            px = (r["stage_x"][i] - (cx - sw / 2)) / ux
            py = (r["stage_y"][i] - (cy - sh / 2)) / uy
            gx, gy = np.meshgrid(px + off / ux, py + off / uy)
            P = np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
            S = Ti @ P
            v = ndimage.map_coordinates(sem, [S[1], S[0]], order=1, cval=0.0).reshape(n, n)
            im = Image.fromarray(np.clip(v, 0, 255).astype(np.uint8)).resize((N, N), Image.BOX)
            d = out_dir / mount
            d.mkdir(exist_ok=True)
            im.convert("RGB").save(d / f"{r['spot'][i]}.png")
        print(f"[native] {mount}: {len(sel)} crops")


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
            emb, _ = cz.embed_images(downsample(orig, r["upp"], 6.063))
        elif v == "native250":
            root = CACHE / "native250_crops"
            if not root.exists():
                native_crops(r, root)
            keep, imgs = isolate_dir(r, root)
            print(f"[native250] {len(keep)} of {len(r['paths'])} grains pass the filters")
            emb, _ = cz.embed_images(imgs)
        else:
            emb = embed_hf(orig, v)
        np.savez(out, emb=emb, keep=keep)
        print(f"[saved] {out.name} {emb.shape}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["orig", "grid606", "native250", "dinov2_s", "clip_b16", "resnet50"])
