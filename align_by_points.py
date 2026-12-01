#!/usr/bin/env python
"""Align each SEM image to its optical mosaic from two manual point correspondences.

Reads `alignment.csv` (two rows per sample: grain A then grain B), each row giving
the SAME grain's pixel coordinates in the SEM image and in the optical mosaic:

    Sample, GrainA(SEM)X, GrainA(SEM)Y, GrainA(Mosaic)X, GrainA(Mosaic)Y

The two point correspondences (SEM px -> mosaic px) define an exact similarity
transform (uniform scale + rotation + translation), so every zircon maps exactly.

Outputs (aligned_sem_points/):
  <base>.tiff            the SEM warped into the optical mosaic's pixel grid & size
  <base>__overlay.png    red=SEM / cyan=optical / white=aligned  (sanity check)
  transforms.json        the similarity transform per sample (SEM px -> mosaic px)

Run with the computervision env (needs scikit-image):
  python align_by_points.py                 # env from paths.PYTHON_ENV
  ... --max-dim 12288      # cap on the warped-SEM / overlay output size
"""
import argparse, csv, json, os
from collections import defaultdict
from pathlib import Path

import numpy as np
import warnings; warnings.filterwarnings("ignore")
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
from skimage.transform import estimate_transform, warp

from paths import (ALIGNMENT_CSV as CSV, SEM_DIR as SEMDIR,
                   MOSAIC_DIR as MOSDIR, ALIGNED_SEM_DIR as OUT)


def load_points():
    """base -> (src Nx2 SEM px, dst Nx2 mosaic px)."""
    src, dst = defaultdict(list), defaultdict(list)
    with open(CSV, newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or not row or not row[0].strip():
                continue
            base = row[0].strip()
            sx, sy, mx, my = (float(v) for v in row[1:5])
            src[base].append((sx, sy)); dst[base].append((mx, my))
    return {b: (np.array(src[b]), np.array(dst[b])) for b in src}


def find_file(dir_, base, exts):
    for f in sorted(os.listdir(dir_)):
        stem, ext = os.path.splitext(f)
        if ext.lower() in exts and stem == base:
            return dir_ / f
    return None


def stretch(a):
    p1, p2 = np.percentile(a, 2), np.percentile(a, 98)
    return np.clip((a - p1) / (p2 - p1 + 1e-9) * 255, 0, 255) if p2 > p1 else a * 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-dim", type=int, default=12288,
                    help="cap on the warped-SEM / overlay output size")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pts = load_points()
    transforms = {}
    for base in sorted(pts):
        src, dst = pts[base]
        if len(src) < 2:
            print(f"[skip] {base}: needs 2 point pairs, got {len(src)}"); continue
        sem_clean = find_file(SEMDIR, base, (".tiff", ".tif"))
        mos_clean = find_file(MOSDIR, base, (".bmp",))
        if sem_clean is None or mos_clean is None:
            print(f"[skip] {base}: missing SEM tiff or mosaic bmp"); continue

        T = estimate_transform("similarity", src, dst)          # SEM px -> mosaic px
        scale = float(np.sqrt(abs(np.linalg.det(T.params[:2, :2]))))
        rot = float(np.degrees(np.arctan2(T.params[1, 0], T.params[0, 0])))
        # residual: how well the 2 points map (px in mosaic space)
        resid = float(np.sqrt(((T(src) - dst) ** 2).sum(1)).mean())
        transforms[base] = {"matrix": T.params.tolist(), "scale": round(scale, 4),
                            "rotation_deg": round(rot, 3),
                            "residual_px": round(resid, 2),
                            "sem_points": src.tolist(), "mosaic_points": dst.tolist()}

        mos = Image.open(mos_clean).convert("L"); MW, MH = mos.size
        sem = Image.open(sem_clean).convert("L")
        print(f"{base}: scale={scale:.3f} rotation={rot:+.2f}° residual={resid:.1f}px "
              f"(SEM {sem.size} -> mosaic {mos.size})")

        d = min(1.0, args.max_dim / MW)
        Wt, Ht = int(MW * d), int(MH * d)
        Tds = estimate_transform("similarity", src, dst * d)    # SEM px -> mosaic_ds px
        warped = warp(np.asarray(sem, float), Tds.inverse,
                      output_shape=(Ht, Wt), order=1, preserve_range=True)
        Image.fromarray(warped.astype(np.uint8)).save(OUT / f"{base}.tiff")

        mos_ds = np.asarray(mos.resize((Wt, Ht)), float)
        comp = np.stack([stretch(warped), stretch(255 - mos_ds), stretch(255 - mos_ds)], -1)
        Image.fromarray(comp.astype(np.uint8)).save(OUT / f"{base}__overlay.png")

    with open(OUT / "transforms.json", "w") as fh:
        json.dump(transforms, fh, indent=2)
    print(f"\nAligned {len(transforms)} sample(s) → {OUT}/  "
          f"(warped .tiff, __overlay.png, transforms.json)")


if __name__ == "__main__":
    main()
