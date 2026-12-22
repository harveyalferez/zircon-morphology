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
                         and the sample's spot offset (see below)

Spot offset.  The laser-spot stage coordinates of the Chromium spot list are mapped
to the images through the mosaic's .Align metadata.  For some mounts these
coordinates are offset from the images by tens of µm (the same shift in the BSE
image and in the optical mosaic), so the spots fall on epoxy or on neighbouring
grains.  Analysts place spots on grains, so the offset is estimated per mount as
the whole-mount shift of the spot positions (up to ±OFFSET_MAX_UM) that places the
spots deepest inside grains of the BSE image, where grains are everything brighter
than the black epoxy (gray > --epoxy-gray).  It is applied (spot_offset_applied =
true) only if it raises the fraction of spots that fall on a grain by at least
--offset-min-gain; extract_zircon_images.py then adds it to every spot.
--no-spot-offset disables the estimate.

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

from paths import (ALIGNMENT_CSV as CSV, SEM_DIR as SEMDIR, DATA_DIR,
                   MOSAIC_DIR as MOSDIR, ALIGNED_SEM_DIR as OUT)

OFFSET_MAX_UM = 90.0     # largest spot offset searched (µm, each axis)
OFFSET_CAP_UM = 10.0     # depth inside a grain counted up to this distance (µm)
OFFSET_UPP = 2.5         # sampling of the search windows (µm/px)


def estimate_spot_offset(sem, T, align_path, mosaic_size, spots, epoxy_gray=24,
                         min_gain=0.03):
    """Whole-mount offset (dx, dy, stage µm) of the spot positions; see module doc.

    sem: raw SEM image (2-D float array); T: 3x3 similarity matrix SEM px -> mosaic
    px; spots: list of dicts with stage 'x', 'y' (µm).  Returns a dict with the
    offset, the fractions of usable spots on a grain without and with it, and
    whether it is applied."""
    import xml.etree.ElementTree as ET
    from scipy import ndimage
    a = ET.parse(align_path).getroot().find("Alignment")
    cx, cy = (float(v) for v in a.find("Center").text.split(","))
    sw, sh = (float(v) for v in a.find("Size").text.split(","))
    ux, uy = sw / mosaic_size[0], sh / mosaic_size[1]
    Tinv = np.linalg.inv(T)
    r = int(OFFSET_MAX_UM / OFFSET_UPP)
    half = r + int(2 * OFFSET_CAP_UM / OFFSET_UPP) + 2
    off = np.arange(-half, half + 1) * OFFSET_UPP                 # µm from the spot
    depth = []
    for s in spots:
        px = (s["x"] - (cx - sw / 2)) / ux
        py = (s["y"] - (cy - sh / 2)) / uy
        gx, gy = np.meshgrid(px + off / ux, py + off / uy)
        S = Tinv @ np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
        w = ndimage.map_coordinates(sem, [S[1], S[0]], order=1, cval=-1.0).reshape(gx.shape)
        c = half
        if (w[c - r:c + r + 1, c - r:c + r + 1] >= 0).mean() < 0.9:
            continue                                             # off the imaged area
        g = ndimage.uniform_filter(w, 3) > epoxy_gray
        if not g.any():
            continue
        d = np.minimum(ndimage.distance_transform_edt(g) * OFFSET_UPP, OFFSET_CAP_UM)
        depth.append(d[c - r:c + r + 1, c - r:c + r + 1])
    if len(depth) < 10:
        return dict(spot_offset_um=[0.0, 0.0], spot_offset_applied=False,
                    spot_offset_n=len(depth), spot_on_grain=None, spot_on_grain_at_offset=None)
    D = np.array(depth)
    score = ndimage.uniform_filter(D.mean(0), 3)
    iy, ix = np.unravel_index(np.argmax(score), score.shape)
    on0, on1 = float((D[:, r, r] > 0).mean()), float((D[:, iy, ix] > 0).mean())
    dx, dy = float((ix - r) * OFFSET_UPP), float((iy - r) * OFFSET_UPP)
    return dict(spot_offset_um=[dx, dy], spot_offset_applied=bool(on1 - on0 >= min_gain),
                spot_offset_n=len(D), spot_on_grain=round(on0, 3),
                spot_on_grain_at_offset=round(on1, 3))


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
    ap.add_argument("--no-spot-offset", action="store_true",
                    help="do not estimate the per-mount spot offset")
    ap.add_argument("--epoxy-gray", type=float, default=24,
                    help="BSE gray level (0-255) below which a pixel counts as epoxy")
    ap.add_argument("--offset-min-gain", type=float, default=0.03,
                    help="apply the spot offset only if it raises the fraction of "
                         "spots on a grain by at least this much")
    args = ap.parse_args()
    from extract_zircon_images import parse_scancsv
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
        scan = DATA_DIR / f"{base}.scancsv"
        if not args.no_spot_offset and scan.exists():
            so = estimate_spot_offset(np.asarray(sem, np.float32), T.params,
                                      MOSDIR / f"{base}.Align", (MW, MH),
                                      parse_scancsv(str(scan)), args.epoxy_gray,
                                      args.offset_min_gain)
            transforms[base].update(so)
            if so["spot_on_grain"] is not None:
                print(f"    spot offset ({so['spot_offset_um'][0]:+.1f}, "
                      f"{so['spot_offset_um'][1]:+.1f}) µm: spots on a grain "
                      f"{so['spot_on_grain']:.0%} -> {so['spot_on_grain_at_offset']:.0%}"
                      f"  [{'applied' if so['spot_offset_applied'] else 'not applied'}]")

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
