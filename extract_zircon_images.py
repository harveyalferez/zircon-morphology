"""Crop every laser-marked zircon from the SEM (BSE) image and the optical mosaic.

Each crop is centred on the laser spot and spans 14 spot diameters (210 µm for a
15 µm spot).  SEM crops are cut in one of two modes (--sem-grid):

  native (default)  resampled directly from the raw SEM image through the two-point
                    similarity transform of align_by_points.py, at one common pixel
                    size for every mount (--um-per-px, default 2.5 µm/px).  Every
                    grain is then seen at the same resolution, whatever the pixel
                    size of its SEM image or of the laser's optical mosaic.  The
                    common pixel size should be at least the coarsest native SEM
                    pixel size, so that no image is upsampled (a warning is printed
                    otherwise).
  mosaic            quick look: cut from the SEM warped into the optical mosaic's
                    pixel grid (aligned_sem_points/<base>.tiff).  The crop pixel
                    size is then that of each mount's mosaic and differs between
                    mounts.

Optical crops are always cut from the mosaic at its own pixel size.  A
crops_info.json written next to the SEM crops records the mode and each mount's
crop pixel size and window.

    python extract_zircon_images.py                     # native SEM crops, 2.5 µm/px
    python extract_zircon_images.py --um-per-px 3.0     # another common pixel size
    python extract_zircon_images.py --sem-grid mosaic   # quick-look mosaic-grid crops
"""
import argparse
import csv
import json
import os
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from paths import (DATA_DIR as data_dir, ALIGNED_SEM_DIR as aligned_sem_dir,
                   MOSAIC_DIR as mosaic_dir, SEM_DIR as sem_dir,
                   CROPS_SEM_DIR as output_dir, CROPS_OPTICAL_DIR as mosaic_output_dir)
# aligned_sem_dir: SEM warped into the mosaic frame + transforms.json (align_by_points.py)
# mosaic_dir: .bmp + .Align ; sem_dir: raw SEM ; output_dir: SEM crops ; mosaic_output_dir: optical crops

DEFAULT_UM_PER_PX = 2.5            # common SEM crop pixel size in native mode (µm/px)
OVERSAMPLE = 4                     # native mode: sample 4x finer, then box-average

# Every marked zircon in the .scancsv is cropped — standards (FC / R33 / SL) and
# unknowns alike; nothing is filtered out.

# Each crop's half-width (µm) is this multiple of the spot's ablation diameter,
# so the laser pit always occupies the same fraction of the image regardless of
# whether it was a 10 µm or 15 µm spot.
SPOT_HALF_MULTIPLE = 7.0
DEFAULT_SPOT_UM    = 15.0          # fallback if a row has no Laser.SpotSize

# Crops are saved as clean grayscale (the laser spot sits at the crop centre by
# construction).  The pit marker is NOT baked in here — it is drawn on the
# isolated grain by the clustering montage (cluster_zircons.py), so it always
# lands on the zircon and nothing survives isolation as a stray ring.

_SPOTSIZE_RX = re.compile(r'Laser\.SpotSize\s*=\s*([\d.]+)')


def parse_align(align_path):
    """Return (center_x, center_y, size_w, size_h) µm from a .Align file."""
    alignment = ET.parse(align_path).getroot().find('Alignment')
    cx, cy = [float(v) for v in alignment.find('Center').text.split(',')]
    sw, sh = [float(v) for v in alignment.find('Size').text.split(',')]
    return cx, cy, sw, sh


def parse_scancsv(scancsv_path):
    """Return list of {'name', 'x', 'y', 'size'} for every selected spot.

    'size' is the ablation laser spot diameter in µm (Ablation Settings column),
    used to scale the crop and draw the pit.
    """
    spots = []
    with open(scancsv_path, 'r', encoding='latin-1') as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or len(row) < 6:
                continue
            try:
                if int(row[2]) != 1:                 # column 2 = Selected
                    continue
            except ValueError:
                continue
            coords = [float(v) for v in row[5].split(',')]
            size = DEFAULT_SPOT_UM
            if len(row) > 7:
                m = _SPOTSIZE_RX.search(row[7])       # column 7 = Ablation Settings
                if m:
                    size = float(m.group(1))
            spots.append({'name': row[1], 'x': coords[0], 'y': coords[1], 'size': size})
    return spots


def list_scancsvs(data_dir):
    """Flat scancsv/ folder: every '#N ...*.scancsv', one entry per physical mount.

    Returns a list of (base, scancsv_path) sorted by name, where `base` is the
    scancsv stem (e.g. '#1 SA2 BSE_stitch').  Several mounts share a sample
    number '#N' (e.g. '#1 SA2', '#1 Z1206', '#1 Z2602'), so `base` — not the
    number — is the matching key: it is identical to the aligned SEM .tiff
    (aligned_sem_points/) and the mosaic .bmp/.Align (mosaics/) for the same
    mount, and it names the crop output folder and the downstream labels."""
    return [(os.path.splitext(f)[0], os.path.join(data_dir, f))
            for f in sorted(os.listdir(data_dir)) if f.endswith('.scancsv')]


def safe_filename(name):
    return name.replace('/', '_').replace('\\', '_').replace(':', '_')


def find_aligned_sem_for_base(base):
    """Return (mosaic_align_path, aligned_tiff_path) for a mount's base name.

    The aligned SEM .tiff (aligned_sem_points/) is the SEM warped into the optical
    mosaic's pixel grid, spanning the mosaic's stage footprint, so laser spots are
    mapped with the mosaic .Align (spot µm -> px directly).  The .tiff and .Align
    share the mount's exact base name.
    """
    align = os.path.join(mosaic_dir, base + '.Align')
    if os.path.exists(align):
        for ext in ('.tiff', '.tif'):
            tiff = os.path.join(aligned_sem_dir, base + ext)
            if os.path.exists(tiff):
                return align, tiff
    return None, None


def extract_sem_crops(spots, mosaic_align_path, aligned_tiff_path, sample_label, out_root):
    """Quick-look mode: crop each laser spot from the aligned SEM .tiff (SEM in the
    mosaic frame), at the mosaic's pixel size.

    The aligned .tiff covers the same stage footprint as the mosaic (Center/Size
    from the .Align), so each spot maps directly: spot µm -> aligned-SEM px.
    Spots outside the SEM's coverage fall on black (un-imaged) pixels and are
    dropped later by the clustering step."""
    cx, cy, size_w, size_h = parse_align(mosaic_align_path)
    img = Image.open(aligned_tiff_path).convert('RGB')
    img_w, img_h = img.size
    ppux = img_w / size_w
    ppuy = img_h / size_h
    x_min, y_min = cx - size_w / 2, cy - size_h / 2
    print(f"    Aligned SEM {size_w / img_w:.2f} µm/px (mosaic grid)")

    out = os.path.join(out_root, sample_label)
    os.makedirs(out, exist_ok=True)
    saved, skipped = 0, []
    for spot in spots:
        px = int(round((spot['x'] - x_min) * ppux))
        py = int(round((spot['y'] - y_min) * ppuy))
        half_um = SPOT_HALF_MULTIPLE * spot['size']
        half_x = int(round(half_um * ppux))
        half_y = int(round(half_um * ppuy))
        left, right = max(0, px - half_x), min(img_w, px + half_x)
        top, bottom = max(0, py - half_y), min(img_h, py + half_y)
        if right <= left or bottom <= top:
            skipped.append(spot['name']); continue

        crop = img.crop((left, top, right, bottom))
        crop.save(os.path.join(out, f"{safe_filename(spot['name'])}.png"))
        saved += 1
    print(f"    Saved {saved} SEM crops → {out}")
    if skipped:
        print(f"    Skipped (out of bounds): {len(skipped)}")
    return dict(um_per_px=size_w / img_w)


def find_raw_sem_for_base(base):
    """Return the raw SEM .tif/.tiff for a mount's base name, or None."""
    for ext in ('.tiff', '.tif'):
        f = os.path.join(sem_dir, base + ext)
        if os.path.exists(f):
            return f
    return None


def load_transforms():
    """base -> 3x3 similarity matrix (raw SEM px -> full-resolution mosaic px)."""
    path = os.path.join(aligned_sem_dir, 'transforms.json')
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run align_by_points.py first")
    with open(path) as fh:
        return {b: np.array(v['matrix']) for b, v in json.load(fh).items()}


def extract_native_sem_crops(spots, base, matrix, um_per_px, out_root):
    """Native mode: resample each spot's crop directly from the raw SEM image.

    A spot's stage position (µm) is mapped to mosaic px through the .Align and
    the mosaic size, then to raw-SEM px through the inverse of the two-point
    similarity transform.  The crop is sampled on a square stage-aligned grid at
    um_per_px / OVERSAMPLE (bilinear) and box-averaged by OVERSAMPLE, so every
    output pixel integrates um_per_px x um_per_px of the specimen.  Pixels outside
    the SEM image are black; crops that are mostly black are dropped later by the
    clustering step, as in mosaic mode."""
    from scipy import ndimage
    align = os.path.join(mosaic_dir, base + '.Align')
    bmp = os.path.join(mosaic_dir, base + '.bmp')
    cx, cy, size_w, size_h = parse_align(align)
    mw, mh = Image.open(bmp).size
    ux, uy = size_w / mw, size_h / mh                       # µm per mosaic px
    sem_upp = ux * float(np.sqrt(abs(np.linalg.det(matrix[:2, :2]))))
    print(f"    Raw SEM {sem_upp:.2f} µm/px → crops at {um_per_px:.2f} µm/px")
    if um_per_px < sem_upp - 1e-6:
        print(f"    [warn] {um_per_px} µm/px is finer than this SEM image "
              f"({sem_upp:.2f} µm/px): its crops are upsampled")
    Tinv = np.linalg.inv(matrix)
    sem = np.asarray(Image.open(find_raw_sem_for_base(base)).convert('L'), np.float32)

    out = os.path.join(out_root, base)
    os.makedirs(out, exist_ok=True)
    windows = set()
    for spot in spots:
        window = 2 * SPOT_HALF_MULTIPLE * spot['size']      # µm
        N = int(round(window / um_per_px))
        n = N * OVERSAMPLE
        off = (np.arange(n) - (n - 1) / 2) * (um_per_px / OVERSAMPLE)   # µm from the spot
        px = (spot['x'] - (cx - size_w / 2)) / ux
        py = (spot['y'] - (cy - size_h / 2)) / uy
        gx, gy = np.meshgrid(px + off / ux, py + off / uy)
        S = Tinv @ np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
        v = ndimage.map_coordinates(sem, [S[1], S[0]], order=1, cval=0.0).reshape(n, n)
        v = v.reshape(N, OVERSAMPLE, N, OVERSAMPLE).mean(axis=(1, 3))
        im = Image.fromarray(np.clip(np.rint(v), 0, 255).astype(np.uint8)).convert('RGB')
        im.save(os.path.join(out, f"{safe_filename(spot['name'])}.png"))
        windows.add(window)
    print(f"    Saved {len(spots)} SEM crops → {out}")
    return dict(um_per_px=um_per_px, native_sem_um_per_px=round(sem_upp, 4),
                window_um=sorted(windows))


def find_mosaic_for_base(base):
    """Return (align_path, bmp_path) for a mount's optical mosaic.

    Uses the '#N ...' BMP in the mosaics folder with a co-located .Align of the
    mount's exact base name (matched by file name, like the aligned SEM)."""
    bmp = os.path.join(mosaic_dir, base + '.bmp')
    align = os.path.join(mosaic_dir, base + '.Align')
    if os.path.exists(bmp) and os.path.exists(align):
        return align, bmp
    return None, None


def extract_optical_crops(spots, align_path, bmp_path, sample_label):
    """Crop each laser spot from the optical mosaic .bmp (spot µm -> px via the
    .Align).  Grains are dark on light epoxy; the crop is saved as-is."""
    cx, cy, size_w, size_h = parse_align(align_path)
    img = Image.open(bmp_path).convert('RGB')
    img_w, img_h = img.size
    ppux = img_w / size_w
    ppuy = img_h / size_h
    x_min, y_min = cx - size_w / 2, cy - size_h / 2
    print(f"    Mosaic {size_w / img_w:.2f} µm/px (geometric-centre)")

    out = os.path.join(mosaic_output_dir, sample_label)
    os.makedirs(out, exist_ok=True)
    saved, skipped = 0, []
    for spot in spots:
        px = int(round((spot['x'] - x_min) * ppux))
        py = int(round((spot['y'] - y_min) * ppuy))
        half_um = SPOT_HALF_MULTIPLE * spot['size']
        half_x = int(round(half_um * ppux))
        half_y = int(round(half_um * ppuy))
        left, right = max(0, px - half_x), min(img_w, px + half_x)
        top, bottom = max(0, py - half_y), min(img_h, py + half_y)
        if right <= left or bottom <= top:
            skipped.append(spot['name']); continue
        crop = img.crop((left, top, right, bottom))
        crop.save(os.path.join(out, f"{safe_filename(spot['name'])}.png"))
        saved += 1
    print(f"    Saved {saved} optical crops → {out}")
    if skipped:
        print(f"    Skipped (out of bounds): {len(skipped)}")


# ---------------------------------------------------------------------------
# Main: SEM crops + optical mosaic crops, one folder per sample
# ---------------------------------------------------------------------------
def process_sample(base, scancsv_path, modality, sem_grid, um_per_px, out_root, transforms):
    """Crop one mount; returns the mount's crop info, or None if it was skipped."""
    spots = parse_scancsv(scancsv_path)     # ALL marked zircons
    print(f"\n=== {base} ===")
    if not spots:
        print("  [SKIP] No selected spots."); return None

    if modality == 'optical':
        align_path, img_path = find_mosaic_for_base(base)
        if align_path is None:
            print(f"  [SKIP] No mosaic .bmp + .Align for '{base}'."); return None
        print(f"  {len(spots)} marked zircons")
        extract_optical_crops(spots, align_path, img_path, base)
        return {}
    if sem_grid == 'mosaic':
        align_path, img_path = find_aligned_sem_for_base(base)
        if align_path is None:
            print(f"  [SKIP] No aligned SEM .tiff + .Align for '{base}'."); return None
        print(f"  {len(spots)} marked zircons")
        return extract_sem_crops(spots, align_path, img_path, base, out_root)
    have = (base in transforms and find_raw_sem_for_base(base)
            and os.path.exists(os.path.join(mosaic_dir, base + '.Align'))
            and os.path.exists(os.path.join(mosaic_dir, base + '.bmp')))
    if not have:
        print(f"  [SKIP] No raw SEM, transform, mosaic .bmp or .Align for '{base}'."); return None
    print(f"  {len(spots)} marked zircons")
    return extract_native_sem_crops(spots, base, transforms[base], um_per_px, out_root)


def run_modality(samples, modality, dest, sem_grid='native', um_per_px=DEFAULT_UM_PER_PX):
    os.makedirs(dest, exist_ok=True)
    transforms = load_transforms() if modality == 'sem' and sem_grid == 'native' else {}
    info = {}
    for b, p in samples:
        r = process_sample(b, p, modality, sem_grid, um_per_px, dest, transforms)
        if r is not None:
            info[b] = r
    skipped = [b for b, _ in samples if b not in info]
    print(f"\n{len(info)}/{len(samples)} mounts cropped → {dest}/")
    if skipped:
        print("  Skipped (no matching image/.Align or no spots):")
        for b in skipped:
            print(f"    - {b}")
    if modality == 'sem':
        with open(os.path.join(dest, 'crops_info.json'), 'w') as fh:
            json.dump(dict(sem_grid=sem_grid, window_spot_multiple=2 * SPOT_HALF_MULTIPLE,
                           um_per_px=um_per_px if sem_grid == 'native' else None,
                           mounts=info), fh, indent=2)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sem-grid', choices=['native', 'mosaic'], default='native',
                    help='native: resample from the raw SEM at a common pixel size '
                         '(default); mosaic: quick look on the optical-mosaic grid')
    ap.add_argument('--um-per-px', type=float, default=DEFAULT_UM_PER_PX,
                    help='common SEM crop pixel size in native mode (default 2.5)')
    ap.add_argument('--sem-out', default=str(output_dir),
                    help='output folder of the SEM crops (default image_per_marked_zircon/)')
    ap.add_argument('--sem-only', action='store_true', help='skip the optical crops')
    args = ap.parse_args()

    samples = list_scancsvs(data_dir)      # (base, scancsv_path) per physical mount
    mode = (f"native SEM, {args.um_per_px:g} µm/px" if args.sem_grid == 'native'
            else "SEM on the optical-mosaic grid (quick look)")
    print("\n" + "=" * 60 + f"\nSEM crops ({mode})  →  {args.sem_out}/\n" + "=" * 60)
    run_modality(samples, 'sem', args.sem_out, args.sem_grid, args.um_per_px)
    if not args.sem_only:
        print("\n" + "=" * 60 + "\nOPTICAL mosaic crops  →  image_per_marked_zircon_mosaic/\n"
              + "=" * 60)
        run_modality(samples, 'optical', mosaic_output_dir)
    print("\nAll done.")


if __name__ == '__main__':
    main()
