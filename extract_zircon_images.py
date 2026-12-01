import csv
import os
import re
import xml.etree.ElementTree as ET
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from paths import (DATA_DIR as data_dir, ALIGNED_SEM_DIR as aligned_sem_dir,
                   MOSAIC_DIR as mosaic_dir, CROPS_SEM_DIR as output_dir,
                   CROPS_OPTICAL_DIR as mosaic_output_dir)
# aligned_sem_dir: SEM warped into the mosaic frame (align_by_points.py)
# mosaic_dir: .bmp + .Align ; output_dir: SEM crops ; mosaic_output_dir: optical crops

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


def extract_sem_crops(spots, mosaic_align_path, aligned_tiff_path, sample_label):
    """Crop each laser spot from the aligned SEM .tiff (SEM in the mosaic frame).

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
    print(f"    Aligned SEM {size_w / img_w:.2f} µm/px")

    out = os.path.join(output_dir, sample_label)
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
def process_sample(base, scancsv_path, modality):
    """Crop one mount; returns True if crops were written, else False (skipped)."""
    spots = parse_scancsv(scancsv_path)     # ALL marked zircons
    print(f"\n=== {base} ===")
    if not spots:
        print("  [SKIP] No selected spots."); return False

    if modality == 'sem':
        align_path, img_path = find_aligned_sem_for_base(base)
        kind = "Aligned SEM .tiff"
    else:
        align_path, img_path = find_mosaic_for_base(base)
        kind = "Mosaic .bmp"
    if align_path is None:
        print(f"  [SKIP] No {kind} + optical .Align for '{base}'."); return False

    print(f"  {kind}: {os.path.basename(img_path)}  (align {os.path.basename(align_path)})")
    print(f"  {len(spots)} marked zircons")
    if modality == 'sem':
        extract_sem_crops(spots, align_path, img_path, base)
    else:
        extract_optical_crops(spots, align_path, img_path, base)
    return True


def run_modality(samples, modality, dest):
    os.makedirs(dest, exist_ok=True)
    done = [b for b, p in samples if process_sample(b, p, modality)]
    skipped = [b for b, _ in samples if b not in done]
    print(f"\n{len(done)}/{len(samples)} mounts cropped → {dest}/")
    if skipped:
        print("  Skipped (no matching image/.Align or no spots):")
        for b in skipped:
            print(f"    - {b}")


samples = list_scancsvs(data_dir)          # (base, scancsv_path) per physical mount

print("\n" + "=" * 60 + "\nSEM crops  →  image_per_marked_zircon/\n" + "=" * 60)
run_modality(samples, 'sem', output_dir)

print("\n" + "=" * 60 + "\nOPTICAL mosaic crops  →  image_per_marked_zircon_mosaic/\n" + "=" * 60)
run_modality(samples, 'optical', mosaic_output_dir)

print("\nAll done.")
