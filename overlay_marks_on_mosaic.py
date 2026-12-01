#!/usr/bin/env python
"""Overlay the laser marks on each original optical Mosaic image (a visual
alignment check).  For every Mosaic BMP that has a .Align, all selected laser
spots from that sample's .scancsv are drawn on a downscaled copy of the mosaic
as red rings (with a white halo) at the true ablation-spot size.  If the .Align
is correct the marks sit on the grains.

Output: one PNG per mosaic in  mosaic_spot_overlays/.
Uses only PIL, so any Python works:
  python3 overlay_marks_on_mosaic.py            # all mosaics
  python3 overlay_marks_on_mosaic.py --max-width 4000
"""
import argparse, csv, os, re, xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from paths import BASE, MOSAIC_DIR as MOS, DATA_DIR as DATA
OUT = BASE / "mosaic_spot_overlays"
_SPOTSIZE_RX = re.compile(r"Laser\.SpotSize\s*=\s*([\d.]+)")


def parse_align(p):
    a = ET.parse(p).getroot().find("Alignment")
    cx, cy = [float(v) for v in a.find("Center").text.split(",")]
    sw, sh = [float(v) for v in a.find("Size").text.split(",")]
    return cx, cy, sw, sh


def parse_scancsv(p):
    spots = []
    with open(p, encoding="latin-1") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or len(row) < 6:
                continue
            try:
                if int(row[2]) != 1:
                    continue
            except ValueError:
                continue
            coords = [float(v) for v in row[5].split(",")]
            size = 15.0
            if len(row) > 7:
                m = _SPOTSIZE_RX.search(row[7])
                if m:
                    size = float(m.group(1))
            spots.append((row[1], coords[0], coords[1], size))
    return spots


def scancsv_for_num(num):
    """Flat scancsv/ folder: pick the .scancsv whose name starts with '#<num>'
    (completeD preferred, then complete, then last by name)."""
    fs = sorted(f for f in os.listdir(DATA)
                if f.endswith(".scancsv") and re.search(r"#" + str(num) + r"(?!\d)", f))
    pref = [f for f in fs if "completeD" in f] or [f for f in fs if "complete" in f.lower()]
    return DATA / (pref or fs)[-1] if (pref or fs) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-width", type=int, default=3200, help="downscaled overlay width (px)")
    ap.add_argument("--label", action="store_true", help="also draw the spot name by each mark")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    bmps = sorted(f for f in os.listdir(MOS)
                  if re.match(r"#\d", f) and f.lower().endswith(".bmp")
                  and os.path.exists(MOS / (os.path.splitext(f)[0] + ".Align")))
    for bmp in bmps:
        base = os.path.splitext(bmp)[0]
        num = int(re.match(r"#(\d+)", base).group(1))
        sc = scancsv_for_num(num)
        if not sc:
            print(f"[skip] no .scancsv for #{num}"); continue
        spots = parse_scancsv(sc)

        img = Image.open(MOS / bmp).convert("RGB")
        W, H = img.size
        cx, cy, sw, sh = parse_align(MOS / (base + ".Align"))
        x_min, y_min = cx - sw / 2, cy - sh / 2

        scale = min(1.0, args.max_width / W)
        dw, dh = int(W * scale), int(H * scale)
        disp = img.resize((dw, dh))
        dppx, dppy = dw / sw, dh / sh          # display px per µm
        band = 40
        canvas = Image.new("RGB", (dw, dh + band), (245, 245, 245))
        canvas.paste(disp, (0, band))
        d = ImageDraw.Draw(canvas)

        on = 0
        for name, X, Y, size in spots:
            px = (X - x_min) * dppx
            py = (Y - y_min) * dppy + band
            if not (0 <= px < dw and band <= py < dh + band):
                continue
            on += 1
            r = max(4.0, (size / 2.0) * dppx)     # ablation-spot radius in display px
            d.ellipse([px - r - 1, py - r - 1, px + r + 1, py + r + 1],
                      outline=(255, 255, 255), width=3)
            d.ellipse([px - r, py - r, px + r, py + r], outline=(255, 0, 0), width=1)
            if args.label:
                d.text((px + r + 1, py - r), name, fill=(255, 0, 0), font=font)

        d.text((8, 10), f"{base}   —   {on}/{len(spots)} marks in frame   "
               f"({sw / W:.2f} µm/px, geometric-centre .Align)", fill=(0, 0, 0), font=font)
        out_path = OUT / f"{base}__marks.png"
        canvas.save(out_path)
        print(f"{base}: {on}/{len(spots)} marks  →  {out_path.name}")

    print(f"\nOverlays → {OUT}/")


if __name__ == "__main__":
    main()
