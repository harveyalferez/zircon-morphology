#!/usr/bin/env python
"""Overlay the laser marks on each SEM image (a visual alignment check).

For every SEM .tiff that has a co-located .Align in the SEM_images folder, all
selected laser spots from that sample's .scancsv are drawn as red rings (white
halo) at the true ablation-spot size on a downscaled copy of the SEM image.  If
the .Align is correct the marks sit on the (bright) grains.

The .Align origin convention (geometric centre vs top-left corner) is
auto-detected per image — whichever lands the spots on brighter pixels.

Output: one PNG per SEM image in  sem_spot_overlays/.
Uses only PIL, so any Python works:
  python3 overlay_marks_on_sem.py               # all SEM images with a .Align
  python3 overlay_marks_on_sem.py --label       # also draw the spot name
"""
import argparse, csv, os, re, xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from paths import BASE, SEM_DIR as SEM, DATA_DIR as DATA
OUT = BASE / "sem_spot_overlays"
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


def win(gpx, w, h, ix, iy, r=2):
    t = c = 0
    for yy in range(max(0, iy - r), min(h, iy + r + 1)):
        for xx in range(max(0, ix - r), min(w, ix + r + 1)):
            t += gpx[xx, yy]; c += 1
    return t / c if c else 0


def resolve_origin(cx, cy, sw, sh, w, h, ppx, ppy, spots, gpx):
    """Pick the .Align origin convention that lands spots on brighter pixels."""
    best = None
    for nm, x0, y0 in (("center", cx - sw / 2, cy - sh / 2), ("top-left", cx, cy)):
        tot = 0.0; inb = 0
        for _, X, Y, _sz in spots:
            ix = int((X - x0) * ppx); iy = int((Y - y0) * ppy)
            if 0 <= ix < w and 0 <= iy < h:
                inb += 1; tot += win(gpx, w, h, ix, iy)
        sc = (round(tot / inb if inb else 0), inb)
        if best is None or sc > best[0]:
            best = (sc, x0, y0, nm)
    return best[1], best[2], best[3]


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

    tiffs = sorted(f for f in os.listdir(SEM)
                   if re.match(r"#\d", f) and f.lower().endswith((".tiff", ".tif"))
                   and os.path.exists(SEM / (os.path.splitext(f)[0] + ".Align")))
    for tf in tiffs:
        base = os.path.splitext(tf)[0]
        num = int(re.match(r"#(\d+)", base).group(1))
        sc = scancsv_for_num(num)
        if not sc:
            print(f"[skip] no .scancsv for #{num}"); continue
        spots = parse_scancsv(sc)

        img = Image.open(SEM / tf).convert("RGB")
        W, H = img.size
        gpx = img.convert("L").load()
        cx, cy, sw, sh = parse_align(SEM / (base + ".Align"))
        ppx, ppy = W / sw, H / sh
        x0, y0, conv = resolve_origin(cx, cy, sw, sh, W, H, ppx, ppy, spots, gpx)

        scale = min(1.0, args.max_width / W)
        dw, dh = int(W * scale), int(H * scale)
        disp = img.resize((dw, dh))
        dppx, dppy = dw / sw, dh / sh
        band = 40
        canvas = Image.new("RGB", (dw, dh + band), (245, 245, 245))
        canvas.paste(disp, (0, band))
        d = ImageDraw.Draw(canvas)

        on = 0
        for name, X, Y, size in spots:
            px = (X - x0) * dppx
            py = (Y - y0) * dppy + band
            if not (0 <= px < dw and band <= py < dh + band):
                continue
            on += 1
            r = max(4.0, (size / 2.0) * dppx)
            d.ellipse([px - r - 1, py - r - 1, px + r + 1, py + r + 1],
                      outline=(255, 255, 255), width=3)
            d.ellipse([px - r, py - r, px + r, py + r], outline=(255, 0, 0), width=1)
            if args.label:
                d.text((px + r + 1, py - r), name, fill=(255, 0, 0), font=font)

        d.text((8, 10), f"{base}   —   {on}/{len(spots)} marks in frame   "
               f"({sw / W:.2f} µm/px, {conv} .Align)", fill=(0, 0, 0), font=font)
        out_path = OUT / f"{base}__marks.png"
        canvas.save(out_path)
        print(f"{base}: {on}/{len(spots)} marks ({conv})  →  {out_path.name}")

    print(f"\nOverlays → {OUT}/")


if __name__ == "__main__":
    main()
