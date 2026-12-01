#!/usr/bin/env python
"""Build Fig. 2 (figures/fig_align_overlay.png): a 1.5 mm detail of the
SEM-to-mosaic overlay written by align_by_points.py for mount #2 Z1003
(aligned grid 0.758 um/px), with a 250 um scale bar.  Read-only.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from common import ALIGNED, FIGURES, MOSAIC, parse_align

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
MOUNT = "#2 Z1003 BSE0000_stitch"
FOV_UM, OUT_PX, BAR_UM = 1500.0, 1000, 250.0


def main():
    ov = Image.open(ALIGNED / f"{MOUNT}__overlay.png")
    _, _, sw, _ = parse_align(MOSAIC / f"{MOUNT}.Align")
    upp = sw / ov.size[0]
    n = int(round(FOV_UM / upp))
    cx, cy = ov.size[0] // 2, ov.size[1] // 2
    im = ov.crop((cx - n // 2, cy - n // 2, cx + n // 2, cy + n // 2)).resize((OUT_PX, OUT_PX),
                                                                            Image.LANCZOS)
    d = ImageDraw.Draw(im)
    L = int(round(BAR_UM / FOV_UM * OUT_PX))
    x1, y1 = OUT_PX - 40, OUT_PX - 40
    d.rectangle([x1 - L - 12, y1 - 52, x1 + 12, y1 + 16], fill=(0, 0, 0))
    d.rectangle([x1 - L, y1 - 8, x1, y1], fill=(255, 255, 255))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 30)
    except OSError:
        font = ImageFont.load_default()
    d.text((x1 - L / 2, y1 - 14), f"{BAR_UM:g} µm", fill=(255, 255, 255), anchor="md", font=font)
    im.save(FIGURES / "fig_align_overlay.png")
    print(f"{MOUNT}: {upp:.3f} um/px, crop {n} px = {FOV_UM:g} um")


if __name__ == "__main__":
    main()
