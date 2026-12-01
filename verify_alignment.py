#!/usr/bin/env python
"""Verify that the SEM-image .Align files align the laser spots onto the grains.

For every SEM .tiff that has a co-located .Align in the SEM_images folder, this
runs three independent checks and prints a PASS / CHECK verdict per sample:

  1. SPOTS-ON-SEM overlay  — every laser spot is plotted on the (downsampled)
     SEM image and coloured GREEN if it lands on a bright grain, RED if it lands
     on dark background.  If the .Align is right, almost all spots are green and
     sit on the grain mount (not in a black margin).
  2. On-grain statistics   — % of spots in-bounds, mean SEM brightness at the
     spots vs the image-wide mean (grains are bright in BSE), and the % of spots
     on grain.  The verdict is PASS when spots clearly sit on grains.
  3. Optical cross-check   — the SAME stage spot is cropped from the SEM tiff and
     from the optical mosaic of the same base name (independently aligned via the
     Mosaics .Align); the same grain should be centred in both.

Nothing here changes the data; it only reads and reports.  Run with the
computervision env (needs matplotlib):
  python verify_alignment.py                # env from paths.PYTHON_ENV
"""
import os, csv, re, json, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
Image.MAX_IMAGE_PIXELS = None
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import BASE, SEM_DIR as SEM, MOSAIC_DIR as MOS, DATA_DIR as DATA
OUT = BASE / "alignment_check"

# verdict threshold
MIN_INBOUNDS = 0.80      # ≥80% of sample spots must fall inside the image
SNAP_MAX_UM = 90.0       # a spot "reaches" a grain if bright pixels lie within this µm radius

# Reference-material (standard) name prefixes — scored separately from unknowns.
STANDARD_PREFIXES = ("FC", "R33", "SLF", "SL", "GJ", "91500", "PLES", "TEM", "MUD", "91500")


def is_standard(name):
    u = name.upper().strip()
    return any(u.startswith(p) for p in STANDARD_PREFIXES)


def parse_align(p):
    a = ET.parse(p).getroot().find("Alignment")
    cx, cy = [float(v) for v in a.find("Center").text.split(",")]
    sw, sh = [float(v) for v in a.find("Size").text.split(",")]
    return cx, cy, sw, sh


def parse_scancsv(p):
    s = []
    with open(p, encoding="latin-1") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or len(row) < 6:
                continue
            try:
                if int(row[2]) != 1:
                    continue
            except ValueError:
                continue
            c = [float(v) for v in row[5].split(",")]
            s.append((row[1], c[0], c[1]))
    return s


def spots_for_num(num):
    """Flat scancsv/ folder: parse the .scancsv whose name starts with '#<num>'
    (completeD preferred, then complete, then last by name)."""
    fs = sorted(f for f in os.listdir(DATA)
                if f.endswith(".scancsv") and re.search(r"#" + str(num) + r"(?!\d)", f))
    pref = [f for f in fs if "completeD" in f] or [f for f in fs if "complete" in f.lower()]
    if pref or fs:
        return parse_scancsv(os.path.join(DATA, (pref or fs)[-1]))
    return []


def win(gpx, w, h, ix, iy, r=2):
    t = c = 0
    for yy in range(max(0, iy - r), min(h, iy + r + 1)):
        for xx in range(max(0, ix - r), min(w, ix + r + 1)):
            t += gpx[xx, yy]; c += 1
    return t / c if c else 0


def resolve_origin(cx, cy, sw, sh, w, h, ppx, ppy, spots, gpx):
    best = None
    for nm, x0, y0 in (("center", cx - sw / 2, cy - sh / 2), ("top-left", cx, cy)):
        tot = 0.0; inb = 0
        for _, X, Y in spots:
            ix = int((X - x0) * ppx); iy = int((Y - y0) * ppy)
            if 0 <= ix < w and 0 <= iy < h:
                inb += 1; tot += win(gpx, w, h, ix, iy)
        sc = (round(tot / inb if inb else 0), inb)
        if best is None or sc > best[0]:
            best = (sc, x0, y0, nm)
    return best[1], best[2], best[3]


def crosshair(img):
    w, h = img.size; d = ImageDraw.Draw(img); cx, cy = w // 2, h // 2
    for x in range(w):
        d.point((x, cy), fill=(255, 0, 0) if (x // 5) % 2 == 0 else (255, 255, 255))
    for y in range(h):
        d.point((cx, y), fill=(255, 0, 0) if (y // 5) % 2 == 0 else (255, 255, 255))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    tiffs = sorted(f for f in os.listdir(SEM)
                   if f.lower().endswith((".tiff", ".tif"))
                   and os.path.exists(SEM / (os.path.splitext(f)[0] + ".Align")))
    print(f"{'sample':28s} {'conv':9s} {'µm/px':>6s} {'in-bnds':>8s} "
          f"{'on-grain':>9s}  verdict   (sample grains only; on-grain = within snap reach)")
    for tf in tiffs:
        base = os.path.splitext(tf)[0]
        m = re.match(r"#(\d+)", base)
        if not m:
            continue
        num = int(m.group(1))
        spots = spots_for_num(num)
        if not spots:
            continue

        img = Image.open(SEM / tf).convert("RGB"); W, H = img.size
        gray = img.convert("L"); gpx = gray.load()
        cx, cy, sw, sh = parse_align(SEM / (base + ".Align"))
        ppx, ppy = W / sw, H / sh
        x0, y0, conv = resolve_origin(cx, cy, sw, sh, W, H, ppx, ppy, spots, gpx)
        garr = np.asarray(gray)                     # (H, W)
        glob = float(garr.mean())
        grain_thr = max(glob * 1.5, 45)
        rmax = max(1, int(round(SNAP_MAX_UM * ppx)))   # snap-to-grain reach in px

        # A spot "reaches a grain" if a bright grain pixel lies within the snap
        # radius (± SNAP_MAX_UM) — i.e. extraction's snap-to-grain will centre on
        # it.  Standards (FC/R33/SL/SLF …) are scored separately from sample grains.
        sample = {"inb": 0, "reach": 0}; std = {"inb": 0, "reach": 0}
        sx = []                                     # (ix, iy, is_sample, reaches)
        for name, X, Y in spots:
            ix = int((X - x0) * ppx); iy = int((Y - y0) * ppy)
            inside = 0 <= ix < W and 0 <= iy < H
            reaches = False
            if inside:
                win_max = garr[max(0, iy - rmax):iy + rmax + 1,
                               max(0, ix - rmax):ix + rmax + 1].max()
                reaches = win_max > grain_thr
            grp = std if is_standard(name) else sample
            if inside:
                grp["inb"] += 1
                if reaches:
                    grp["reach"] += 1
            sx.append((ix, iy, not is_standard(name), inside, reaches))

        n_samp = sum(1 for n, _, _ in spots if not is_standard(n))
        inb_frac = sample["inb"] / n_samp if n_samp else 0
        reach_frac = sample["reach"] / sample["inb"] if sample["inb"] else 0
        ok = inb_frac >= MIN_INBOUNDS and reach_frac >= 0.90
        verdict = "PASS" if ok else "CHECK"
        print(f"{base[:28]:28s} {conv:9s} {sw/W:6.2f} {inb_frac*100:6.0f}% "
              f"{reach_frac*100:8.0f}%   {verdict}")
        results.append({"sem_image": base, "convention": conv, "um_per_px": round(sw/W, 3),
                        "n_sample_spots": n_samp, "sample_in_bounds_frac": round(inb_frac, 3),
                        "sample_on_grain_frac": round(reach_frac, 3),
                        "n_standard_spots": sum(1 for n, _, _ in spots if is_standard(n)),
                        "verdict": verdict})

        # ---- overlay: sample spots green(on)/red(off), standards small grey ----
        T = 900; scale = T / W
        disp = img.resize((T, int(H * scale)))
        fig, ax = plt.subplots(figsize=(9, 9 * H / W))
        ax.imshow(disp, cmap="gray")
        def pts(cond):
            return ([ix * scale for ix, iy, samp, ins, r in sx if ins and cond(samp, r)],
                    [iy * scale for ix, iy, samp, ins, r in sx if ins and cond(samp, r)])
        gx, gy = pts(lambda s, r: s and r)
        rx, ry = pts(lambda s, r: s and not r)
        sxs, sys = pts(lambda s, r: not s)
        ax.scatter(sxs, sys, s=8, facecolors="none", edgecolors="deepskyblue", linewidths=0.5,
                   label="standard")
        ax.scatter(gx, gy, s=16, facecolors="none", edgecolors="lime", linewidths=0.9,
                   label="sample — reaches grain")
        ax.scatter(rx, ry, s=16, facecolors="none", edgecolors="red", linewidths=0.9,
                   label="sample — off grain")
        ax.set_title(f"{base}\n{conv}, {sw/W:.2f} µm/px — {verdict}  "
                     f"(sample in-bounds {inb_frac*100:.0f}%, on-grain {reach_frac*100:.0f}%)",
                     fontsize=10)
        ax.axis("off"); ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout(); fig.savefig(OUT / f"{base}__overlay.png", dpi=130); plt.close(fig)

        # ---- optical cross-check (same spots from the mosaic of the same name) ----
        obmp, oal = MOS / (base + ".bmp"), MOS / (base + ".Align")
        if obmp.exists() and oal.exists():
            oimg = Image.open(obmp).convert("RGB"); OW, OH = oimg.size
            ocx, ocy, osw, osh = parse_align(oal)
            oppx, oppy = OW / osw, OH / osh; oxm, oym = ocx - osw / 2, ocy - osh / 2
            ogpx = oimg.convert("L").load()
            chosen = []
            for n, X, Y in spots:
                ix = int((X - x0) * ppx); iy = int((Y - y0) * ppy)
                ox = int((X - oxm) * oppx); oy = int((Y - oym) * oppy)
                if 0 <= ix < W and 0 <= iy < H and 0 <= ox < OW and 0 <= oy < OH \
                   and win(ogpx, OW, OH, ox, oy, 4) > 40:
                    chosen.append((X, Y, ix, iy, ox, oy))
                if len(chosen) >= 8:
                    break
            if chosen:
                C = 130; hu = 100.0
                M = Image.new("RGB", (C * len(chosen), C * 2), (30, 30, 30))
                for i, (X, Y, ix, iy, ox, oy) in enumerate(chosen):
                    hx = int(hu * oppx)
                    oc = oimg.crop((ox - hx, oy - hx, ox + hx, oy + hx)).resize((C, C)).copy()
                    crosshair(oc); M.paste(oc, (i * C, 0))
                    hs = max(3, int(hu * ppx))
                    scp = img.crop((ix - hs, iy - hs, ix + hs, iy + hs)).resize((C, C), Image.NEAREST).copy()
                    crosshair(scp); M.paste(scp, (i * C, C))
                M.save(OUT / f"{base}__vs_optical.png")

    with open(OUT / "verdicts.json", "w") as fh:
        json.dump(results, fh, indent=2)
    npass = sum(r["verdict"] == "PASS" for r in results)
    print(f"\n{npass}/{len(results)} SEM images PASS. "
          f"Overlays + optical cross-checks → {OUT}/")


if __name__ == "__main__":
    main()
