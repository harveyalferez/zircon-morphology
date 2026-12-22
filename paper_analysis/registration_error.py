#!/usr/bin/env python
"""Registration error of the two-point SEM-to-mosaic alignment (Section 4.1, Table S7).

For every mount, up to 60 unknown-grain spots (at least 300 um from both manual
control grains) are used as independent check points.  At each, a 300 um patch of
the warped SEM image is matched against the optical mosaic; the recovered shift is
the local misregistration.  Patches
whose peak normalized correlation of grain outlines (gradient magnitude) is < 0.3,
or whose peak lies on the search border, are treated as unreliable and not used.
Writes output/cache/registration_results.json.  Read-only.
"""
from __future__ import annotations

import csv
import json
import warnings

import numpy as np
from PIL import Image

from common import (ALIGNED, CACHE, MOSAIC, build_grain_table,
                             glob_escape, parse_align)

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None
PATCH_UM, N_CHECK, MIN_R = 300.0, 60, 0.3


def control_points():
    pts = {}
    import paths
    with open(paths.ALIGNMENT_CSV) as f:
        for i, row in enumerate(csv.reader(f)):
            if i and row and row[0].strip():
                pts.setdefault(row[0].strip(), []).append((float(row[3]), float(row[4])))
    return pts


def grad(a, s):
    from scipy import ndimage
    a = ndimage.gaussian_filter(a, s)
    return np.hypot(ndimage.sobel(a, 0), ndimage.sobel(a, 1))


def ncc_map(a, b):
    """Normalized cross-correlation of template a over every position in b (b = a's
    window padded on each side); returns the correlation map ('valid' positions)."""
    from scipy.signal import fftconvolve
    a = (a - a.mean()) / (a.std() + 1e-9)
    n = a.size
    num = fftconvolve(b, a[::-1, ::-1], mode="valid")
    s1 = fftconvolve(b, np.ones_like(a), mode="valid")
    s2 = fftconvolve(b * b, np.ones_like(a), mode="valid")
    return num / (np.sqrt(np.maximum(s2 - s1 * s1 / n, 1e-9)) * np.sqrt(n))


def peak(c, maxs):
    """(peak NCC, dy, dx, on_border) of the central (2 maxs + 1)^2 part of map c."""
    m = (c.shape[0] - 1) // 2
    sub = c[m - maxs:m + maxs + 1, m - maxs:m + maxs + 1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return float(sub.max()), iy - maxs, ix - maxs, bool(max(abs(iy - maxs), abs(ix - maxs)) >= maxs)


def classify(c, on_border):
    if c < MIN_R:
        return "low_correlation"
    return "peak_at_search_limit" if on_border else "reliable"


def summary(mag):
    mag = np.asarray(mag)
    if not len(mag):
        return dict(n=0, median_um=None, p90_um=None, pct_below_38um=None)
    return dict(n=int(len(mag)), median_um=round(float(np.median(mag)), 1),
                p90_um=round(float(np.percentile(mag, 90)), 1),
                pct_below_38um=round(float(100 * (mag < 0.18 * 210).mean()), 1))


def main():
    """Edge-based check: gradient-magnitude images of the warped SEM and of the
    optical mosaic are matched by normalized cross-correlation in a 300 um window
    centred on each check spot, over shifts of up to +-60 um (the reported test) and,
    as a sensitivity check, +-120 um.  Raw intensities cannot be compared across the
    two modalities, but grain outlines can."""
    r = build_grain_table()
    cps = control_points()
    rng = np.random.default_rng(0)
    out, pooled, pooled_wide, points = {}, [], [], []
    for mount in sorted(set(r["mount"])):
        cx, cy, sw, sh = parse_align(MOSAIC / f"{mount}.Align")
        sem = Image.open(next(ALIGNED.glob(f"{glob_escape(mount)}.tif*"))).convert("L")
        W, H = sem.size
        mos = Image.open(MOSAIC / f"{mount}.bmp").convert("L")
        d = W / mos.size[0]
        cp = np.array(cps[mount]) * d
        if mos.size != sem.size:
            mos = mos.resize(sem.size, Image.BOX)
        S, M = np.asarray(sem, float), np.asarray(mos, float)
        upp = sw / W
        half, maxs, sig = int(round(PATCH_UM / 2 / upp)), int(round(60 / upp)), max(1.0, 2 / upp)
        wide = 2 * maxs
        Mp = np.pad(M, wide, mode="edge")          # room for the +-120 um search
        sel = np.where((r["mount"] == mount) & ~r["standard"].astype(bool))[0]
        px = (r["stage_x"][sel] - (cx - sw / 2)) / upp
        py = (r["stage_y"][sel] - (cy - sh / 2)) / upp
        far = np.min(np.hypot(px[:, None] - cp[:, 0], py[:, None] - cp[:, 1]), 1) * upp > 300
        m = half + maxs
        inside = (px > m) & (py > m) & (px < W - m) & (py < H - m)
        cand = np.where(far & inside)[0]
        cand = rng.choice(cand, min(N_CHECK, len(cand)), replace=False)
        sh_, mag_w, reasons, nccs = [], [], [], []
        for j in cand:
            x, y = int(round(px[j])), int(round(py[j]))
            a = grad(S[y - half:y + half, x - half:x + half], sig)
            b = grad(Mp[y - half:y + half + 2 * wide, x - half:x + half + 2 * wide], sig)
            cmap = ncc_map(a, b)
            c, dy, dx, border = peak(cmap, maxs)
            cw, dyw, dxw, borderw = peak(cmap, wide)
            why = classify(c, border)
            why_w = classify(cw, borderw)
            reasons.append(why); nccs.append(c)
            if why == "reliable":
                sh_.append((dx * upp, dy * upp))
            if why_w == "reliable":
                mag_w.append(float(np.hypot(dxw, dyw) * upp))
            points.append(dict(mount=mount, spot=str(r["spot"][sel][j]), ncc=round(c, 3),
                               dx_um=round(dx * upp, 1), dy_um=round(dy * upp, 1), reason=why,
                               ncc_wide=round(cw, 3), dx_wide_um=round(dxw * upp, 1),
                               dy_wide_um=round(dyw * upp, 1), reason_wide=why_w))
        s = np.array(sh_).reshape(-1, 2)
        mag = np.hypot(s[:, 0], s[:, 1])
        pooled += mag.tolist(); pooled_wide += mag_w
        out[mount] = dict(region=str(r["region"][r["mount"] == mount][0]), um_per_px=round(upp, 3),
                          n_checked=int(len(cand)), n_reliable=int(len(s)),
                          n_low_correlation=reasons.count("low_correlation"),
                          n_peak_at_limit=reasons.count("peak_at_search_limit"),
                          median_ncc=round(float(np.median(nccs)), 2) if nccs else None,
                          median_um=round(float(np.median(mag)), 1) if len(s) else None,
                          p90_um=round(float(np.percentile(mag, 90)), 1) if len(s) else None,
                          mean_vector_um=[round(float(v), 1) for v in s.mean(0)] if len(s) else None,
                          wide=summary(mag_w))
        print(f"  {mount:32s} {out[mount]}", flush=True)
    out["_pooled"] = summary(pooled)
    out["_pooled_wide"] = summary(pooled_wide)
    out["_pooled"]["n_checked"] = len(points)
    out["_pooled"]["n_mounts"] = len([k for k in out if not k.startswith("_")])
    print(out["_pooled"], out["_pooled_wide"])
    (CACHE / "registration_results.json").write_text(json.dumps(out, indent=2))
    (CACHE / "registration_points.json").write_text(json.dumps(points, indent=1))


if __name__ == "__main__":
    main()
