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


def ncc_search(a, b, maxs):
    """Normalized cross-correlation of template a over b (b = a's window padded by
    maxs px on each side).  Returns (peak NCC, dy, dx) of b relative to a."""
    from scipy.signal import fftconvolve
    a = (a - a.mean()) / (a.std() + 1e-9)
    n = a.size
    num = fftconvolve(b, a[::-1, ::-1], mode="valid")
    s1 = fftconvolve(b, np.ones_like(a), mode="valid")
    s2 = fftconvolve(b * b, np.ones_like(a), mode="valid")
    c = num / (np.sqrt(np.maximum(s2 - s1 * s1 / n, 1e-9)) * np.sqrt(n))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    return float(c.max()), iy - maxs, ix - maxs


def main():
    """Edge-based check: gradient-magnitude images of the warped SEM and of the
    optical mosaic are matched by normalized cross-correlation (search +-60 um)
    in a 300 um window centred on each check spot.  Raw intensities cannot be
    compared across the two modalities, but grain outlines can."""
    r = build_grain_table()
    cps = control_points()
    rng = np.random.default_rng(0)
    out, pooled = {}, []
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
        sel = np.where((r["mount"] == mount) & ~r["standard"].astype(bool))[0]
        px = (r["stage_x"][sel] - (cx - sw / 2)) / upp
        py = (r["stage_y"][sel] - (cy - sh / 2)) / upp
        far = np.min(np.hypot(px[:, None] - cp[:, 0], py[:, None] - cp[:, 1]), 1) * upp > 300
        m = half + maxs
        inside = (px > m) & (py > m) & (px < W - m) & (py < H - m)
        cand = np.where(far & inside)[0]
        cand = rng.choice(cand, min(N_CHECK, len(cand)), replace=False)
        sh_ = []
        for j in cand:
            x, y = int(round(px[j])), int(round(py[j]))
            a = grad(S[y - half:y + half, x - half:x + half], sig)
            b = grad(M[y - m:y + m, x - m:x + m], sig)
            c, dy, dx = ncc_search(a, b, maxs)
            if c >= MIN_R and max(abs(dy), abs(dx)) < maxs:
                sh_.append((dx * upp, dy * upp))
        s = np.array(sh_).reshape(-1, 2)
        mag = np.hypot(s[:, 0], s[:, 1])
        pooled += mag.tolist()
        out[mount] = dict(region=str(r["region"][r["mount"] == mount][0]), um_per_px=round(upp, 3),
                          n_checked=int(len(cand)), n_reliable=int(len(s)),
                          median_um=round(float(np.median(mag)), 1) if len(s) else None,
                          p90_um=round(float(np.percentile(mag, 90)), 1) if len(s) else None,
                          mean_vector_um=[round(float(v), 1) for v in s.mean(0)] if len(s) else None)
        print(f"  {mount:32s} {out[mount]}", flush=True)
    p = np.array(pooled)
    out["_pooled"] = dict(n=int(len(p)), median_um=round(float(np.median(p)), 1),
                          p90_um=round(float(np.percentile(p, 90)), 1),
                          pct_below_38um=round(float(100 * (p < 0.18 * 210).mean()), 1))
    print(out["_pooled"])
    (CACHE / "registration_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
