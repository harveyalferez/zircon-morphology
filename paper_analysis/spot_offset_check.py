#!/usr/bin/env python
"""Offset between the laser-spot coordinates and the images (Supplementary S9).

Independent check of the spot offsets that align_by_points.py estimates and
extract_zircon_images.py applies: evaluated on the recorded positions (before) and on
the corrected positions (after; the residual offset should be ~0).

Analysts place spots on grains, so with a correct spot-to-image mapping almost every
unknown-grain spot should fall on a grain (any mineral) in the BSE image, not on
epoxy, which is black in BSE.  For every mount, a 300 um BSE window is cut around
each unknown-grain spot (the tool's mapping: stage -> mosaic px via the .Align,
-> raw BSE px via the inverse two-point transform; 2.5 um/px), grains are
separated from epoxy by a fixed gray-level threshold, and the mean depth of the
spots inside grains (distance to the nearest epoxy pixel, capped at CAP um) is
evaluated for every whole-mount shift of the spot positions up to +-MAXS um.  The
shift that maximises it is the mount's spot offset.

Reported per mount: fraction of spots on a grain without shift and at the
estimated offset, the grain coverage of the windows (chance level), the offset
and its 95% bootstrap interval (resampling spots), and a null in which the spots
are given the window of another, randomly chosen spot of the same mount position
shifted by a random vector (best on-grain fraction over all shifts; 20 draws).
Writes cache/spot_offset.json.  Read-only.
"""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
from PIL import Image

from common import (ALIGNED, CACHE, HERE, MOSAIC, SCANCSV, SEM, glob_escape, is_standard,
                    load_regions, parse_align, parse_scancsv)

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None
UPP, HALF_UM, MAXS_UM, CAP_UM, THR = 2.5, 150.0, 90.0, 10.0, 24


def windows(base, offset=False):
    """BSE windows (n x N x N, 2.5 um/px) centred on every unknown-grain spot."""
    from scipy import ndimage
    tf = json.loads((ALIGNED / "transforms.json").read_text())[base]
    T = np.array(tf["matrix"])
    cx, cy, sw, sh = parse_align(MOSAIC / f"{base}.Align")
    mw, mh = Image.open(MOSAIC / f"{base}.bmp").size
    ux, uy = sw / mw, sh / mh
    sem = np.asarray(Image.open(next(SEM.glob(f"{glob_escape(base)}.tif*"))).convert("L"),
                     np.float32)
    Tinv = np.linalg.inv(T)
    N = int(round(2 * HALF_UM / UPP))
    off = (np.arange(N * 2) - (N * 2 - 1) / 2) * (UPP / 2)
    spots = [s for s in parse_scancsv(SCANCSV / f"{base}.scancsv", offset=offset)
             if not is_standard(s["name"])]
    W, names = [], []
    for s in spots:
        px = (s["x"] - (cx - sw / 2)) / ux
        py = (s["y"] - (cy - sh / 2)) / uy
        gx, gy = np.meshgrid(px + off / ux, py + off / uy)
        S = Tinv @ np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
        v = ndimage.map_coordinates(sem, [S[1], S[0]], order=1, cval=0.0)
        v = v.reshape(N, 2, N, 2).mean(axis=(1, 3))
        W.append(v); names.append(s["name"])
    return np.array(W), names


def depth_maps(W):
    """Capped depth inside grains (um) and imaged-area flag, per window."""
    from scipy import ndimage
    D, ok = [], []
    for w in W:
        g = ndimage.uniform_filter(w, 3) > THR
        D.append(np.minimum(ndimage.distance_transform_edt(g) * UPP, CAP_UM))
        c = w.shape[0] // 2
        r = int(MAXS_UM / UPP)
        # a spot is usable if the window around it is imaged (not off the BSE mosaic)
        ok.append((w[c - r:c + r + 1, c - r:c + r + 1] > 0).mean() > 0.5 and g.any())
    return np.array(D), np.array(ok)


def shift_scores(D):
    """Mean capped depth and on-grain fraction for every shift (dy, dx) in px."""
    c = D.shape[1] // 2
    r = int(MAXS_UM / UPP)
    sub = D[:, c - r:c + r + 1, c - r:c + r + 1]
    return sub.mean(0), (sub > 0).mean(0), r


def estimate(D):
    from scipy import ndimage
    dep, on, r = shift_scores(D)
    dep = ndimage.uniform_filter(dep, 3)
    iy, ix = np.unravel_index(np.argmax(dep), dep.shape)
    return (ix - r) * UPP, (iy - r) * UPP, float(on[r, r]), float(on[iy, ix])


def main():
    regions = load_regions()
    rng = np.random.default_rng(0)
    out = {}
    for base in sorted(regions):
        Wc, _ = windows(base, offset=True)          # positions as the tool now uses them
        Dc, okc = depth_maps(Wc)
        dxc, dyc, onc, _ = estimate(Dc[okc])
        W, names = windows(base)                    # positions recorded in the spot list
        D, ok = depth_maps(W)
        D = D[ok]
        dx, dy, on0, on1 = estimate(D)
        bs = []
        for _ in range(200):
            dxb, dyb, *_ = estimate(D[rng.integers(0, len(D), len(D))])
            bs.append((dxb, dyb))
        bs = np.array(bs)
        # null: each spot's window is replaced by a random sub-window of the same
        # mount's windows (random spot, random position) -> spots unrelated to grains
        null = []
        c, r = D.shape[1] // 2, int(MAXS_UM / UPP)
        for _ in range(20):
            j = rng.integers(0, len(D), len(D))
            sy = rng.integers(-r, r + 1, len(D)); sx = rng.integers(-r, r + 1, len(D))
            Dn = np.zeros((len(D), 2 * r + 1, 2 * r + 1))
            pad = np.pad(D, ((0, 0), (r, r), (r, r)))
            for k in range(len(D)):
                y0, x0 = c + sy[k], c + sx[k]
                Dn[k] = pad[j[k], y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1][:, :]
            null.append(float((Dn > 0).mean(0).max()))
        cov = float((D > 0).mean())
        out[base] = dict(region=regions[base], n=int(len(D)), coverage=round(cov, 3),
                         on_grain_unshifted=round(on0, 3), on_grain_at_offset=round(on1, 3),
                         offset_um=[dx, dy], offset_len_um=round(float(np.hypot(dx, dy)), 1),
                         offset_ci95_um=[[float(np.percentile(bs[:, 0], 2.5)),
                                          float(np.percentile(bs[:, 0], 97.5))],
                                         [float(np.percentile(bs[:, 1], 2.5)),
                                          float(np.percentile(bs[:, 1], 97.5))]],
                         null_best_on_grain_max=round(max(null), 3),
                         tool_offset_um=list(json.loads((ALIGNED / "transforms.json").read_text())
                                             [base].get("spot_offset_um", [0, 0])),
                         tool_offset_applied=bool(json.loads((ALIGNED / "transforms.json")
                                                  .read_text())[base].get("spot_offset_applied")),
                         corrected_on_grain=round(onc, 3),
                         corrected_residual_offset_um=[dxc, dyc])
        print(f"  {base[:22]:22s} n={len(D):3d} cov={cov:.2f} on0={on0:.2f} "
              f"on@off={on1:.2f} off=({dx:+.1f},{dy:+.1f}) |{np.hypot(dx, dy):.0f}| "
              f"null max={max(null):.2f} | corrected on={onc:.2f} resid=({dxc:+.1f},{dyc:+.1f})",
              flush=True)
    (CACHE / "spot_offset.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
