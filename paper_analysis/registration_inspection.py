#!/usr/bin/env python
"""Visual registration check of the analysed spots (Supplementary Section S9).

For a random sample of spots of every mount, the BSE crop the tool analyses (cut
from the native BSE image through the two-point similarity transform) is shown
next to the reflected-light optical-mosaic crop of the same 210 um window, which
is cut directly at the spot's stage coordinate and therefore does not depend on
the registration.  The outline of the grain isolated in the BSE crop is drawn on
both (red); the outline that the tool's optical isolation mode finds on the
optical crop is drawn in yellow.  If the registration is correct, the red outline
falls on the same grain in the optical crop.

Modes:
  (default)      write one sheet per mount: N_KEPT random analysed (retained,
                 unknown-grain) spots and, where the 2% frame-fraction filter
                 removed crops, up to N_REMOVED random removed unknown-grain crops.
                 Also writes registration_inspection_template.csv (one row per
                 panel) to be filled in with the visual verdicts.
  --summarize    read registration_inspection.csv (the filled-in template) and
                 write cache/registration_inspection.json.

Read-only with respect to the tool.  Outputs under OUT/figures/regcheck/ and
OUT/cache/.
"""
from __future__ import annotations

import csv
from pathlib import Path
import json
import sys
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import (CACHE, CROPS, CROPS_OPT, FIGURES, HERE, build_grain_table,
                    is_standard, spot_lookup)

warnings.filterwarnings("ignore")
sys.path.insert(0, str(HERE))
import cluster_zircons as cz  # noqa: E402

N_KEPT, N_REMOVED, TILE, SEED = 24, 12, 230, 1
SHEETS = FIGURES / "regcheck"
TEMPLATE = CACHE / "registration_inspection_template.csv"
FILLED = CACHE / "registration_inspection.csv"
# verdicts recorded for the paper (copied here so that --summarize reproduces them)
VERDICTS = Path(__file__).resolve().parent / "registration_inspection_verdicts.csv"


def outline(mask):
    from scipy import ndimage
    return mask & ~ndimage.binary_erosion(mask, iterations=1)


def to_tile(path, mask_bse, dark):
    """RGB tile (TILE x TILE) of the crop with the BSE outline (red) and, for the
    optical crop, the optical isolation outline (yellow)."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im.resize((TILE, TILE), Image.BICUBIC)).copy()
    mb = np.asarray(Image.fromarray(mask_bse.astype(np.uint8) * 255)
                    .resize((TILE, TILE), Image.NEAREST)) > 0
    if dark:
        iso, _ = cz.isolate_pointed_grain(path, dark=True)
        mo = np.asarray(iso).any(2)
        mo = np.asarray(Image.fromarray(mo.astype(np.uint8) * 255)
                        .resize((TILE, TILE), Image.NEAREST)) > 0
        from scipy import ndimage
        arr[ndimage.binary_dilation(outline(mo))] = (255, 220, 0)
    from scipy import ndimage
    arr[ndimage.binary_dilation(outline(mb))] = (255, 30, 30)
    c = TILE // 2
    arr[c - 6:c + 7, c] = (0, 255, 255)
    arr[c, c - 6:c + 7] = (0, 255, 255)
    return Image.fromarray(arr)


def bse_mask(path):
    iso, frac = cz.isolate_pointed_grain(path, dark=False)
    return np.asarray(iso).any(2), frac


def sheet(items, title, out):
    cols = 4
    rows = int(np.ceil(len(items) / cols))
    W, H = cols * (2 * TILE + 24), rows * (TILE + 22) + 30
    S = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(S)
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        f = ImageFont.load_default()
    d.text((6, 6), title, fill="black", font=f)
    for k, (pid, spot, a, b) in enumerate(items):
        x0 = (k % cols) * (2 * TILE + 24) + 6
        y0 = (k // cols) * (TILE + 22) + 30
        S.paste(a, (x0, y0)); S.paste(b, (x0 + TILE + 4, y0))
        d.text((x0, y0 + TILE + 2), f"[{pid}] {spot}", fill="black", font=f)
    S.save(out)


def make_sheets():
    SHEETS.mkdir(parents=True, exist_ok=True)
    r = build_grain_table()
    lut = spot_lookup()
    rng = np.random.default_rng(SEED)
    rows = []
    removed = {}
    for m, s, why, *_ in r["excluded"]:
        if why == "no_central_grain" and not is_standard(lut[(m, s)]["name"]):
            removed.setdefault(m, []).append(s)
    for mount in sorted(set(r["mount"])):
        keep = np.where((r["mount"] == mount) & ~r["standard"].astype(bool))[0]
        pick = rng.choice(keep, min(N_KEPT, len(keep)), replace=False)
        rem = removed.get(mount, [])
        rpick = list(rng.choice(rem, min(N_REMOVED, len(rem)), replace=False)) if rem else []
        items = []
        for kind, spots in (("kept", [r["spot"][i] for i in pick]), ("removed", rpick)):
            for s in spots:
                pb, po = CROPS / mount / f"{s}.png", CROPS_OPT / mount / f"{s}.png"
                if not po.exists():
                    continue
                mb, _ = bse_mask(pb)
                pid = f"{'K' if kind == 'kept' else 'R'}{len(items) + 1:02d}"
                items.append((pid, s, to_tile(pb, mb, False), to_tile(po, mb, True)))
                rows.append(dict(mount=mount, region=str(r["region"][r["mount"] == mount][0]),
                                 panel=pid, spot=s, kind=kind, verdict=""))
        safe = mount.replace("#", "").replace(" ", "_")
        sheet(items, f"{mount}: left BSE crop (tool), right optical mosaic, same 210 um window; "
                     f"red = BSE grain outline, yellow = optical isolation; K = analysed, "
                     f"R = removed by 2% filter", SHEETS / f"{safe}.png")
        print(f"  {mount}: {sum(1 for x in rows if x['mount'] == mount)} panels", flush=True)
    with open(TEMPLATE, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"template: {TEMPLATE}")


def summarize():
    """Verdicts: same = the BSE and optical crops show the same grains in the same
    place and the BSE outline lies on the grain under the spot; merged = as same,
    but the BSE outline also takes in a touching neighbour (segmentation, not
    registration); offset = same grain but outline visibly displaced (< grain
    size); different = the BSE outline lies on another grain or on epoxy; unclear."""
    rows = list(csv.DictReader(open(FILLED if FILLED.exists() else VERDICTS)))
    out = {}
    for m in sorted({x["mount"] for x in rows}):
        out[m] = {}
        for kind in ("kept", "removed"):
            v = [x["verdict"] for x in rows if x["mount"] == m and x["kind"] == kind]
            if v:
                out[m][kind] = {k: v.count(k) for k in ("same", "merged", "offset", "different", "unclear")}
                out[m][kind]["n"] = len(v)
                out[m]["region"] = next(x["region"] for x in rows if x["mount"] == m)
    tot = {}
    for kind in ("kept", "removed"):
        tot[kind] = {k: sum(v.get(kind, {}).get(k, 0) for v in out.values())
                     for k in ("n", "same", "merged", "offset", "different", "unclear")}
    out["_total"] = tot
    out["_n_per_mount"] = N_KEPT
    (CACHE / "registration_inspection.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(tot, indent=2))


if __name__ == "__main__":
    summarize() if "--summarize" in sys.argv else make_sheets()
