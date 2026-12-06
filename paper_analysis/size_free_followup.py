#!/usr/bin/env python
"""Follow-up to size_free_comparison.py (exploratory; GPU).

Written AFTER the results of size_free_comparison.py were seen; report as a follow-up,
not as part of the planned test.  It changes nothing in that script or its output.

Adds:
  A. Mount-cluster bootstrap intervals for the shape-twin test (the planned script
     reports point estimates only).
  B. A third input mode, "nat": every grain is cut from its raw BSE image at the mount's
     own native pixel size (1.16-2.50 um/px, through the same two-point similarity
     transform as the tool's native crops), isolated, and rescaled so that its longer
     side fills 90% of a 224-px frame.  "norm" did the same from the 2.5 um/px crops,
     so small grains were enlarged from few pixels.  Native pixel size is constant
     within a mount, so the mount terms already regressed out by every test absorb it.

Re-isolation at the native pixel size is checked against the 2.5 um/px outline used by
the tool (area within 0.8-1.25x and centroid within max(10 um, 0.25 ESD)); grains that
fail fall back to the 2.5 um/px mask, resampled onto the native grid.

    python size_free_followup.py --embed-only   # GPU: native crops and embeddings
    python size_free_followup.py                # tests -> output/cache/size_free_followup.json
"""
from __future__ import annotations

import io
import json
import re
import sys
import time
import warnings

import numpy as np
from PIL import Image

from common import CACHE, CROPS, HERE, MOSAIC, build_grain_table, spot_lookup
from size_free_comparison import (BACKBONES, DESC_COLS, LABEL, OUT, SHAPE_COLS, Z1401,
                                  embed, embeddings, fill, mean_rho, oof_ridge, pca, resid)

warnings.filterwarnings("ignore")
sys.path.insert(0, str(HERE.parent))
import cluster_zircons as cz  # noqa: E402
import extract_zircon_images as ez  # noqa: E402

MODES = ("orig", "norm", "nat")
OVERSAMPLE = 4
NBOOT = 1000


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- native-resolution crops
def _isolate(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    buf.seek(0)
    return cz.isolate_pointed_grain(buf, dark=False)[0]


def _stats(mask, upp):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0.0, np.array([np.nan, np.nan])
    c = (np.array([xs.mean(), ys.mean()]) - (np.array(mask.shape[::-1]) - 1) / 2) * upp
    return float(mask.sum()) * upp * upp, c          # area um^2, centroid offset from spot (um)


def native_inputs(r):
    """Grain-filling 224-px inputs cut at each mount's native SEM pixel size."""
    from scipy import ndimage
    lut = spot_lookup()
    tfm = ez.load_transforms()
    paths = [str(p) for p in r["paths"]]
    n = len(paths)
    imgs = [None] * n
    qc = dict(per_mount={}, fallback=[], native_side_px=np.zeros(n))
    for base in sorted(set(r["mount"])):
        idx = np.where(r["mount"] == base)[0]
        cx, cy, sw, sh = ez.parse_align(str(MOSAIC / f"{base}.Align"))
        mw, mh = Image.open(MOSAIC / f"{base}.bmp").size
        ux, uy = sw / mw, sh / mh
        M = tfm[base]
        upp = ux * float(np.sqrt(abs(np.linalg.det(M[:2, :2]))))
        Tinv = np.linalg.inv(M)
        sem = np.asarray(Image.open(ez.find_raw_sem_for_base(base)).convert("L"), np.float32)
        nfb = 0
        for i in idx:
            stem = paths[i].split("/", 1)[1][:-4]
            spot = lut[(base, stem)]
            window = 2 * ez.SPOT_HALF_MULTIPLE * spot["size"]
            N = int(round(window / upp))
            k = N * OVERSAMPLE
            off = (np.arange(k) - (k - 1) / 2) * (upp / OVERSAMPLE)
            px = (spot["x"] - (cx - sw / 2)) / ux
            py = (spot["y"] - (cy - sh / 2)) / uy
            gx, gy = np.meshgrid(px + off / ux, py + off / uy)
            S = Tinv @ np.stack([gx.ravel(), gy.ravel(), np.ones(gx.size)])
            v = ndimage.map_coordinates(sem, [S[1], S[0]], order=1, cval=0.0).reshape(k, k)
            v = v.reshape(N, OVERSAMPLE, N, OVERSAMPLE).mean(axis=(1, 3))
            crop = Image.fromarray(np.clip(np.rint(v), 0, 255).astype(np.uint8)).convert("RGB")

            iso = np.asarray(_isolate(crop))
            ref = np.asarray(cz.isolate_pointed_grain(CROPS / paths[i], dark=False)[0]).any(2)
            ref_upp = float(r["upp"][i])
            a_ref, c_ref = _stats(ref, ref_upp)
            a_nat, c_nat = _stats(iso.any(2), upp)
            esd = 2 * np.sqrt(a_ref / np.pi)
            ok = (a_ref > 0 and 0.8 <= a_nat / a_ref <= 1.25
                  and np.linalg.norm(c_nat - c_ref) <= max(10.0, 0.25 * esd))
            if not ok:                                   # fall back to the 2.5 um/px outline
                m = np.asarray(Image.fromarray(ref.astype(np.uint8) * 255).resize(
                    (N, N), Image.NEAREST)) > 0
                a = np.asarray(crop).copy()
                a[~m] = 0
                iso = a
                nfb += 1
                qc["fallback"].append(paths[i])
            mask = iso.any(2)
            ys, xs = np.nonzero(mask)
            qc["native_side_px"][i] = (max(np.ptp(xs), np.ptp(ys)) + 1) if len(xs) else 0
            imgs[i] = fill(Image.fromarray(iso))
        qc["per_mount"][base] = dict(native_um_per_px=round(upp, 3), n=int(len(idx)),
                                     fallback=nfb)
        log(f"[nat] {base}: {upp:.2f} um/px, {len(idx)} grains, {nfb} fallbacks")
        del sem
    return imgs, qc


def nat_embeddings(r, E):
    need = [b for b in BACKBONES if not (OUT / f"emb_{b}_nat.npz").exists()]
    if need:
        imgs, qc = native_inputs(r)
        side = qc.pop("native_side_px")
        qc["native_side_px_quantiles"] = {q: float(np.percentile(side, q)) for q in (5, 25, 50, 75, 95)}
        (OUT / "nat_qc.json").write_text(json.dumps(qc, indent=2))
        rng = np.random.default_rng(0)
        small = np.argsort(r["feats"][:, 0])[:200]
        for i in list(rng.choice(len(imgs), 4, replace=False)) + list(rng.choice(small, 4, replace=False)):
            norm = fill(cz.isolate_pointed_grain(CROPS / str(r["paths"][i]), dark=False)[0])
            pair = Image.new("RGB", (448, 224))
            pair.paste(norm, (0, 0)); pair.paste(imgs[i], (224, 0))
            pair.save(OUT / f"example_norm_vs_nat_{i}.png")
        for b in need:
            log(f"[embed] {b} nat")
            emb = embed(imgs, b)
            assert len(emb) == len(r["paths"])
            np.savez(OUT / f"emb_{b}_nat.npz", emb=emb)
    for b in BACKBONES:
        e = np.load(OUT / f"emb_{b}_nat.npz")["emb"].astype(float)
        E[b, "nat"] = e / np.linalg.norm(e, axis=1, keepdims=True)
    return E


# ---------------------------------------------------------------- bootstrap
def boot(stat, mounts, n=NBOOT, seed=0):
    """Mount-cluster bootstrap 95% interval of stat(idx)."""
    rng = np.random.default_rng(seed)
    ms = np.array(sorted(set(mounts)))
    by = {m: np.where(mounts == m)[0] for m in ms}
    d = [stat(np.concatenate([by[m] for m in rng.choice(ms, len(ms))])) for _ in range(n)]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def add_cis(res, score, g, keys):
    """DINOv3 lead within each mode, and nat - norm for each backbone."""
    for k in keys:
        name = "|".join(k)
        if k[0] == "desc":
            res[name]["ci_dinov3_minus_this"] = {
                m: boot(lambda i, m=m: score(("dinov3", m), i) - score(k, i), g) for m in MODES}
            continue
        if k[0] != "dinov3":
            ref = ("dinov3", k[1])
            res[name]["ci_dinov3_minus_this"] = boot(lambda i: score(ref, i) - score(k, i), g)
        if k[1] == "nat":
            res[name]["ci_nat_minus_norm"] = boot(
                lambda i: score(k, i) - score((k[0], "norm"), i), g)
    for b in BACKBONES:                                  # does nat widen DINOv3's lead?
        if b == "dinov3":
            continue
        res[f"{b}|nat"]["ci_lead_change_nat_minus_norm"] = boot(
            lambda i: (score(("dinov3", "nat"), i) - score((b, "nat"), i))
            - (score(("dinov3", "norm"), i) - score((b, "norm"), i)), g)


# ---------------------------------------------------------------- main
def main():
    from scipy.stats import spearmanr
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    r = build_grain_table()
    E = embeddings(r)                                    # orig + norm, cached
    E = nat_embeddings(r, E)
    if "--embed-only" in sys.argv:            # embed and test in separate processes:
        return                               # torch workers + sklearn threads can deadlock
    log("[tests] start")
    T0 = np.load(CACHE / "texture_measures.npz")["T0"]
    F = r["feats"]
    std = r["standard"].astype(bool)
    ok = np.isfinite(F).all(1) & np.isfinite(T0).all(1)
    A = np.where(~std & (r["mount"] != Z1401) & ok)[0]
    g = r["mount"][A]
    lsz = np.log(F[A, 0])
    Zs = np.column_stack([lsz, lsz ** 2])
    oh = OneHotEncoder().fit_transform(g[:, None]).toarray()
    Zm = np.column_stack([Zs, oh])
    out = dict(note="follow-up to size_free.json, run after its results were seen",
               n=int(len(A)), n_mounts=int(len(set(g))), labels=LABEL, modes=list(MODES),
               n_boot=NBOOT)
    qc = OUT / "nat_qc.json"
    if qc.exists():
        q = json.loads(qc.read_text())
        out["nat_qc"] = dict(per_mount=q["per_mount"], n_fallback=len(q["fallback"]),
                             native_side_px_quantiles=q["native_side_px_quantiles"])
    keys = [(b, m) for b in BACKBONES for m in MODES]
    X = {k: pca(E[k][A]) for k in keys}
    X[("desc", "orig")] = StandardScaler().fit_transform(F[A][:, DESC_COLS])

    # 1. size leakage
    ly = resid(lsz[:, None], oh)
    out["size_leakage_rho"] = {}
    for k in keys:
        p = oof_ridge(resid(X[k], oh), ly, g)
        out["size_leakage_rho"]["|".join(k)] = round(float(spearmanr(ly[:, 0], p[:, 0]).correlation), 3)
    log("size leakage", out["size_leakage_rho"])

    # 2./3. texture and shape
    targets = {"texture": resid(T0[A], Zm), "shape": resid(F[A][:, SHAPE_COLS], Zm)}
    for tname, Y in targets.items():
        P, res = {}, {}
        tk = keys + ([("desc", "orig")] if tname == "texture" else [])
        for k in tk:
            P[k] = oof_ridge(resid(X[k], Zm), Y, g)
            res["|".join(k)] = dict(mean_rho=round(mean_rho(Y, P[k]), 3))
        add_cis(res, lambda k, i, Y=Y, P=P: mean_rho(Y, P[k], i), g, tk)
        out[tname] = res
        log(tname, {k: v["mean_rho"] for k, v in res.items()})

    # 4. shape twins within mounts, now with intervals
    from sklearn.neighbors import NearestNeighbors
    D = StandardScaler().fit_transform(F[A])
    Ts = StandardScaler().fit_transform(T0[A])
    j = np.empty(len(A), int)
    for m in set(g):
        s = np.where(g == m)[0]
        _, ind = NearestNeighbors(n_neighbors=2).fit(D[s]).kneighbors(D[s])
        j[s] = s[ind[:, 1]]
    tex_d = np.linalg.norm(Ts - Ts[j], axis=1)
    dist = {k: 1 - (E[k][A] * E[k][A][j]).sum(1) for k in keys}
    tw = lambda k, i: spearmanr(dist[k][i], tex_d[i]).correlation
    res = {"|".join(k): dict(rho=round(float(tw(k, np.arange(len(A)))), 3)) for k in keys}
    add_cis(res, tw, g, keys)
    out["shape_twins_within_mount"] = res
    log("twins", {k: v["rho"] for k, v in res.items()})

    # 5. reference-zircon type, leave-one-mount-out
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    typ = np.array([re.match(r"^(FC|SLM|SLF|SL|R33)", s.strip().upper()).group(1) if st else ""
                    for s, st in zip(r["spot"], std)])
    typ = np.where(np.isin(typ, ["SLM", "SLF"]), "SL", typ)
    full = [m for m in set(r["mount"]) if all((r["mount"][typ == t] == m).sum() >= 10
                                              for t in ("FC", "SL", "R33"))]
    S = np.where(std & ok & np.isin(r["mount"], full))[0]
    gs, ys = r["mount"][S], typ[S]
    ls = np.log(F[S, 0])
    Zsz = np.column_stack([ls, ls ** 2])
    out["reference_type"] = dict(n=int(len(S)), mounts=sorted(full),
                                 counts={t: int((ys == t).sum()) for t in ("FC", "SL", "R33")})
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1,
                                                             class_weight="balanced"))
    Mi = np.where(ok & np.isin(r["mount"], full))[0]
    pos = {v: i for i, v in enumerate(Mi)}
    si = np.array([pos[v] for v in S])

    def centred(Xa):
        Xa = Xa.copy()
        for m in set(r["mount"][Mi]):
            Xa[r["mount"][Mi] == m] -= Xa[r["mount"][Mi] == m].mean(0)
        return Xa
    preds = {}
    rk = keys + [("desc", "orig")]
    for k in rk:
        Xa = (StandardScaler().fit_transform(F[Mi][:, DESC_COLS]) if k[0] == "desc"
              else pca(E[k][Mi]))
        preds[k] = cross_val_predict(clf, resid(centred(Xa)[si], Zsz), ys,
                                     cv=LeaveOneGroupOut(), groups=gs)
    ba = lambda k, i: balanced_accuracy_score(ys[i], preds[k][i])
    res = {"|".join(k): dict(bacc=round(ba(k, np.arange(len(S))), 3)) for k in rk}
    add_cis(res, ba, gs, rk)
    out["reference_type"]["balanced_accuracy"] = res
    log("reference type", {k: v["bacc"] for k, v in res.items()})

    dst = CACHE / "size_free_followup.json"
    dst.write_text(json.dumps(out, indent=2))
    log(f"[saved] {dst}")


if __name__ == "__main__":
    main()
