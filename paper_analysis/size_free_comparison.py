#!/usr/bin/env python
"""Size-free comparison of image representations (exploratory; GPU).

Grain size dominates every embedding.  This script asks what each representation
captures once size is taken out, in two ways:

  norm   size-normalized input: every isolated grain is cropped to its bounding box and
         rescaled (isotropically) so that its longer side fills 90% of a 224-px frame;
         absolute size is then invisible to the network.
  resid  statistical removal: log grain size (and its square) and mount identity are
         regressed out of the embedding and of every target before fitting.

Representations: DINOv3 ViT-S/16 and DINOv2 ViT-S/14 (self-supervised), DeiT-S/16
(ImageNet-supervised, same architecture and size as DINOv3 ViT-S/16), CLIP ViT-B/16
(language-supervised), ResNet-50 (ImageNet-supervised), and the classical descriptors.

Tests (analysis set unless stated; every cross-validation holds out whole mounts):
  1. size leakage      predict log ESD from the (mount-centred) embedding
  2. texture           predict the six interior-texture features (size and mount removed)
  3. shape             predict five outline-shape descriptors (size and mount removed)
  4. shape twins       nearest neighbours in descriptor space (within a mount): does the
                       embedding distance follow the texture difference?
  5. reference type    FC-1 vs Sri Lanka vs R33 reference zircons, leave-one-mount-out on
                       the 6 mounts that carry all three (size removed)
Uncertainty: mount-cluster bootstrap (1000) of the difference from DINOv3 (for test 4
added after the first run, with its own random stream; the other results are unchanged).
A post-hoc check with crops cut at each mount's native pixel size is in
size_free_followup.py.

    python size_free_comparison.py --embed-only   # GPU: cache the embeddings
    python size_free_comparison.py                # tests -> output/cache/size_free.json
"""
from __future__ import annotations

import json
import re
import sys
import warnings

import numpy as np
from PIL import Image

from common import CACHE, CROPS, HERE, build_grain_table

warnings.filterwarnings("ignore")
sys.path.insert(0, str(HERE))
import cluster_zircons as cz  # noqa: E402

Z1401 = "#7 Z1401 BSE0000_stitch"
OUT = CACHE / "sizefree"
BACKBONES = ["dinov3", "dinov2_s", "deit_s", "clip_b16", "resnet50"]
LABEL = {"dinov3": "DINOv3 ViT-S/16 (SSL)", "dinov2_s": "DINOv2 ViT-S/14 (SSL)",
         "deit_s": "DeiT-S/16 (ImageNet-supervised)", "clip_b16": "CLIP ViT-B/16 (language)",
         "resnet50": "ResNet-50 (ImageNet-supervised)", "desc": "classical descriptors"}
SHAPE_COLS = [2, 3, 4, 5, 6]          # solidity, circularity, aspect, eccentricity, extent
DESC_COLS = [2, 3, 4, 5, 6, 7, 8]     # the descriptors without the two size measures
RNG = np.random.default_rng(0)


# ---------------------------------------------------------------- inputs & embeddings
def fill(im, S=224, frac=0.9):
    a = np.asarray(im)
    ys, xs = np.nonzero(a.any(2))
    if len(xs) == 0:
        return Image.new("RGB", (S, S))
    c = im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    s = frac * S / max(c.size)
    w, h = max(1, round(c.width * s)), max(1, round(c.height * s))
    g = c.resize((w, h), Image.BICUBIC)
    out = Image.new("RGB", (S, S))
    out.paste(g, ((S - w) // 2, (S - h) // 2))
    return out


def embed(imgs, name):
    if name == "dinov3":
        return cz.embed_images(imgs)[0]
    if name != "deit_s":
        from embed_variants import embed_hf
        return embed_hf(imgs, name)
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from transformers import ViTModel
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = ViTModel.from_pretrained("facebook/deit-small-patch16-224",
                                     add_pooling_layer=False).eval().to(dev)
    tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224),
                             transforms.ToTensor(),
                             transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    class DS(Dataset):
        def __len__(self): return len(imgs)
        def __getitem__(self, i): return tf(imgs[i].convert("RGB"))
    feats = []
    with torch.inference_mode():
        for x in DataLoader(DS(), batch_size=128, num_workers=0):   # workers deadlocked here
            feats.append(model(pixel_values=x.to(dev)).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(feats)


def embeddings(r):
    OUT.mkdir(exist_ok=True)
    iso = norm = None
    E = {}
    for b in BACKBONES:
        for mode in ("orig", "norm"):
            f = OUT / f"emb_{b}_{mode}.npz"
            if not f.exists():
                if mode == "orig" and b == "dinov3":
                    emb = r["emb"]
                elif mode == "orig" and (CACHE / f"emb_{b}.npz").exists():
                    emb = np.load(CACHE / f"emb_{b}.npz")["emb"]
                else:
                    if iso is None:
                        print("[iso] isolating grains", flush=True)
                        iso = [cz.isolate_pointed_grain(CROPS / p, dark=False)[0] for p in r["paths"]]
                    if mode == "norm" and norm is None:
                        norm = [fill(im) for im in iso]
                    print(f"[embed] {b} {mode}", flush=True)
                    emb = embed(iso if mode == "orig" else norm, b)
                assert len(emb) == len(r["paths"])
                np.savez(f, emb=emb)
            e = np.load(f)["emb"].astype(float)
            E[b, mode] = e / np.linalg.norm(e, axis=1, keepdims=True)
    if norm is not None:                          # a few examples for checking
        for i in RNG.choice(len(norm), 6, replace=False):
            norm[i].save(OUT / f"example_norm_{i}.png")
    return E


# ---------------------------------------------------------------- helpers
def pca(X, k=50):
    from sklearn.decomposition import PCA
    return PCA(min(k, X.shape[1]), random_state=0).fit_transform(X)


def resid(A, Z):
    from sklearn.linear_model import LinearRegression
    return A - LinearRegression().fit(Z, A).predict(Z)


def oof_ridge(X, Y, groups):
    """Out-of-fold predictions, folds = whole mounts."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    cv = GroupKFold(n_splits=min(5, len(set(groups))))
    return np.column_stack([cross_val_predict(m, X, Y[:, j], cv=cv, groups=groups)
                            for j in range(Y.shape[1])])


def mean_rho(Y, P, idx=None):
    from scipy.stats import spearmanr
    idx = np.arange(len(Y)) if idx is None else idx
    return float(np.mean([spearmanr(Y[idx, j], P[idx, j]).correlation for j in range(Y.shape[1])]))


def boot_diff(score, mounts, ref, other, n=1000, rng=None):
    """Mount-cluster bootstrap of score(ref) - score(other); score(key, idx) -> float."""
    rng = RNG if rng is None else rng
    ms = np.array(sorted(set(mounts)))
    by = {m: np.where(mounts == m)[0] for m in ms}
    d = []
    for _ in range(n):
        idx = np.concatenate([by[m] for m in rng.choice(ms, len(ms))])
        d.append(score(ref, idx) - score(other, idx))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


# ---------------------------------------------------------------- main
def main():
    from scipy.stats import spearmanr
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    r = build_grain_table()
    E = embeddings(r)
    if "--embed-only" in sys.argv:            # embed and test in separate processes:
        return                               # torch workers + sklearn threads can deadlock
    T0 = np.load(CACHE / "texture_measures.npz")["T0"]
    F = r["feats"]
    std = r["standard"].astype(bool)
    ok = np.isfinite(F).all(1) & np.isfinite(T0).all(1)
    A = np.where(~std & (r["mount"] != Z1401) & ok)[0]          # analysis set
    g = r["mount"][A]
    lsz = np.log(F[A, 0])
    Zs = np.column_stack([lsz, lsz ** 2])
    Zm = np.column_stack([Zs, OneHotEncoder().fit_transform(g[:, None]).toarray()])
    oh = OneHotEncoder().fit_transform(g[:, None]).toarray()
    out = dict(n=int(len(A)), n_mounts=int(len(set(g))), labels=LABEL)
    keys = [(b, m) for b in BACKBONES for m in ("orig", "norm")]
    X = {k: pca(E[k][A]) for k in keys}
    X[("desc", "orig")] = StandardScaler().fit_transform(F[A][:, DESC_COLS])

    # 1. size leakage -------------------------------------------------------------
    out["size_leakage_rho"] = {}
    for k in keys:
        p = oof_ridge(resid(X[k], oh), resid(lsz[:, None], oh), g)
        out["size_leakage_rho"]["|".join(k)] = round(float(spearmanr(resid(lsz[:, None], oh)[:, 0], p[:, 0]).correlation), 3)
    print("size leakage", out["size_leakage_rho"], flush=True)

    # 2./3. texture and shape, size and mount removed ----------------------------
    targets = {"texture": resid(T0[A], Zm), "shape": resid(F[A][:, SHAPE_COLS], Zm)}
    allk = keys + [("desc", "orig")]
    for tname, Y in targets.items():
        P = {}
        res = {}
        for k in allk:
            if tname == "shape" and k[0] == "desc":
                continue
            P[k] = oof_ridge(resid(X[k], Zm), Y, g)
            res["|".join(k)] = dict(mean_rho=round(mean_rho(Y, P[k]), 3))
        for mode in ("orig", "norm"):
            ref = ("dinov3", mode)
            for k in P:
                if k != ref and (k[1] == mode or k[0] == "desc"):
                    res["|".join(k)].setdefault("ci_dinov3_minus_this", {})[mode] = boot_diff(
                        lambda kk, idx: mean_rho(Y, P[kk], idx), g, ref, k)
        out[tname] = res
        print(tname, {k: v["mean_rho"] for k, v in res.items()}, flush=True)

    # 4. shape twins within mounts ----------------------------------------------
    from sklearn.neighbors import NearestNeighbors
    D = StandardScaler().fit_transform(F[A])
    Ts = StandardScaler().fit_transform(T0[A])
    j = np.empty(len(A), int)
    for m in set(g):
        s = np.where(g == m)[0]
        _, ind = NearestNeighbors(n_neighbors=2).fit(D[s]).kneighbors(D[s])
        j[s] = s[ind[:, 1]]
    tex_d = np.linalg.norm(Ts - Ts[j], axis=1)
    out["shape_twins_within_mount"] = {}
    dist = {}
    for k in keys:
        Xe = E[k][A]
        dist[k] = d = 1 - (Xe * Xe[j]).sum(1)
        out["shape_twins_within_mount"]["|".join(k)] = round(float(spearmanr(d, tex_d).correlation), 3)
    print("twins", out["shape_twins_within_mount"], flush=True)
    # intervals (added after the first run): own random stream, so that every other
    # number of this script is unchanged
    rng_tw = np.random.default_rng(1)
    tw = lambda k, idx: spearmanr(dist[k][idx], tex_d[idx]).correlation
    out["shape_twins_ci_dinov3_minus_this"] = {
        "|".join(k): boot_diff(tw, g, ("dinov3", k[1]), k, rng=rng_tw)
        for k in keys if k[0] != "dinov3"}

    # 5. reference-zircon type, leave-one-mount-out -----------------------------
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
    preds = {}

    def centred(Xa, idx_all):     # subtract each mount's mean over ALL its grains (unlabelled)
        Xa = Xa.copy()
        for m in set(r["mount"][idx_all]):
            Xa[r["mount"][idx_all] == m] -= Xa[r["mount"][idx_all] == m].mean(0)
        return Xa
    M = np.where(ok & np.isin(r["mount"], full))[0]
    pos = {v: i for i, v in enumerate(M)}
    si = np.array([pos[v] for v in S])
    for k in keys + [("desc", "orig")]:
        if k[0] == "desc":
            Xa = StandardScaler().fit_transform(F[M][:, DESC_COLS])
        else:
            Xa = pca(E[k][M])
        Xs = resid(centred(Xa, M)[si], Zsz)
        preds[k] = cross_val_predict(clf, Xs, ys, cv=LeaveOneGroupOut(), groups=gs)
    ba = lambda k, idx: balanced_accuracy_score(ys[idx], preds[k][idx])
    out["reference_type"]["balanced_accuracy"] = {}
    for k in preds:
        row = dict(bacc=round(ba(k, np.arange(len(S))), 3))
        ref = ("dinov3", k[1] if k[0] != "desc" else "orig")
        if k != ref:
            row["ci_dinov3_minus_this"] = boot_diff(ba, gs, ref, k)
        out["reference_type"]["balanced_accuracy"]["|".join(k)] = row
    print("reference type", {k: v["bacc"] for k, v in out["reference_type"]["balanced_accuracy"].items()})

    (CACHE / "size_free.json").write_text(json.dumps(out, indent=2))
    print(f"[saved] {CACHE / 'size_free.json'}")


if __name__ == "__main__":
    main()
