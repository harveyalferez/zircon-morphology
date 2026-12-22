#!/usr/bin/env python
"""Cluster the extracted zircon crops by morphology using DINOv3 embeddings.

Every grain crop is encoded with a self-supervised DINOv3 ViT (no training, no
labels) and the embeddings are clustered.  Outputs a per-cluster montage, a 3-D
map of all grains coloured by cluster and by sample, a manifest CSV and a summary.

Clustering uses ONLY the pointed grain — the single zircon the laser spot
(marked with the red circle) sits on.  Each crop is segmented to the connected
bright grain at its centre and the neighbouring grains / background are masked
out, so morphology of one grain (not its neighbours) drives the clustering.

The number of clusters is chosen automatically by the silhouette score.

Run with the env that has torch + DINOv3 weights cached, e.g.:

    python cluster_zircons.py               # env from paths.PYTHON_ENV
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import (CROPS_SEM_DIR, CLUSTERS_DIR, REGIONS_CSV,
                   DINOV3_REPO, DINOV3_WEIGHTS)

# A crop is "empty" (no imagery — the spot fell in a black/un-imaged region of
# the SEM stitch) if this fraction of its pixels are near-black.  Such crops
# carry no morphology and are excluded from clustering.
EMPTY_BLACK_THRESH = 16
EMPTY_BLACK_FRAC = 0.90
# After isolating the pointed grain, drop the crop if the grain occupies less
# than this fraction of the frame (the spot fell off any central grain).
MIN_GRAIN_FRAC = 0.02
# Reference-zircon spots (FC-1, Sri Lanka, R33) are recognised by their spot label,
# i.e. the crop file stem ('FC1', 'FC 12', 'SLM', 'R33 (2)', ...), and excluded from
# clustering unless --include-reference is given.
REFERENCE_PATTERN = r"^(FC|SLM|SLF|SL|R33)\s*\d*( \(\d+\))?$"
DINOV3_ARCH = "dinov3_vits16"
PATCH = 16
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def crop_is_empty(path):
    """True if the crop is mostly black (spot fell in an un-imaged SEM area)."""
    g = Image.open(path).convert("L")
    hist = g.histogram()
    total = g.size[0] * g.size[1]
    black = sum(hist[:EMPTY_BLACK_THRESH])
    return black / total >= EMPTY_BLACK_FRAC


def short_sample(name):
    """Compact sample label from the crop folder, e.g.
    '#1 SA2 01 Mar 2026 completeD'          -> '#1 SA2'
    'Clausen-Pompe #2 NubianSS 02March26b'  -> '#2 NubianSS'."""
    s = name.replace("Clausen-Pompe ", "")
    s = re.sub(r'\s+\d{1,2}\s+[A-Za-z]{3,}\.?\s+\d{2,4}.*$', '', s)   # "01 Mar 2026 ..."
    s = re.sub(r'\s*\d{2}[A-Za-z]{3,}\d+.*$', '', s).strip()          # "02March26b" (old)
    return s or name


def load_regions(path):
    """Map crop-folder (sample base) name -> region from regions.csv.

    regions.csv has a 'Sample,Region' header; the Sample column matches the crop
    folder / SEM base names exactly (same key as alignment.csv)."""
    m = {}
    with open(path, newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if i == 0 or not row or not row[0].strip():
                continue
            region = row[1].strip() if len(row) > 1 and row[1].strip() else "Unknown"
            m[row[0].strip()] = region
    return m


# --------------------------------------------------------------------------- #
# Isolate the pointed grain (the zircon under the red circle, at the crop centre)
# --------------------------------------------------------------------------- #
def _otsu(gray_vals):
    hist, _ = np.histogram(gray_vals, bins=256, range=(0, 256))
    total = gray_vals.size
    sum_all = (np.arange(256) * hist).sum()
    sum_b = w_b = 0
    best, thr = 0.0, 128
    for i in range(256):
        w_b += hist[i]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += i * hist[i]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        v = w_b * w_f * (m_b - m_f) ** 2
        if v > best:
            best, thr = v, i
    return thr


def isolate_pointed_grain(path, dark=False):
    """Return (RGB image, grain_area_fraction).

    The image shows only the grain occupying the crop centre (the pointed zircon),
    with neighbouring grains and background masked to black.  The grain chosen is
    the connected component with the most mass inside a central window, so a
    slightly off-centre spot still picks its own grain; if no grain lies in the
    centre the result is (near-)empty and the caller drops it.

    dark=False: SEM (BSE) — grains are BRIGHT on a dark background.
    dark=True:  optical mosaic — grains are DARK on light epoxy (black un-imaged
                margins are excluded).
    """
    from scipy import ndimage
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    R, G, B = arr[..., 0].astype(int), arr[..., 1].astype(int), arr[..., 2].astype(int)
    red = (R > 140) & (G < 90) & (B < 90)          # the drawn ablation circle
    gray = 0.299 * R + 0.587 * G + 0.114 * B

    nonred = gray[~red]
    thr = _otsu((nonred if nonred.size else gray.ravel()).astype(int))
    if dark:
        mask = (gray < thr) & (gray > 16)           # dark grain, excluding black margins
    else:
        mask = gray > thr                            # bright grain
    mask = ndimage.binary_fill_holes(mask)

    h, w = gray.shape
    cy, cx = h // 2, w // 2
    rc = 0.18 * min(h, w)                            # central window radius
    yy, xx = np.ogrid[:h, :w]
    disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= rc ** 2

    # Erode to break thin necks between touching grains, then keep the component
    # with the largest footprint inside the central window.
    er = ndimage.binary_erosion(mask, iterations=2)
    lbl, num = ndimage.label(er)
    if num == 0:
        lbl, num = ndimage.label(mask)
    best_lbl, best_cnt = 0, 0
    for L in np.unique(lbl[disk]):
        if L == 0:
            continue
        cnt = int(((lbl == L) & disk).sum())
        if cnt > best_cnt:
            best_cnt, best_lbl = cnt, L

    if best_lbl == 0 or best_cnt < 5:
        grain = np.zeros(mask.shape, bool)           # no grain in the centre
    else:
        grain = ndimage.binary_dilation(lbl == best_lbl, iterations=3) & mask

    out = np.zeros_like(arr)
    out[grain] = arr[grain]
    return Image.fromarray(out), float(grain.sum()) / (h * w)


# --------------------------------------------------------------------------- #
# DINOv3 embedding
# --------------------------------------------------------------------------- #
def load_dinov3():
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if DINOV3_WEIGHTS.exists() and DINOV3_WEIGHTS.stat().st_size > 0:
        model = torch.hub.load(str(DINOV3_REPO), DINOV3_ARCH, source="local",
                               weights=str(DINOV3_WEIGHTS))
        name = f"{DINOV3_ARCH} (local LVD1689M)"
    else:
        model = torch.hub.load("facebookresearch/dinov3", DINOV3_ARCH)
        name = f"{DINOV3_ARCH} (hub LVD1689M)"
    model.eval().to(dev)
    return model, dev, name


def embed_images(imgs, batch=128, num_workers=None):
    """Embed a list of in-memory PIL RGB images (the isolated grains).

    The GPU forward pass is tiny for ViT-S/16; the real cost is CPU image
    preprocessing, so it is parallelised across workers (a DataLoader) to keep
    the GPU fed, and inference runs in bf16 with TF32 matmuls enabled.
    """
    import os
    from contextlib import nullcontext
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    model, dev, name = load_dinov3()
    use_cuda = dev == "cuda"
    if num_workers is None:
        num_workers = min(8, (os.cpu_count() or 2))
    print(f"[embed] backbone: {name} on {dev} (bf16={use_cuda}, batch={batch}, "
          f"workers={num_workers})")

    size = 224 - (224 % PATCH)
    tf = transforms.Compose([
        transforms.Resize(size), transforms.CenterCrop(size),
        transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])

    class _DS(Dataset):
        def __len__(self): return len(imgs)
        def __getitem__(self, i): return tf(imgs[i].convert("RGB"))

    loader = DataLoader(_DS(), batch_size=batch, shuffle=False,
                        num_workers=num_workers, pin_memory=use_cuda)
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if use_cuda else nullcontext())

    feats, done = [], 0
    with torch.inference_mode():
        for x in loader:
            x = x.to(dev, non_blocking=True)
            with amp:
                out = model.forward_features(x)
                cls = out["x_norm_clstoken"] if isinstance(out, dict) else out[:, 0]
            feats.append(cls.float().cpu().numpy())
            done += len(x)
            print(f"\r[embed] {done}/{len(imgs)}", end="", flush=True)
    print()
    return np.concatenate(feats, 0), name


# --------------------------------------------------------------------------- #
# Clustering
# --------------------------------------------------------------------------- #
def choose_k(X, kmin=2, kmax=10, seed=0):
    """Pick k by best cosine silhouette, capped to what the sample size allows."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    n = X.shape[0]
    kmax = min(kmax, n - 1)
    if kmax < kmin:                       # too few grains to cluster
        km = KMeans(n_clusters=1, n_init=10, random_state=seed).fit(X)
        return 1, km, None
    best = (-1.0, kmin, None)
    for k in range(kmin, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        s = silhouette_score(X, km.labels_, metric="cosine")
        print(f"[cluster] k={k:2d}  silhouette={s:.3f}")
        if s > best[0]:
            best = (s, k, km)
    print(f"[cluster] selected k={best[1]} (silhouette={best[0]:.3f})")
    return best[1], best[2], best[0]


def gaussian_null_silhouette(X, k, n_null=10, seed=0):
    """Cosine silhouettes of k-means (k clusters) on n_null samples of a Gaussian with
    the mean and covariance of X (structureless data), L2-normalised like X.

    The silhouette criterion cannot return k = 1 and gives low but positive values
    even without cluster structure; an observed silhouette that does not exceed
    these null values indicates that the clusters partition continuous variation."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(seed)
    mu, C = X.mean(0), np.cov(X, rowvar=False)
    out = []
    for i in range(n_null):
        G = rng.multivariate_normal(mu, C, size=len(X), method="eigh")
        G /= np.linalg.norm(G, axis=1, keepdims=True) + 1e-12
        lab = KMeans(n_clusters=k, n_init=10, random_state=i).fit(G).labels_
        out.append(float(silhouette_score(G, lab, metric="cosine")))
    return out


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def montage(items, out_path, title, thumb=110, cols=None, pad=3, cap_h=26):
    """items: list of (PIL image, caption).  Caption may contain newlines; each
    line is drawn (centred) below the thumbnail."""
    n = len(items)
    if n == 0:
        return
    cols = cols or min(12, max(1, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(n / cols))
    band = 22
    cell_w = thumb + pad
    cell_h = thumb + cap_h + pad
    W = cols * cell_w + pad
    H = rows * cell_h + pad + band
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    d.text((6, 5), title, fill=(0, 0, 0))
    for i, (im, cap) in enumerate(items):
        # If a crop contains a baked red ring + white halo, repaint it so it
        # can't show up as a second (lighter) mark.
        src = np.asarray(im.convert("RGB")).copy()
        rp = ((src[..., 0].astype(int) > 140) & (src[..., 1].astype(int) < 90)
              & (src[..., 2].astype(int) < 90))
        if rp.any():
            from scipy import ndimage as _ndi
            # widen the red ring to also cover its adjacent white halo (halo width
            # 3 + red 1), then repaint the whole annotation with the grain median.
            rp = _ndi.binary_dilation(rp, iterations=4)
            lum = src.max(-1)
            fill = int(np.median(lum[lum > 30])) if (lum > 30).any() else 180
            src[rp] = fill
        t = Image.fromarray(src); t.thumbnail((thumb, thumb))
        r, c = divmod(i, cols)
        x0 = pad + c * cell_w
        y0 = band + pad + r * cell_h
        px = x0 + (thumb - t.width) // 2
        py = y0 + (thumb - t.height) // 2
        canvas.paste(t, (px, py))
        # Anchor the mark to the grain pixel nearest the grain's centroid (always
        # inside the zircon), since the residual per-grain alignment offset can
        # leave the crop centre on dark background.
        ta = np.asarray(t.convert("L"))
        ys, xs = np.nonzero(ta > 12)
        if xs.size:
            gcx, gcy = xs.mean(), ys.mean()
            j = int(np.argmin((xs - gcx) ** 2 + (ys - gcy) ** 2))
            mcx, mcy = px + int(xs[j]), py + int(ys[j])
        else:
            mcx, mcy = x0 + thumb // 2, y0 + thumb // 2
        d.ellipse([mcx - 4, mcy - 4, mcx + 4, mcy + 4], outline=(255, 0, 0), width=1)
        for li, line in enumerate(str(cap).split("\n")):
            try:
                tw = d.textlength(line)
            except Exception:
                tw = len(line) * 6
            d.text((x0 + max(0, (thumb - tw) // 2), y0 + thumb + 1 + li * 11),
                   line, fill=(0, 0, 0))
    canvas.save(out_path)


def three_d_map(X, seed=0):
    """PCA then t-SNE-3 for a 3-D layout."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    n_comp = min(50, X.shape[1], X.shape[0] - 1)
    Xp = PCA(n_components=n_comp, random_state=seed).fit_transform(X)
    perp = max(2, min(30, (X.shape[0] - 1) // 3))
    return TSNE(n_components=3, perplexity=perp, init="pca",
               random_state=seed).fit_transform(Xp)


def scatter3d(coords, labels, names, out_path, title, legend_title):
    """3-D scatter of the morphology map: grains coloured by cluster, with depth shading."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    uniq = sorted(set(labels))
    cmap = plt.get_cmap("tab20" if len(uniq) > 10 else "tab10")
    for j, u in enumerate(uniq):
        m = [i for i, v in enumerate(labels) if v == u]
        ax.scatter(coords[m, 0], coords[m, 1], coords[m, 2], s=16,
                   color=cmap(j % cmap.N), depthshade=True,
                   label=str(names[u] if isinstance(names, dict) else u),
                   edgecolor="k", linewidth=0.15, alpha=0.85)
    ax.set_title(title, fontsize=13)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.view_init(elev=18, azim=-60)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_edgecolor("0.85"); pane.pane.set_alpha(0.06)
    ax.grid(True, color="0.9", linewidth=0.4)
    ax.legend(title=legend_title, fontsize=7, markerscale=1.4,
              loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def cluster_and_report(out_dir, paths, X, imgs, caps, in_dir, backbone, args,
                       samples=None, make_sample_map=False, tag=""):
    """Cluster embeddings X (rows aligned with paths/imgs/caps) and write the
    manifest, per-cluster montages (isolated grains, captioned with the sample),
    t-SNE map(s) and summary into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(paths)
    pre = f"[{tag}] " if tag else ""

    if args.k > 0 and n > args.k:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        km = KMeans(n_clusters=args.k, n_init=10, random_state=args.seed).fit(X)
        k = args.k
        sil = float(silhouette_score(X, km.labels_, metric="cosine"))
        print(f"{pre}k={k} (fixed)  silhouette={sil:.3f}")
    else:
        k, km, sil = choose_k(X, seed=args.seed)
    labels = km.labels_

    null = None
    if getattr(args, "null_samples", 0) and k >= 2 and n >= 20 and sil is not None:
        null = gaussian_null_silhouette(X, k, args.null_samples, args.seed)
        above = sil > max(null)
        print(f"{pre}silhouette {sil:.3f}; Gaussian null (no clusters) "
              f"mean {np.mean(null):.3f}, max {max(null):.3f}")
        if not above:
            print(f"{pre}[warn] the silhouette does not exceed that of structureless "
                  f"Gaussian data: the {k} clusters partition continuous variation "
                  f"rather than separate distinct groups")

    with open(out_dir / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "spot", "data_folder", "filename", "cluster"])
        for i, p in enumerate(paths):
            w.writerow([short_sample(p.parent.name), p.stem, p.parent.name,
                        str(p.relative_to(in_dir)), int(labels[i])])

    for c in range(k):
        idx = np.where(labels == c)[0]
        cen = X[idx].mean(0)
        order = idx[np.argsort(-(X[idx] @ cen))]      # most central first
        items = [(imgs[i], caps[i]) for i in order[:args.montage_max]]
        montage(items, out_dir / f"cluster_{c:02d}_n{len(idx)}.png",
                title=f"{tag + ' — ' if tag else ''}Cluster {c}  "
                      f"(n={len(idx)}, showing {len(items)})")

    if n >= 10:
        coords3 = three_d_map(X, seed=args.seed)
        scatter3d(coords3, list(labels), {c: f"cluster {c}" for c in range(k)},
                  out_dir / "map_by_cluster.png",
                  f"{tag + ': ' if tag else ''}morphology map — 3-D (DINOv3 → t-SNE), k={k}",
                  "cluster")
        if make_sample_map and samples is not None:
            gs = [short_sample(s) for s in samples]
            sid = {s: i for i, s in enumerate(sorted(set(gs)))}
            scatter3d(coords3, [sid[g] for g in gs], {i: s for s, i in sid.items()},
                      out_dir / "map_by_sample.png", "Same map — 3-D, coloured by sample", "sample")

    summary = {
        "backbone": backbone,
        "k_selection": "silhouette",
        "n_crops_clustered": n,
        "k": int(k),
        "silhouette_cosine": sil,
        "cluster_sizes": {int(c): int((labels == c).sum()) for c in range(k)},
    }
    if null is not None:
        summary["silhouette_gaussian_null_mean"] = float(np.mean(null))
        summary["silhouette_gaussian_null_max"] = float(max(null))
        summary["silhouette_above_gaussian_null"] = bool(sil > max(null))
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"{pre}k={k}, sizes " +
          ", ".join(f"{c}:{int((labels==c).sum())}" for c in range(k)))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(CROPS_SEM_DIR),
                    help="folder of <sample>/<grain>.png crops")
    ap.add_argument("--output", default=str(CLUSTERS_DIR))
    ap.add_argument("--modality", choices=["sem", "optical"], default="sem",
                    help="sem = bright grains (BSE); optical = dark grains on light epoxy")
    ap.add_argument("--k", type=int, default=0, help="number of clusters (0 = auto by silhouette)")
    ap.add_argument("--per-sample", action="store_true",
                    help="cluster each sample separately instead of all grains together")
    ap.add_argument("--per-region", action="store_true",
                    help="cluster each region separately (region per sample from regions.csv)")
    ap.add_argument("--regions", default=str(REGIONS_CSV),
                    help="CSV mapping Sample -> Region (used by --per-region)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=None,
                    help="DataLoader workers for image preprocessing (default: min(8, cpus))")
    ap.add_argument("--montage-max", type=int, default=60,
                    help="max representative grains shown per cluster montage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-reference", action="store_true",
                    help="also cluster reference-zircon spots (FC-1, Sri Lanka, R33; "
                         "recognised by --reference-pattern); excluded by default")
    ap.add_argument("--reference-pattern", default=REFERENCE_PATTERN,
                    help="regular expression (case-insensitive) on the spot label that "
                         "identifies reference-zircon spots")
    ap.add_argument("--null-samples", type=int, default=10,
                    help="Gaussian-null samples for the silhouette check (0 = off)")
    args = ap.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_paths = sorted(in_dir.glob("*/*.png"))
    if not all_paths:
        raise SystemExit(f"No crops found under {in_dir}")

    # Stage 1: drop empty/black crops (spots that fell in un-imaged SEM regions).
    survivors, excluded = [], []          # excluded: (path, reason)
    for p in all_paths:
        if crop_is_empty(p):
            excluded.append((p, "empty_black"))
        else:
            survivors.append(p)

    # Stage 2: isolate the pointed grain; drop crops with no central grain.
    dark = args.modality == "optical"
    print(f"[isolate] segmenting the pointed grain in {len(survivors)} crops "
          f"({args.modality}) ...")
    paths, imgs = [], []
    for i, p in enumerate(survivors):
        img, frac = isolate_pointed_grain(p, dark=dark)
        if frac < MIN_GRAIN_FRAC:
            excluded.append((p, "no_central_grain"))
        else:
            paths.append(p); imgs.append(img)
        if (i + 1) % 200 == 0 or i + 1 == len(survivors):
            print(f"\r[isolate] {i+1}/{len(survivors)}", end="", flush=True)
    print()

    samples = [p.parent.name for p in paths]
    # caption = data-folder sample + the marked-spot name (crop file name)
    caps = [f"{short_sample(p.parent.name)}\n{p.stem}" for p in paths]
    sample_ids = sorted(set(samples))
    print(f"[data] {len(paths)} pointed grains across {len(sample_ids)} "
          f"samples (of {len(all_paths)} crops)")

    # Embedding cache: keyed by the (deterministic) list of surviving crops, so
    # a repeat run (e.g. --per-sample, or re-running) reuses the embeddings and
    # skips both the model load and the forward pass.
    import hashlib
    key = hashlib.md5("\n".join(str(p.relative_to(in_dir)) for p in paths).encode()).hexdigest()
    cache = in_dir / ".embed_cache.npz"
    emb = backbone = None
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if str(z["key"]) == key and z["emb"].shape[0] == len(paths):
            emb, backbone = z["emb"], str(z["backbone"])
            print(f"[embed] loaded {emb.shape[0]} cached embeddings ({backbone})")
    if emb is None:
        emb, backbone = embed_images(imgs, batch=args.batch, num_workers=args.workers)
        np.savez(cache, key=key, emb=emb, backbone=backbone)
    # L2-normalize so KMeans behaves like cosine clustering of DINO features
    Xn = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    # Reference zircons: embedded (and cached) with every grain, but not clustered
    # unless --include-reference.
    if not args.include_reference:
        ref_rx = re.compile(args.reference_pattern, re.IGNORECASE)
        is_ref = np.array([bool(ref_rx.match(p.stem.strip())) for p in paths])
        if is_ref.any():
            excluded += [(p, "reference_zircon") for p, r in zip(paths, is_ref) if r]
            keep = np.where(~is_ref)[0]
            paths = [paths[i] for i in keep]; imgs = [imgs[i] for i in keep]
            caps = [caps[i] for i in keep]; samples = [samples[i] for i in keep]
            Xn, emb = Xn[keep], emb[keep]
            sample_ids = sorted(set(samples))
            print(f"[data] excluded {int(is_ref.sum())} reference-zircon grains "
                  f"(--include-reference to keep them); {len(paths)} grains clustered")

    if excluded:
        per_sample = {}
        for p, _ in excluded:
            per_sample[p.parent.name] = per_sample.get(p.parent.name, 0) + 1
        with open(out_dir / "excluded_crops.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["sample", "label", "filename", "reason"])
            for p, reason in excluded:
                w.writerow([p.parent.name, p.stem, str(p.relative_to(in_dir)), reason])
        print(f"[data] excluded {len(excluded)} crops (empty, no central grain or reference zircon); per sample:")
        for s in sorted(per_sample):
            print(f"        {per_sample[s]:4d}  {s}")


    # one row per clustered grain, in the order of the crops minus excluded_crops.csv
    np.save(out_dir / "embeddings.npy", emb)

    if not args.per_sample and not args.per_region:
        cluster_and_report(out_dir, paths, Xn, imgs, caps, in_dir, backbone, args,
                           samples=samples, make_sample_map=True)
        print(f"\nOutputs written to: {out_dir}")
        return

    # ---- per-region clustering ----
    if args.per_region:
        print("\n[mode] clustering each region separately")
        regions_map = load_regions(Path(args.regions))
        region_of = [regions_map.get(s, "Unknown") for s in samples]
        missing = sorted(s for s in sample_ids if s not in regions_map)
        if missing:
            print(f"[warn] {len(missing)} sample(s) not in {args.regions} → "
                  f"grouped as 'Unknown': " + ", ".join(missing))
        index = {}
        for r in sorted(set(region_of)):
            idx = [i for i, rr in enumerate(region_of) if rr == r]
            sub_paths = [paths[i] for i in idx]
            sub_imgs = [imgs[i] for i in idx]
            sub_caps = [caps[i] for i in idx]
            sub_X = Xn[idx]
            region_samples = sorted({samples[i] for i in idx})
            region_out = out_dir / r
            print(f"\n=== {r}  ({len(sub_paths)} grains, {len(region_samples)} samples) ===")
            summ = cluster_and_report(region_out, sub_paths, sub_X, sub_imgs, sub_caps,
                                      in_dir, backbone, args, tag=r)
            index[r] = {"n_crops": len(sub_paths), "n_samples": len(region_samples),
                        "samples": region_samples, "k": summ["k"],
                        "silhouette_cosine": summ["silhouette_cosine"],
                        **{k: v for k, v in summ.items() if "gaussian_null" in k},
                        "cluster_sizes": summ["cluster_sizes"],
                        "output": str(region_out.relative_to(out_dir))}
        with open(out_dir / "per_region_index.json", "w") as fh:
            json.dump({"backbone": backbone, "k_selection": "silhouette",
                       "n_excluded": len(excluded), "regions": index}, fh, indent=2)
        print(f"\nPer-region outputs written under: {out_dir}/<region>/")
        return

    # ---- per-sample clustering ----
    print("\n[mode] clustering each sample separately")
    index = {}
    for s in sample_ids:
        idx = [i for i, sm in enumerate(samples) if sm == s]
        sub_paths = [paths[i] for i in idx]
        sub_imgs = [imgs[i] for i in idx]
        sub_caps = [caps[i] for i in idx]
        sub_X = Xn[idx]
        sample_out = out_dir / s
        print(f"\n=== {s}  ({len(sub_paths)} grains) ===")
        summ = cluster_and_report(sample_out, sub_paths, sub_X, sub_imgs, sub_caps,
                                  in_dir, backbone, args, tag=short_sample(s))
        index[s] = {"n_crops": len(sub_paths), "k": summ["k"],
                    "silhouette_cosine": summ["silhouette_cosine"],
                    "cluster_sizes": summ["cluster_sizes"],
                    "output": str(sample_out.relative_to(out_dir))}
    with open(out_dir / "per_sample_index.json", "w") as fh:
        json.dump({"backbone": backbone, "k_selection": "silhouette",
                   "n_excluded": len(excluded), "samples": index}, fh, indent=2)
    print(f"\nPer-sample outputs written under: {out_dir}/<sample>/")


if __name__ == "__main__":
    main()
