#!/usr/bin/env python
"""Interior-texture features of an isolated grain (Supplementary Section S4).

TEX lists the six features and NAME their display names; texture_feats(gray, mask)
computes them from a crop's gray levels inside the grain mask.
"""
from __future__ import annotations

import numpy as np

SHAPE = ["esd_um", "area_um2", "solidity", "circularity", "aspect",
         "eccentricity", "extent", "brightness", "frac"]
TEX = ["glcm_contrast", "glcm_homogeneity", "glcm_correlation",
       "grad_energy", "lbp_entropy", "interior_cv"]
ALLF = SHAPE + TEX
NAME = {"esd_um": "grain size", "area_um2": "area", "solidity": "solidity",
        "circularity": "circularity", "aspect": "aspect ratio",
        "eccentricity": "eccentricity", "extent": "extent",
        "brightness": "mean brightness", "frac": "frame fraction",
        "glcm_contrast": "GLCM contrast", "glcm_homogeneity": "GLCM homogeneity",
        "glcm_correlation": "GLCM correlation", "grad_energy": "gradient energy",
        "lbp_entropy": "LBP entropy", "interior_cv": "interior CV"}



def texture_feats(gray, mask):
    from scipy import ndimage
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    er = ndimage.binary_erosion(mask, iterations=3)
    if er.sum() < 40:
        er = mask
    inside = gray[er]
    if inside.size < 40:
        return None
    mu = inside.mean() + 1e-6
    out = dict(interior_cv=float(inside.std() / mu),
               grad_energy=float(np.hypot(ndimage.sobel(gray / mu, axis=1),
                                          ndimage.sobel(gray / mu, axis=0))[er].mean()),
               glcm_contrast=np.nan, glcm_homogeneity=np.nan, glcm_correlation=np.nan)
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    h, _ = np.histogram(lbp[er], bins=np.arange(11), density=True)
    h = h[h > 0]
    out["lbp_entropy"] = float(-(h * np.log2(h)).sum())
    dt = ndimage.distance_transform_edt(mask)
    cy, cx = np.unravel_index(np.argmax(dt), dt.shape)
    half = int(dt.max() / 1.42)
    if half >= 6:
        patch = gray[cy - half:cy + half, cx - half:cx + half].astype(float)
        if patch.size >= 144:
            q = np.quantile(patch, np.linspace(0, 1, 9)[1:-1])
            lv = np.digitize(patch, q).astype(np.uint8)          # 0..7, rank-based
            g = graycomatrix(lv, distances=[1], levels=8, symmetric=True, normed=True,
                             angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4])
            out["glcm_contrast"] = float(graycoprops(g, "contrast").mean())
            out["glcm_homogeneity"] = float(graycoprops(g, "homogeneity").mean())
            out["glcm_correlation"] = float(np.nan_to_num(graycoprops(g, "correlation")).mean())
    return out
