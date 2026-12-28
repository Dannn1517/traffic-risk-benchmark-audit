"""Single computation source for the objective-population decomposition.

Both ``paper_audit_tables.py`` (report/tables) and ``paper_figures.py`` (Fig.2) import
from here; no other module may hardcode the standard-loss weights (0.5/0.05), the
scaler transforms, or the resulting shares.

Population (identical for both scaler families): the train 60% segment, post-warmup
(672 steps), official top-50 risk mask. The standard loss multiplies each squared
residual by (region_mask / mean(region_mask))**2 = 64 on masked cells and 0 elsewhere;
this common factor cancels in every share computed here.

Weights follow the MG-STNET repository lib/utils.py::mask_loss exactly:

    label <= 0            -> 0.05
    0 < label <= t2       -> 0.2
    t2 < label <= t3      -> 0.25
    label > t3            -> 0.5

with (t2, t3) = (0.04, 0.08) for NYC and (1/17, 2/17) for Chicago, applied to the
NORMALIZED label. The normalized label depends on the backbone's scaler family:

    z-score : (y - mu_train) / sd_train   -> positives collapse to the single 0.5 level
    min-max : y / max_train               -> all three positive levels are populated

Scaler statistics are train-only (mean/std/max over the full train 60% segment,
including the warmup rows the scaler saw at fit time).
"""
import os
import pickle

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA = os.path.join(REPO_ROOT, "data")

# Upstream mask_loss thresholds on the normalized label (lib/utils.py).
THRESHOLDS = {"nyc": (0.04, 0.08), "chicago": (1.0 / 17.0, 2.0 / 17.0)}
FAMILIES = ("z-score", "min-max")
WARMUP = 4 * 7 * 24

_cache = {}


def raw_counts(city):
    """Raw accident counts (all_data channel 0), full series, shape (T, 20, 20)."""
    if (city, "raw") not in _cache:
        with open(os.path.join(DATA, city, "all_data.pkl"), "rb") as f:
            _cache[(city, "raw")] = np.asarray(pickle.load(f)[:, 0], dtype=np.float64)
    return _cache[(city, "raw")]


def official_mask(city):
    if (city, "mask") not in _cache:
        import sys
        upstream = os.path.join(REPO_ROOT, "upstream", "MG-STNET", "MG-STNET")
        if upstream not in sys.path:
            sys.path.insert(0, upstream)
        from lib.dataloader import get_mask
        _cache[(city, "mask")] = get_mask(os.path.join(DATA, city, "risk_mask.pkl"))
    return _cache[(city, "mask")]


def scaler_stats(city):
    """Train-only scaler statistics over the full train 60% segment."""
    if (city, "stats") not in _cache:
        y = raw_counts(city)
        ytr = y[: int(y.shape[0] * 0.6)]
        _cache[(city, "stats")] = {"mu": float(ytr.mean()), "sd": float(ytr.std()),
                                   "ymax": float(ytr.max())}
    return _cache[(city, "stats")]


def normalized_labels(city, family, y):
    st = scaler_stats(city)
    if family == "z-score":
        return (y - st["mu"]) / st["sd"]
    if family == "min-max":
        return y / st["ymax"]
    raise ValueError(family)


def standard_weights(city, family, z):
    """Upstream 4-level ratio_mask applied to normalized labels z (per cell)."""
    t2, t3 = THRESHOLDS[city]
    return np.where(z <= 0, 0.05,
                    np.where(z <= t2, 0.2,
                             np.where(z <= t3, 0.25, 0.5)))


def decomposition(city):
    """Cell counts/shares plus per-family coefficient-mass shares on the shared
    population (train 60%, post-warmup, official top-50 mask)."""
    if (city, "dec") in _cache:
        return _cache[(city, "dec")]
    y = raw_counts(city)
    ytr = y[: int(y.shape[0] * 0.6)][WARMUP:]
    mask = official_mask(city)
    mi = (mask >= 1)[None, :, :]
    mp, mz = mi & (ytr > 0), mi & (ytr == 0)
    up, uz = ~mi & (ytr > 0), ~mi & (ytr == 0)
    n_mp, n_mz, n_up, n_uz = (int(v.sum()) for v in (mp, mz, up, uz))
    total = n_mp + n_mz + n_up + n_uz
    out = {
        "city": city,
        "cells": {"masked_pos": n_mp, "masked_zero": n_mz,
                  "unmasked_pos": n_up, "unmasked_zero": n_uz},
        "cell_shares": {"masked_pos": n_mp / total, "masked_zero": n_mz / total,
                        "unmasked": (n_up + n_uz) / total},
        "families": {},
    }
    for family in FAMILIES:
        z = normalized_labels(city, family, ytr)
        w = standard_weights(city, family, z)
        w_pos, w_zero = w[mp], w[mz]
        levels = {float(v): int((w_pos == v).sum()) for v in np.unique(w_pos)}
        mass_pos = float(w_pos.sum())
        mass_zero = float(w_zero.sum())
        out["families"][family] = {
            "positive_levels": levels,
            "mass_pos": mass_pos, "mass_zero": mass_zero,
            "share_pos": mass_pos / (mass_pos + mass_zero),
            "share_zero": mass_zero / (mass_pos + mass_zero),
        }
    _cache[(city, "dec")] = out
    return out


if __name__ == "__main__":
    for c in ("nyc", "chicago"):
        d = decomposition(c)
        print(c, "cells:", d["cells"])
        for fam in FAMILIES:
            f = d["families"][fam]
            print(f"  {fam}: mass share pos/zero = {f['share_pos']:.1%}/{f['share_zero']:.1%}"
                  f" levels={f['positive_levels']}")
