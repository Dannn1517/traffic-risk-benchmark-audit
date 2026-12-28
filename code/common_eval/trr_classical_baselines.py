"""Historical crash-frequency baselines under the benchmark protocol (TRR adaptation).

Transportation practice screens networks with exposure-based rates and
empirical-Bayes adjustments; as a simplified reference (NOT an SPF/EB substitute) this
generator evaluates four historical crash-frequency baselines --- global mean, per-cell
mean, per-cell x hour-of-day mean, and per-cell x hour-of-week mean, all fit on
train-only data --- under exactly the protocol the NYC/Chicago
benchmarks use (masked RMSE over masked positives, Recall/MAP top-k inside the official
mask, threshold alarm curves, stratified masked-zero FPR), next to the audited deep
models (MG-STNET base and repository-native P5 a=1, seed 2019 npz).

Purpose (TRR framing): give practitioners a reference point for what the masked
protocol rewards, and test whether the protocol separates learned models from the
rate-based screening tools agencies already use.

The released arrays contain explicit hour-of-day and day-of-week one-hot channels.
Baselines use those target-time channels rather than inferring calendar alignment from
the row index.  They are fit on the post-warmup train segment (the population the loss
sees), and validation/test predictions start after each split's 672-hour history warm-up.

Usage:
  python code/common_eval/trr_classical_baselines.py
writes results/audit_trr_classical_baselines.md (single source; do not hand-edit).
"""
import os
import sys

import numpy as np

import objective_decomposition as objdec

REPO_ROOT = objdec.REPO_ROOT
_UPSTREAM = os.path.join(REPO_ROOT, "upstream", "MG-STNET", "MG-STNET")
if _UPSTREAM not in sys.path:
    sys.path.insert(0, _UPSTREAM)
from lib.metrics import mask_evaluation_np  # noqa: E402  (official masked RMSE/Recall/MAP)
RESULTS = os.path.join(REPO_ROOT, "results")
WARMUP = objdec.WARMUP
TAUS = (0.1, 0.5, 1.0)

DEEP_RUNS = [("base", "repro_mgstnet_{city}_seed2019.npz"),
             ("repo-native P5 a=1", "p5mild_{city}_seed2019.npz")]


def _splits(city):
    y = objdec.raw_counts(city)
    tr = y[: int(y.shape[0] * 0.6)][WARMUP:]
    te = y[int(y.shape[0] * 0.8):][WARMUP:]
    return tr, te


def _time_codes(city):
    """Return target-time hour and weekday codes from released one-hot channels."""
    key = (city, "time-codes")
    if key not in objdec._cache:
        import pickle
        with open(os.path.join(objdec.DATA, city, "all_data.pkl"), "rb") as f:
            data = np.asarray(pickle.load(f))
        # Time features are spatially repeated; inspect one grid cell only.
        hour_onehot = np.asarray(data[:, 1:25, 0, 0], dtype=np.float64)
        weekday_onehot = np.asarray(data[:, 25:32, 0, 0], dtype=np.float64)
        if not (np.allclose(hour_onehot.sum(axis=1), 1.0) and
                np.allclose(weekday_onehot.sum(axis=1), 1.0)):
            raise ValueError(f"{city}: released hour/weekday channels are not one-hot")
        hour = hour_onehot.argmax(axis=1)
        weekday = weekday_onehot.argmax(axis=1)
        objdec._cache[key] = (hour, weekday)
    return objdec._cache[key]


def _window(city, split):
    """Return raw targets and absolute indices for a post-warmup split window."""
    y = objdec.raw_counts(city)
    cut60, cut80 = int(y.shape[0] * 0.6), int(y.shape[0] * 0.8)
    if split == "validation":
        start, end = cut60 + WARMUP, cut80
    elif split == "test":
        start, end = cut80 + WARMUP, y.shape[0]
    else:
        raise ValueError(split)
    return y[start:end], np.arange(start, end)


def fit_baselines_for_split(city, split):
    """Fit on post-warmup train only and predict a post-warmup target split."""
    y = objdec.raw_counts(city)
    train_end = int(y.shape[0] * 0.6)
    train_idx = np.arange(WARMUP, train_end)
    tr = y[train_idx]
    target, target_idx = _window(city, split)
    hour, weekday = _time_codes(city)
    hour_tr, weekday_tr = hour[train_idx], weekday[train_idx]
    hour_target, weekday_target = hour[target_idx], weekday[target_idx]

    out = {"global mean": np.full_like(target, tr.mean())}
    cell = tr.mean(axis=0)
    out["cell mean"] = np.repeat(cell[None], target.shape[0], axis=0)
    cell_hour = np.stack([
        tr[hour_tr == h].mean(axis=0) if (hour_tr == h).any() else cell
        for h in range(24)
    ])
    out["cell x hour"] = cell_hour[hour_target]
    cell_weekhour = np.stack([
        tr[(weekday_tr == d) & (hour_tr == h)].mean(axis=0)
        if ((weekday_tr == d) & (hour_tr == h)).any() else cell_hour[h]
        for d in range(7) for h in range(24)
    ]).reshape(7, 24, *cell.shape)
    out["cell x week-hour"] = cell_weekhour[weekday_target, hour_target]
    return out


def fit_baselines(city):
    """Train-only rate baselines; each returns a (T_test, 20, 20) prediction array."""
    return fit_baselines_for_split(city, "test")


def protocol_metrics(pred, truth, city, mask):
    """Official masked RMSE / Recall / MAP + threshold curves + stratified FPR."""
    n = truth.shape[0]
    ft, fp = truth.reshape(n, -1), pred.reshape(n, -1)
    m = (mask >= 1).reshape(1, -1)
    pos = ft > 0
    rmse, recall_pct, map_ = mask_evaluation_np(
        truth[:, None], pred[:, None], np.asarray(mask, dtype=np.float32), 0)
    n_zero = int((ft == 0).sum())
    n_pos_ct = int(pos.sum())
    taus = []
    for tau in TAUS:
        alarm = fp > tau
        hits = int((alarm & pos).sum())
        alarms = int(alarm.sum())
        taus.append({"tau": tau, "precision": hits / max(alarms, 1),
                     "recall": hits / max(n_pos_ct, 1),
                     "fa_per_pos_ct": (alarms - hits) / max(n_pos_ct, 1),
                     "fpr": (alarms - hits) / max(n_zero, 1)})
    mz = m & (ft == 0)
    strat = []
    for tau in TAUS:
        strat.append({"tau": tau,
                      "fpr_masked_zero": float((fp > tau)[mz].mean())})
    return {"masked_rmse": float(rmse), "recall": float(recall_pct),
            "map": float(map_), "taus": taus, "strat": strat,
            "all_grid_mae": float(np.abs(fp - ft).mean())}


def main():
    lines = ["# Historical crash-frequency baselines under the benchmark protocol (TRR adaptation)",
             "",
             "Baselines fit on post-warmup train only: global mean rate, per-cell rate,",
             "per-cell x hour-of-day rate, and per-cell x hour-of-week rate. Hour and",
             "weekday use the released target-time one-hot channels. Deep runs are",
             "seed-2019 prediction npz (same protocol and post-warmup test window).",
             "masked RMSE / Recall / MAP via upstream lib.metrics.mask_evaluation_np (the",
             "official benchmark implementation, mask-mean-normalized); FPR = FP /",
             "zero-labeled cell-times; FA/pos ct = FP / cell-times with truth > 0 in the",
             "full test tensor.", ""]
    for city in ("nyc", "chicago"):
        tr, te = _splits(city)
        mask = objdec.official_mask(city)
        rows = []
        for name, pred in fit_baselines(city).items():
            rows.append((name, protocol_metrics(pred, te, city, mask)))
        for label, pat in DEEP_RUNS:
            d = np.load(os.path.join(RESULTS, pat.format(city=city)))
            assert d["truth"].shape[0] == te.shape[0], (city, d["truth"].shape, te.shape)
            rows.append((f"MG-STNET {label}",
                         protocol_metrics(d["prediction"][:, 0], d["truth"][:, 0], city, mask)))
        lines += [f"## {city.upper()} (test {te.shape[0]} steps)", "",
                  "| model | masked RMSE | Recall% | MAP | all-grid MAE | FPR@0.5 | FA/pos ct@0.5 | masked-zero FPR@0.5 |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, m in rows:
            t = next(x for x in m["taus"] if x["tau"] == 0.5)
            s = next(x for x in m["strat"] if x["tau"] == 0.5)
            lines.append(f"| {name} | {m['masked_rmse']:.3f} | {m['recall']:.2f} | "
                         f"{m['map']:.3f} | {m['all_grid_mae']:.3f} | {t['fpr']:.3f} | "
                         f"{t['fa_per_pos_ct']:.1f} | {s['fpr_masked_zero']:.3f} |")
        lines.append("")
    out = os.path.join(RESULTS, "audit_trr_classical_baselines.md")
    with open(out, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print("written:", out)


if __name__ == "__main__":
    main()
