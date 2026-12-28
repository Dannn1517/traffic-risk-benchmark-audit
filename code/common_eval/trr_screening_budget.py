"""Fixed-budget screening comparison for the TRR adaptation (CPU, single source).

Answers the fairness objection to fixed-threshold false-alarm comparisons: a
screening program spends a *budget* (K cells inspected per hour), not an absolute
count threshold. This generator compares every model under identical budgets and
identical candidate regions, threshold-free:

  A) Top-K screening inside the official top-50 risk mask (K = 5, 10, 20):
     Recall@K over candidate positives, Precision@K, zero-cells selected per step,
     accident-count coverage (share of candidate accident counts covered).
  B) The same over all 400 cells (stress test; includes cells the loss never weights).
  C) The same as A under the train-only top-50 mask (mask-leakage robustness).
  D) Validation-target threshold comparison: per-model threshold chosen on the
     post-warmup VALIDATION split for target recall r in {0.50, 0.80, 0.95} of
     positive cell-times, then test FPR / test recall at that threshold (deep base
     model and the rate baselines; P5 has no validation predictions and is excluded).
  E) Multi-seed threshold-alarm statistics (5 seeds) for the deep runs plus the
     positive-only raw RMSE (sqrt of mean squared error over scored cell-times,
     i.e. the official masked RMSE without the 1/sqrt(p) mask-normalization).

Models: four train-only historical crash-frequency baselines (global mean,
per-cell mean, per-cell x hour-of-day, per-cell x hour-of-week) and MG-STNET base / repository-native P5
a=1 prediction npz (seeds 2019, 100, 500, 1000, 1500).

Usage:
  python code/common_eval/trr_screening_budget.py
writes results/audit_trr_screening_budget.md (do not hand-edit).
"""
import os
import pickle

import numpy as np

import objective_decomposition as objdec
from trr_classical_baselines import (fit_baselines, fit_baselines_for_split, _splits,
                                     _window, protocol_metrics)

REPO_ROOT = objdec.REPO_ROOT
RESULTS = os.path.join(REPO_ROOT, "results")
SEEDS = (2019, 100, 500, 1000, 1500)
KS = (5, 10, 20)
TARGETS = (0.50, 0.80, 0.95)


def _load(city, tag, seed):
    d = np.load(os.path.join(RESULTS, f"{tag}_{city}_seed{seed}.npz"))
    return d["prediction"][:, 0], d["truth"][:, 0]


def _train_only_mask(city):
    p = os.path.join(REPO_ROOT, "experiments", "mask_sensitivity",
                     f"train_only_top50_{city}.pkl")
    with open(p, "rb") as f:
        return np.asarray(pickle.load(f))


def topk_metrics(pred, truth, cand, k):
    """Threshold-free screening at budget k inside candidate boolean map cand."""
    n = pred.shape[0]
    pred = pred.reshape(n, -1)
    truth = truth.reshape(n, -1)
    cc = np.tile(cand.reshape(1, -1), (n, 1))
    pp = np.where(cc, pred, -np.inf)
    order = np.argsort(-pp, axis=1)[:, :k]
    sel_t = np.take_along_axis(truth, order, axis=1)
    hits = (sel_t > 0).sum(axis=1)
    pos_cand = (truth > 0) & cc
    recall = hits / np.maximum(pos_cand.sum(axis=1), 1)
    precision = hits / k
    zero_sel = k - hits
    tot_ct = truth[pos_cand].sum()
    cover = sel_t[sel_t > 0].sum() / max(tot_ct, 1) if tot_ct > 0 else np.nan
    return {"recall": recall.mean(), "precision": precision.mean(),
            "zero_sel": zero_sel.mean(), "coverage": float(cover)}


def _agg(rows):
    return {k: (float(np.mean([r[k] for r in rows])),
                float(np.std([r[k] for r in rows])) if len(rows) > 1 else 0.0)
            for k in ("recall", "precision", "zero_sel", "coverage")}


def validation_target_metrics(pred, truth, vpred, vtruth, target):
    """Threshold from validation recall target; report achieved val recall + test.

    The threshold is the (1 - target) quantile of validation predictions on
    validation POSITIVE cell-times, so that P(pred > tau | val positive) = target,
    with strict ``>`` alarms. Discrete baseline predictions can tie at the selected
    quantile, so achieved validation recall need not equal the nominal target.  It is
    reported explicitly rather than hidden under a "matched recall" label.
    """
    vpos = vpred[vtruth > 0]
    if vpos.size == 0:
        return None
    tau = np.quantile(vpos, 1.0 - target)
    val_alarm = vpred > tau
    val_rec = (val_alarm & (vtruth > 0)).sum() / max((vtruth > 0).sum(), 1)
    alarm = pred > tau
    pos = truth > 0
    rec = (alarm & pos).sum() / max(pos.sum(), 1)
    fpr = (alarm & ~pos).sum() / max((~pos).sum(), 1)
    return {"tau": float(tau), "val_recall": float(val_rec),
            "test_recall": float(rec), "test_fpr": float(fpr)}


def bootstrap_recall10_diff(runs_a, runs_b, cand, k=10, block=168, B=1000, seed=7):
    """Temporal-block bootstrap of the Recall@K difference (model A minus B).

    Test steps are resampled in contiguous `block`-hour chunks (one week), which
    respects the serial correlation of hourly accident counts. For each replicate
    the deep model's Recall@K is averaged over its seeds on the resampled steps.
    Returns mean and 95% percentile CI of the difference in percentage points.
    """
    rng = np.random.default_rng(seed)
    n = runs_a[0][0].shape[0]
    starts = np.arange(0, n - block + 1, block)
    diffs = []
    for _ in range(B):
        idx = np.concatenate([np.arange(s, s + block)
                              for s in rng.choice(starts, size=max(n // block, 1))])[:n]
        ra = np.mean([topk_metrics(p[idx], t[idx], cand, k)["recall"]
                      for p, t in runs_a])
        rb = np.mean([topk_metrics(p[idx], t[idx], cand, k)["recall"]
                      for p, t in runs_b])
        diffs.append(100.0 * (ra - rb))
    diffs = np.asarray(diffs)
    return {"mean": float(diffs.mean()),
            "ci_lo": float(np.percentile(diffs, 2.5)),
            "ci_hi": float(np.percentile(diffs, 97.5))}


def main():
    lines = ["# Fixed-budget screening comparison (TRR adaptation)", "",
             "Top-K screening is threshold-free: each model selects its K highest-",
             "predicted cells per hour inside the candidate region. Recall@K over",
             "candidate positives; Precision@K = hits/K; zero-sel = zero-labeled cells",
             "selected per step; coverage = share of candidate accident counts covered.",
             "Deep runs: 5 seeds, mean+-std. Baselines deterministic.",
             "Validation-target thresholds are chosen on the post-warmup VALIDATION split only.",
             "pos-only RMSE = sqrt(mean squared error over scored cell-times), i.e. the",
             "official masked RMSE without the 1/sqrt(p) mask-mean normalization.", ""]
    for city in ("nyc", "chicago"):
        tr, te = _splits(city)
        mask_off = (np.asarray(objdec.official_mask(city)) >= 1)
        mask_tr = (_train_only_mask(city) >= 1)
        models = [(n, [(p, te)]) for n, p in fit_baselines(city).items()]
        base_runs = [_load(city, "repro_mgstnet" if s == 2019 else "mgstnet", s)
                     for s in SEEDS]
        models.append(("MG-STNET base", base_runs))
        models.append(("MG-STNET P5 a=1", [_load(city, "p5mild", s) for s in SEEDS]))
        # Validation predictions for validation-target operating points.
        vraw, _ = _window(city, "validation")
        bvals = fit_baselines(city)
        vbase = fit_baselines_for_split(city, "validation")
        val_seeds = (2019, 100, 500)  # seeds with stored validation predictions
        vbase["MG-STNET base"] = {
            s: (lambda d: (d["prediction"][:, 0], d["truth"][:, 0]))(
                np.load(os.path.join(RESULTS, f"crpc_m1_{city}_seed{s}_val.npz")))
            for s in val_seeds}

        for sec, cand, tagname in (("A", mask_off, "official top-50 mask"),
                                   ("B", np.ones_like(mask_off), "all 400 cells"),
                                   ("C", mask_tr, "train-only top-50 mask")):
            lines += [f"## {city.upper()} — Top-K inside {tagname} (panel {sec})", "",
                      "| model | K | Recall@K | Precision@K | zero-sel/step | count coverage |",
                      "|---|---|---|---|---|---|"]
            for name, runs in models:
                for k in KS:
                    agg = _agg([topk_metrics(p, t, cand, k) for p, t in runs])
                    recall = f"{agg['recall'][0]*100:.2f}"
                    if agg["recall"][1] > 0:
                        recall += f"+-{agg['recall'][1]*100:.2f}"
                    lines.append(
                        f"| {name} | {k} | {recall} | "
                        f"{agg['precision'][0]:.3f} | {agg['zero_sel'][0]:.2f} | "
                        f"{agg['coverage'][0]:.3f} |")
            lines.append("")
        lines += [f"## {city.upper()} — validation-target thresholds", "",
                  "Threshold = (1 - target) quantile of validation predictions on validation",
                  "positives after the split warm-up. Strict > alarms and tied baseline scores",
                  "can make achieved validation recall differ from the nominal target.", "",
                  "| model | target val recall | achieved val recall | val threshold | test recall | test FPR |",
                  "|---|---|---|---|---|---|"]
        for name in ("global mean", "cell mean", "cell x hour", "cell x week-hour",
                     "MG-STNET base"):
            if name == "MG-STNET base":
                runs = [_load(city, "repro_mgstnet" if s == 2019 else "mgstnet", s)
                        for s in val_seeds]
                for r in TARGETS:
                    ms = [validation_target_metrics(p, t, vbase[name][s][0], vbase[name][s][1], r)
                          for (p, t), s in zip(runs, val_seeds)]
                    ms = [m for m in ms if m]
                    if not ms:
                        continue
                    lines.append(f"| {name} | {r:.2f} | "
                                 f"{np.mean([m['val_recall'] for m in ms])*100:.2f} | "
                                 f"{np.mean([m['tau'] for m in ms]):.3f} | "
                                 f"{np.mean([m['test_recall'] for m in ms])*100:.2f}"
                                 f"+-{np.std([m['test_recall'] for m in ms])*100:.2f} | "
                                 f"{np.mean([m['test_fpr'] for m in ms]):.3f}"
                                 f"+-{np.std([m['test_fpr'] for m in ms]):.3f} |")
            else:
                vp, vt = vbase[name], vraw
                for r in TARGETS:
                    m = validation_target_metrics(bvals[name], te, vp, vt, r)
                    if m:
                        lines.append(f"| {name} | {r:.2f} | {m['val_recall']*100:.2f} | "
                                     f"{m['tau']:.3f} | {m['test_recall']*100:.2f} | "
                                     f"{m['test_fpr']:.3f} |")
        lines.append("")
        by_name = dict(models)
        lines += [f"## {city.upper()} — temporal-block bootstrap of Recall@10 differences",
                  "(168-hour blocks, B=1000, official mask candidate region;",
                  "deep Recall@K averaged over 5 seeds per replicate)", "",
                  "| comparison (A - B) | mean diff (pp) | 95% CI (pp) |",
                  "|---|---|---|"]
        for a, b in (("cell mean", "MG-STNET base"),
                     ("cell x hour", "MG-STNET base"),
                     ("cell x week-hour", "MG-STNET base"),
                     ("MG-STNET P5 a=1", "MG-STNET base")):
            bs = bootstrap_recall10_diff(by_name[a], by_name[b], mask_off)
            lines.append(f"| {a} - {b} | {bs['mean']:+.2f} | "
                         f"[{bs['ci_lo']:+.2f}, {bs['ci_hi']:+.2f}] |")
        lines.append("")
        lines += [f"## {city.upper()} — multi-seed threshold alarms and positive-only RMSE", "",
                  "| model | FPR@0.5 | FA/pos ct@0.5 | precision@0.5 | pos-only RMSE |",
                  "|---|---|---|---|---|"]
        msk = (np.asarray(objdec.official_mask(city)) >= 1)
        for name, runs in models:
            ms = [protocol_metrics(p, t, city, objdec.official_mask(city)) for p, t in runs]
            t5 = [next(x for x in m["taus"] if x["tau"] == 0.5) for m in ms]
            prmse = [float(np.sqrt(((p - t)[(t > 0) & msk[None, :]] ** 2).mean()))
                     for p, t in runs]
            f = lambda arr: (f"{np.mean(arr):.3f}+-{np.std(arr):.3f}" if len(arr) > 1
                             else f"{np.mean(arr):.3f}")
            lines.append(f"| {name} | {f([x['fpr'] for x in t5])} | "
                         f"{f([x['fa_per_pos_ct'] for x in t5])} | "
                         f"{f([x['precision'] for x in t5])} | {f(prmse)} |")
        lines.append("")
    out = os.path.join(RESULTS, "audit_trr_screening_budget.md")
    with open(out, "w") as f:
        f.write("\n".join(lines).rstrip() + "\n")
    print("written:", out)


if __name__ == "__main__":
    main()
