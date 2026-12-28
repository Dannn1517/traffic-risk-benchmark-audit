"""Reusable deployment cost-curve evaluator (5.5 Phase 4).

Computes, from a prediction npz (inverse-scaled raw counts), the operating
metrics the masked benchmark protocol cannot express:

- fixed-budget alarm curves: per-sample top-k cells (k in {5,10,20,50})
  precision / recall / false alarms per positive cell-time
- threshold alarm curves: alarm if pred > tau (strict >), canonical tau set {0.1, 0.5, 1.0}
  precision / recall / false alarms per positive cell-time / FPR (FP / zero-labeled cells)
- magnitude error on positive cells (MAE / RMSE / bias) and all-grid MAE
- stratified zero-cell behavior by official-mask region (masked vs unmasked):
  zero-cell prediction bias, FP counts, FPR and region alarm rate per tau, plus each
  region's share of all false alarms --- the all-grid numbers above are a stress test
  over cells the loss never weights, this split checks where the false alarms come from

"false alarms per positive cell-time" = FP / (number of cell-times with truth > 0 in the
FULL 400-cell test tensor) --- not the sum of accident counts, not distinct event IDs,
not mask-only samples.

Usage:
  python code/common_eval/cost_curve_evaluator.py --npz results/x.npz --city nyc
  python code/common_eval/cost_curve_evaluator.py --audit   # rewrite results/audit_cost_curves.md

All definitions are printed with the output; no thresholds are pre-selected.
"""
import argparse
import os

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Fixed run set behind results/audit_cost_curves.md (seed 2019, 5 variants x 2 cities).
AUDIT_RUNS = [(f"{tag}_{city}_seed2019.npz", city)
              for city in ("nyc", "chicago")
              for tag in ("repro_mgstnet", "p5mild", "lossp5", "lossmag2", "lossposconst2")]


def _stratified(flat_p, flat_t, city, taus):
    """Zero-cell deployment behavior split by official-mask region.

    The loss gives zero weight to unmasked cells, so all-grid false-alarm counts could
    in principle be driven by regions the training never supervises. Per region
    (masked / unmasked) and per tau this reports: zero-cell prediction mean (bias vs
    truth 0), FP count, FPR = FP / zero-labeled cell-times in the region, alarm rate
    over ALL cell-times of the region (zeros and positives), and the region's share of
    the run's total false alarms.
    """
    import objective_decomposition as objdec
    mask = np.asarray(objdec.official_mask(city)).reshape(-1).astype(bool)
    assert mask.size == flat_t.shape[1], (mask.size, flat_t.shape)
    mflat = np.tile(mask, (flat_t.shape[0], 1))
    zero = flat_t == 0
    strat = {}
    for region, rmask in (("masked", mflat), ("unmasked", ~mflat)):
        z = rmask & zero
        entry = {"n_zero_celltimes": int(z.sum()),
                 "zero_pred_mean": float(flat_p[z].mean()), "taus": []}
        for tau in taus:
            alarm = flat_p > tau
            fp = int((alarm & z).sum())
            total_fp = int((alarm & zero).sum())
            entry["taus"].append({
                "tau": tau, "fp": fp,
                "fpr": fp / max(int(z.sum()), 1),
                "alarm_rate_region": int((alarm & rmask).sum()) / max(int(rmask.sum()), 1),
                "fp_share": fp / max(total_fp, 1)})
        strat[region] = entry
    return strat


def evaluate(npz_path, city, budgets=(5, 10, 20, 50), taus=(0.1, 0.5, 1.0)):
    d = np.load(npz_path)
    pre, truth = d["prediction"][:, 0], d["truth"][:, 0]
    n_samples = truth.shape[0]
    flat_t = truth.reshape(n_samples, -1)
    flat_p = pre.reshape(n_samples, -1)
    n_true_events = int((truth > 0).sum())
    out = {"city": city, "npz": os.path.basename(npz_path), "n_samples": n_samples,
           "n_true_events": n_true_events, "budget_curves": [], "threshold_curves": [],
           "magnitude": {}}
    for k in budgets:
        order = np.argsort(-flat_p, axis=1)[:, :k]
        hits = int((np.take_along_axis(flat_t, order, axis=1) > 0).sum())
        alarms = n_samples * k
        out["budget_curves"].append({
            "budget_k": k, "precision": hits / alarms,
            "recall": hits / max(n_true_events, 1),
            "false_alarms_per_positive_cell_time": (alarms - hits) / max(n_true_events, 1)})
    out["stratified"] = _stratified(flat_p, flat_t, city, taus)
    n_zero = int((truth == 0).sum())
    for tau in taus:
        alarm = pre > tau
        hits = int((alarm & (truth > 0)).sum())
        alarms = int(alarm.sum())
        out["threshold_curves"].append({
            "tau": tau, "precision": hits / max(alarms, 1),
            "recall": hits / max(n_true_events, 1),
            "false_alarms_per_positive_cell_time": (alarms - hits) / max(n_true_events, 1),
            "fpr": (alarms - hits) / max(n_zero, 1),
            "alarm_rate": alarms / pre.size})
    nz = truth > 0
    err = pre[nz] - truth[nz]
    out["magnitude"] = {
        "pos_mae": float(np.abs(err).mean()),
        "pos_rmse": float(np.sqrt((err ** 2).mean())),
        "pos_bias": float(err.mean()),
        "all_grid_mae": float(np.abs(pre - truth).mean()),
        "zero_pred_mean": float(pre[truth == 0].mean()),
        "pos_pred_mean": float(pre[nz].mean()),
        "pos_truth_mean": float(truth[nz].mean())}
    return out


def format_report(results):
    lines = ["# Deployment cost curves (5.5 Phase 4 evaluator)", "",
             "false alarms / positive cell-time = FP / (cell-times with truth > 0 in the",
             "FULL 400-cell test tensor); FPR = FP / zero-labeled cells.", "",
             "Per-sample top-k alarm budget (k cells predicted positive per hour):", "",
             "| run | city | k | precision | recall | false alarms / positive cell-time |",
             "|---|---|---|---|---|---|"]
    for r in results:
        for c in r["budget_curves"]:
            lines.append(f"| {r['npz']} | {r['city']} | {c['budget_k']} | {c['precision']:.3f} | "
                         f"{c['recall']:.3f} | {c['false_alarms_per_positive_cell_time']:.2f} |")
    lines += ["", "Threshold alarm (cell alarms if pred > tau, strict >):", "",
              "| run | city | tau | precision | recall | false alarms / positive cell-time | FPR | alarm rate |",
              "|---|---|---|---|---|---|---|---|"]
    for r in results:
        for c in r["threshold_curves"]:
            lines.append(f"| {r['npz']} | {r['city']} | {c['tau']} | {c['precision']:.3f} | "
                         f"{c['recall']:.3f} | {c['false_alarms_per_positive_cell_time']:.2f} | "
                         f"{c['fpr']:.3f} | {c['alarm_rate']:.3f} |")
    lines += ["", "Magnitude error:", "",
              "| run | city | pos MAE | pos RMSE | pos bias | all-grid MAE | zero-pred mean | pos pred/truth |",
              "|---|---|---|---|---|---|---|---|"]
    for r in results:
        m = r["magnitude"]
        lines.append(f"| {r['npz']} | {r['city']} | {m['pos_mae']:.3f} | {m['pos_rmse']:.3f} | "
                     f"{m['pos_bias']:+.3f} | {m['all_grid_mae']:.4f} | {m['zero_pred_mean']:.4f} | "
                     f"{m['pos_pred_mean']:.3f}/{m['pos_truth_mean']:.3f} |")
    lines += ["", "Stratified zero-cell behavior by official-mask region (the loss gives",
              "zero weight to unmasked cells; this split checks where false alarms come from):",
              "",
              "| run | city | region | zero cell-times | zero-pred mean (bias) | tau | FP | FPR | alarm rate (region) | FP share |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        for region in ("masked", "unmasked"):
            s = r["stratified"][region]
            for t in s["taus"]:
                lines.append(f"| {r['npz']} | {r['city']} | {region} | {s['n_zero_celltimes']} | "
                             f"{s['zero_pred_mean']:.4f} | {t['tau']} | {t['fp']} | {t['fpr']:.3f} | "
                             f"{t['alarm_rate_region']:.3f} | {t['fp_share']:.3f} |")
    return "\n".join(lines) + "\n"


# The six runs behind the paper's deployment table (tab:audit), seed 2019.
PAPER_TABLE_RUNS = [("nyc", "repro_mgstnet_nyc_seed2019.npz", "base"),
                    ("nyc", "p5mild_nyc_seed2019.npz", "repo-native P5 a=1"),
                    ("nyc", "lossp5_nyc_seed2019.npz", "repo-native P5 a=3"),
                    ("chicago", "repro_mgstnet_chicago_seed2019.npz", "base"),
                    ("chicago", "p5mild_chicago_seed2019.npz", "repo-native P5 a=1"),
                    ("chicago", "lossp5_chicago_seed2019.npz", "repo-native P5 a=3")]


def paper_audit_table(results):
    """Exact Panel A/B numbers for the paper's tab:audit (single source; seed 2019)."""
    by_npz = {r["npz"]: r for r in results}
    lines = ["", "## Paper deployment table (tab:audit) panels — seed 2019, single source", "",
             "Panel A (magnitude / zero-cell behavior, all 400 cells):", "",
             "| city | model | all-grid MAE | zero-cell pred | pos pred/truth |",
             "|---|---|---|---|---|"]
    for city, npz, label in PAPER_TABLE_RUNS:
        m = by_npz[npz]["magnitude"]
        lines.append(f"| {city} | {label} | {m['all_grid_mae']:.3f} | "
                     f"{m['zero_pred_mean']:.3f} | {m['pos_pred_mean']:.3f}/{m['pos_truth_mean']:.3f} |")
    lines += ["", "Panel B (threshold alarm at tau=0.5, strict pred > tau, all 400 cells):", "",
              "| city | model | alarm rate | precision | recall | FPR | false alarms / positive cell-time |",
              "|---|---|---|---|---|---|---|"]
    for city, npz, label in PAPER_TABLE_RUNS:
        c = next(t for t in by_npz[npz]["threshold_curves"] if t["tau"] == 0.5)
        lines.append(f"| {city} | {label} | {c['alarm_rate']:.3f} | {c['precision']:.3f} | "
                     f"{c['recall']:.3f} | {c['fpr']:.3f} | "
                     f"{c['false_alarms_per_positive_cell_time']:.2f} |")
    lines += ["", "Panel C (stratified zero-cell behavior at tau=0.5, by official-mask region;",
              "the loss gives zero weight to unmasked cells):", "",
              "| city | model | region | zero-pred mean | FPR | FP share of run |",
              "|---|---|---|---|---|---|"]
    for city, npz, label in PAPER_TABLE_RUNS:
        for region in ("masked", "unmasked"):
            s = by_npz[npz]["stratified"][region]
            t = next(x for x in s["taus"] if x["tau"] == 0.5)
            lines.append(f"| {city} | {label} | {region} | {s['zero_pred_mean']:.3f} | "
                         f"{t['fpr']:.3f} | {t['fp_share']:.3f} |")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None)
    ap.add_argument("--city", default=None, choices=["nyc", "chicago"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--audit", action="store_true",
                    help="regenerate results/audit_cost_curves.md over the fixed audit run set")
    args = ap.parse_args()
    if args.audit:
        results = []
        for name, city in AUDIT_RUNS:
            p = os.path.join(REPO_ROOT, "results", name)
            assert os.path.exists(p), p
            results.append(evaluate(p, city))
        out = os.path.join(REPO_ROOT, "results", "audit_cost_curves.md")
        text = format_report(results) + "\n".join(paper_audit_table(results)).rstrip() + "\n"
        with open(out, "w") as f:
            f.write(text)
        print("written:", out, f"({len(results)} runs + tab:audit panels)")
        return
    assert args.npz and args.city, "--npz and --city required (or use --audit)"
    r = evaluate(args.npz, args.city)
    txt = format_report([r])
    print(txt)
    if args.out:
        with open(args.out, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
