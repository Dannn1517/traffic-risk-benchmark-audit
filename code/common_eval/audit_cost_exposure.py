"""Exposure-adjusted reference and patrol-cost model (ICAIIC 2027 review R2-W1/W2).

Single-source reuse: Top-K and validation-target metric definitions come from
trr_screening_budget.py; baseline fits from trr_classical_baselines.py; counts and
mask from objective_decomposition.py. No new training; CPU only.

Exposure-adjusted reference: per-cell historical crash rate per unit traffic flow,
lambda_cell = sum_train(count) / sum_train(inflow+outflow), scored hourly as
lambda_cell * flow(cell, t). Flow channels are released model inputs, so the
reference stays train-only in its fitted parameter and uses no test labels.

Patrol cost: alarmed cell-hours per captured risk-score unit. At the equal
Top-K budget the patrol volume is k per hour by construction, so the ratio is
k * T_test / (coverage * C_test) with C_test the candidate accident counts. At a
fixed threshold it is alarms / intercepted counts. Lower is cheaper.

Run: python code/common_eval/audit_cost_exposure.py
Writes: results/audit_cost_exposure.md
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import objective_decomposition as objdec  # noqa: E402
from trr_classical_baselines import (fit_baselines_for_split, _window,  # noqa: E402
                                     _time_codes)
from trr_screening_budget import (topk_metrics, validation_target_metrics,  # noqa: E402
                                  _load, SEEDS)

RESULTS = objdec.REPO_ROOT and os.path.join(objdec.REPO_ROOT, "results")
FLOW_IDX = {"nyc": (46, 47), "chicago": (39, 40)}
WARMUP = objdec.WARMUP
_cache = {}


def flow_array(city):
    if (city, "flow") not in _cache:
        import pickle
        with open(os.path.join(objdec.DATA, city, "all_data.pkl"), "rb") as f:
            data = np.asarray(pickle.load(f), dtype=np.float64)
        i1, i2 = FLOW_IDX[city]
        _cache[(city, "flow")] = data[:, i1] + data[:, i2]
    return _cache[(city, "flow")]


def exposure_baseline(city):
    """(test pred, test truth, val pred, val truth) for the flow-scaled rate."""
    flow = flow_array(city)
    y = objdec.raw_counts(city)
    cut60 = int(y.shape[0] * 0.6)
    tr_idx = np.arange(WARMUP, cut60)
    num = y[tr_idx].sum(axis=0)
    den = flow[tr_idx].sum(axis=0)
    glob = num.sum() / max(den.sum(), 1e-9)
    lam = np.where(den > 0, num / np.maximum(den, 1e-9), glob)
    out = {}
    for split in ("test", "validation"):
        _, idx = _window(city, split)
        out[split] = (lam[None] * flow[idx], y[idx])
    return out


def eb_baseline(city, kappa_mult=1.0):
    """Empirical-Bayes-shrunk exposure reference (Hauer-style gamma-Poisson).

    lambda_cell = w * (O_cell/E_cell) + (1-w) * gamma_bar with w = E/(E+kappa)
    and kappa = kappa_mult * median positive train exposure, i.e. a
    regression-to-the-mean correction of the raw per-cell rate toward the
    network-wide rate per flow unit. The hourly score multiplies the released
    flow by lambda_cell and by a train-only global hour-of-day rate profile.
    Everything is fitted on post-warmup train only.
    """
    flow = flow_array(city)
    y = objdec.raw_counts(city)
    tr_idx = np.arange(WARMUP, int(y.shape[0] * 0.6))
    O = y[tr_idx].sum(axis=0)
    E = flow[tr_idx].sum(axis=0)
    gbar = O.sum() / max(E.sum(), 1e-9)
    kappa = kappa_mult * float(np.median(E[E > 0])) if (E > 0).any() else 1.0
    w = E / (E + kappa)
    lam = np.where(E > 0, w * (O / np.maximum(E, 1e-9)) + (1 - w) * gbar, gbar)
    hour, _ = _time_codes(city)
    prof = np.ones(24)
    for h in range(24):
        sel = tr_idx[hour[tr_idx] == h]
        if sel.size and flow[sel].sum() > 0:
            prof[h] = (y[sel].sum() / flow[sel].sum()) / gbar
    out = {}
    for split in ("test", "validation"):
        _, idx = _window(city, split)
        out[split] = (lam[None] * flow[idx] * prof[hour[idx]][:, None, None], y[idx])
    return out


def deep_runs(city):
    base, p5 = [], []
    for s in SEEDS:
        btag = "repro_mgstnet" if s == 2019 else "mgstnet"
        base.append(_load(city, btag, s))
        p5.append(_load(city, "p5mild", s))
    return base, p5


def cost_at_tau(pred, truth, tau):
    alarm = pred > tau
    intercepted = float(truth[alarm].sum())
    if intercepted <= 0:
        return None, float(alarm.mean())
    return float(alarm.sum()) / intercepted, float(alarm.mean())


def main():
    lines = ["# Exposure-adjusted reference and patrol-cost model",
             "",
             "Exposure reference: lambda_cell = train counts / train flow (inflow+outflow),",
             "scored hourly as lambda_cell * flow(cell,t); fitted on post-warmup train only.",
             "Patrol cost = alarmed cell-hours per intercepted accident count (lower cheaper).",
             ""]
    for city in ("nyc", "chicago"):
        mask = objdec.official_mask(city)
        cand = np.asarray(mask >= 1)
        bas = fit_baselines_for_split(city, "test")
        exp = exposure_baseline(city)
        ebb = eb_baseline(city)
        etest, etruth = exp["test"]
        base_runs, p5_runs = deep_runs(city)
        T = etruth.shape[0]
        C = float(etruth.reshape(T, -1)[:, cand.reshape(-1)].sum())
        hour, _ = _time_codes(city)
        _, te_idx = _window(city, "test")
        hour_te = hour[te_idx]
        lines.append(f"## {city.upper()}")
        lines.append("")
        lines.append(f"test cell-times T={T}, candidate accident counts C={C:.0f}")
        lines.append("")
        lines.append("### Equal budget K=10 inside the official mask")
        lines.append("")
        lines.append("| model | Recall@10 | Prec@10 | zero-sel | coverage | patrol cell-h / intercepted count |")
        lines.append("|---|---|---|---|---|---|")
        models = [("per-cell mean", [(bas["cell mean"], etruth)]),
                  ("exposure-adj. rate", [(etest, etruth)]),
                  ("EB-shrunk rate", [(ebb["test"][0], etruth)]),
                  ("MG-STNET base", base_runs),
                  ("MG-STNET P5 a=1", p5_runs)]
        k10 = {}
        for name, runs in models:
            ms = [topk_metrics(p, t, cand, 10) for p, t in runs]
            rec = np.mean([m["recall"] for m in ms]) * 100
            prec = np.mean([m["precision"] for m in ms])
            zs = np.mean([m["zero_sel"] for m in ms])
            cov = np.mean([m["coverage"] for m in ms])
            ratio = np.mean([10 * T / (m["coverage"] * C) for m in ms])
            k10[name] = (rec, cov, ratio)
            lines.append(f"| {name} | {rec:.2f} | {prec:.3f} | {zs:.2f} | {cov:.3f} | {ratio:.1f} |")
        lines.append("")
        lines.append("### Fixed threshold tau=0.5 (alarm-share; patrol cell-h / intercepted)")
        lines.append("")
        for name, runs in models:
            vals = [cost_at_tau(p, t, 0.5) for p, t in runs]
            ratios = [v[0] for v in vals if v[0] is not None]
            share = np.mean([v[1] for v in vals]) * 100
            r = f"{np.mean(ratios):.1f}" if ratios else "n/a (no intercepted counts)"
            lines.append(f"- {name}: alarm share {share:.1f}% of cell-times; cost {r}")
        lines.append("")
        for tag, src in (("exposure", exp), ("EB-shrunk", ebb)):
            vt = validation_target_metrics(src["test"][0], etruth,
                                           src["validation"][0], src["validation"][1], 0.80)
            if vt:
                lines.append(f"### Validation-target 0.80 operating point ({tag} reference)")
                lines.append("")
                lines.append(f"- achieved val recall {vt['val_recall']*100:.1f}%, tau={vt['tau']:.3f}, "
                             f"test recall {vt['test_recall']*100:.1f}%, test FPR {vt['test_fpr']:.3f}")
                lines.append("")
        lines.append("### EB shrinkage sensitivity (Recall@10, kappa mult of median exposure)")
        lines.append("")
        for km in (0.25, 1.0, 4.0):
            p, t = eb_baseline(city, kappa_mult=km)["test"]
            m = topk_metrics(p, t, cand, 10)
            lines.append(f"- kappa x{km}: Recall@10 {m['recall']*100:.2f}, coverage {m['coverage']:.3f}")
        lines.append("")
        lines.append("### Day/night strata, Recall@10 at K=10 (day = hours 07-18)")
        lines.append("")
        lines.append("| model | day | night |")
        lines.append("|---|---|---|")
        for name, runs in models:
            cells = []
            for sel in (np.isin(hour_te, np.arange(7, 19)), ~np.isin(hour_te, np.arange(7, 19))):
                ms = [topk_metrics(p[sel], t[sel], cand, 10) for p, t in runs]
                cells.append(f"{np.mean([m['recall'] for m in ms])*100:.2f}")
            lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
        lines.append("")
        lines.append("### Threshold sweep: alarm share / citywide intercepted share / patrol cost")
        lines.append("")
        lines.append("| model | tau | alarm share | intercepted share (all cells) | cell-h per intercept |")
        lines.append("|---|---|---|---|---|")
        tot_all = float(etruth.sum())
        for name, runs in models:
            for tau in (0.1, 0.25, 0.5, 1.0, 2.0):
                vals = [cost_at_tau(p, t, tau) for p, t in runs]
                share = np.mean([v[1] for v in vals])
                ratios = [v[0] for v in vals if v[0] is not None]
                covs = [float(t[p > tau].sum()) / tot_all for p, t in runs]
                cov = float(np.mean(covs))
                r = f"{np.mean(ratios):.1f}" if ratios else "n/a"
                lines.append(f"| {name} | {tau} | {share*100:.1f}% | {cov:.3f} | {r} |")
                lines.append(f"SWEEP|{city}|{name}|{tau}|{share:.4f}|{cov:.4f}")
        lines.append("")
    out = os.path.join(RESULTS, "audit_cost_exposure.md")
    open(out, "w").write("\n".join(lines))
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
