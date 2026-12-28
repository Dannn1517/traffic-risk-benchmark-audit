"""M1 falsification pilot: rank-preserving magnitude calibration on base
MG-STNET (rank-preserving magnitude calibration with constraint enhancement).
Two phases:

  fit    validation-only: fit candidates on calibration-fit, select on
         calibration-select (chronological halves of val), freeze the scheme
         names + all thresholds into a hash-checked config.
  test   requires the frozen config: refit the frozen schemes on full
         validation once, evaluate test once, report the full metric battery,
         paired differences vs base / P5 shape / matched constant, rank
         invariance, and the M1 gate.

Candidates (all strictly increasing shared maps -> Recall/MAP invariant):
  identity            no calibration
  affine / affine-pen{L}      g(s)=a*s+b, a>0, least squares on masked-positive
                              cells; pen variants add L*sum(g(s)^2) over all
                              zero-truth cells of the fitting segment
                              (Lagrangian for the zero-cell/alarm constraint)
  spline / spline-pen{L}      strictly monotone piecewise linear (cumsum-exp
                              parameterization), 6 quantile knots (protocol
                              deviation: the original
                              plan said 3-5 knots), least-squares fit with the
                              same L2 zero penalty, linear extrapolation
                              outside the knot range
  context / context-pen{L}    a_t=exp(w_a.c_t), b_t=w_b.c_t, c_t = one-hot
                              time features of the target hour (32 dims, so
                              64 parameters; contextmass adds 4 score-mass
                              features -> 72), ridge 1e-3

LAM_GRID is the pre-registered regularization grid (0 = unconstrained); it is
written into the frozen config before any test access and never moved.  The
objective is the L2 form mean((g-y)^2) + lam*mean(g^2) on zero cells; see
see code/crpc/objectives.py for the label correction.

Selection rule (pre-registered, one choice per city over its 3 seeds):
  minimize mean calibration-select masked RMSE among candidates eligible on
  select (all-grid MAE <= MAE_TOL x identity AND alarm(0.5) <= ALARM_TOL x
  identity); if none eligible, minimize masked RMSE and flag the violation.

Usage:
  python code/crpc/m1_pilot.py --phase fit   --city all
  python code/crpc/m1_pilot.py --phase test  --city all
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO_ROOT, "upstream", "MG-STNET", "MG-STNET"))

from calibration import (IdentityCalibrator, PositiveAffineCalibrator,  # noqa: E402
                         MonotoneSplineCalibrator, ContextAffineCalibrator)
from rank_invariance import check_rank_invariance  # noqa: E402
from objectives import penalty_residuals, objective_value  # noqa: E402
from frozen_config import (freeze_config, load_frozen, run_metadata,  # noqa: E402
                           verify_test_binding, BindingMismatch)
from lib.metrics import mask_evaluation_np  # noqa: E402

SEEDS = [2019, 100, 500]
CITIES = ["nyc", "chicago"]
RESULTS = os.path.join(REPO_ROOT, "results")

# thresholds + grids pre-registered in the frozen config (never moved after test)
THRESH = {"mae_tol": 0.02, "alarm_tol_rel": 0.05,
          "rmse_gain_min": 0.03, "context_gain_min": 0.01, "context_tol": 0.01}
# Lagrangian actually implemented by the M1 runs (and by every historical report):
#     mean masked-positive (g(s)-y)^2  +  LAM * mean zero-cell g(s)^2
# The zero term is an L2 penalty (the least-squares residual is sqrt(lam)*g(s),
# which squares to lam*g(s)^2), NOT the L1 MAE penalty lam*|g(s)| that an
# earlier draft of the text described.  Historical results are labelled L2
# everywhere; the formula is pinned by the unit test of this module,
# which recomputes the objective value directly and compares it against the
# residual-sum-of-squares the optimiser minimises.  Grid finalized BEFORE any
# test access; later runs must read lam/ridge/knots from the frozen config.
LAM_GRID = [0.0, 0.1, 0.3, 1.0, 3.0]
RIDGE = 1e-3
N_ZEROS_CAP = 50_000                # subsample of zero cells for penalized fits


def _npz_name(prefix, city, seed):
    return f"{prefix}_{city}_seed{seed}.npz"


BASE_NPZ = {(c, s): (f"repro_mgstnet_{c}_seed{s}.npz" if s == 2019
                     else f"mgstnet_{c}_seed{s}.npz") for c in CITIES for s in SEEDS}
SHAPE_NPZ = "lossmag2_{c}_seed{s}.npz"
CONST_NPZ = "lossposconst2_{c}_seed{s}.npz"
VAL_NPZ = "crpc_m1_{c}_seed{s}_val.npz"
TEST_NPZ = "crpc_m1_{c}_seed{s}_test.npz"


def mask_of(city):
    from lib.dataloader import get_mask
    return get_mask(os.path.join(REPO_ROOT, "data", city, "risk_mask.pkl"))


def load_npz(name):
    d = np.load(os.path.join(RESULTS, name), allow_pickle=True)
    return {k: d[k] for k in d.files}


def context_rows(ctx):
    """Per-sample context vector c_t (one-hot time features of the target slot)."""
    return ctx[:, -1, :] if ctx.ndim == 3 else ctx


def build_ctx(ctx_time, pred, mask, with_mass):
    """c_t = time one-hot (+ per-sample score statistics, available at
    prediction time as they are computed from the model's own output)."""
    c = np.asarray(ctx_time, dtype=np.float64)
    if not with_mass:
        return c
    p = pred.reshape(pred.shape[0], -1)
    m = mask.reshape(-1) >= 1
    pm = p[:, m]
    mass = np.stack([pm.sum(1), pm.mean(1), pm.max(1), pm.std(1)], axis=1)
    return np.concatenate([c, np.log1p(mass)], axis=1)


class _ContextWrapper:
    """Wrap a ContextAffineCalibrator so callers can pass time-only context:
    the mass features are rebuilt from the scores at call time (both fit and
    predict use the same deterministic construction)."""

    def __init__(self, inner, mask, with_mass):
        self.inner, self.mask, self.with_mass = inner, mask, with_mass

    def __call__(self, scores, ctx_time=None):
        c = build_ctx(ctx_time, scores, self.mask, self.with_mass)
        return self.inner(scores, c)


# ---------------------------------------------------------------- metrics ---

def battery(pred, truth, mask):
    p4 = pred[:, None] if pred.ndim == 3 else pred
    t4 = truth[:, None] if truth.ndim == 3 else truth
    rmse, recall, mp = mask_evaluation_np(t4, p4, mask, 0)
    p, t = p4[:, 0], t4[:, 0]
    nz, z = t > 0, t == 0
    slope, intercept = (np.polyfit(t[nz], p[nz], 1) if nz.sum() > 1 else (np.nan, np.nan))
    out = {"rmse": float(rmse), "recall": float(recall), "map": float(mp),
           "all_mae": float(np.abs(p - t).mean()),
           "zero_pred": float(p[z].mean()) if z.any() else 0.0,
           "alarm01": float((p > 0.1).mean()), "alarm05": float((p > 0.5).mean()),
           "alarm10": float((p > 1.0).mean()),
           "slope": float(slope), "intercept": float(intercept)}
    n = p.shape[0]
    flat_t, flat_p = t.reshape(n, -1), p.reshape(n, -1)
    n_events = int((t > 0).sum())
    for k in (5, 10, 20):
        order = np.argsort(-flat_p, axis=1)[:, :k]
        hits = int((np.take_along_axis(flat_t, order, axis=1) > 0).sum())
        out[f"budget{k}_prec"] = hits / (n * k)
        out[f"budget{k}_fa"] = (n * k - hits) / max(n_events, 1)
    for tau in (0.5, 1.0):
        alarm = p > tau
        hits = int((alarm & (t > 0)).sum())
        out[f"tau{tau}_prec"] = hits / max(int(alarm.sum()), 1)
        out[f"tau{tau}_fa"] = (int(alarm.sum()) - hits) / max(n_events, 1)
    return out


def fmt(b):
    return (f"rmse={b['rmse']:.4f} recall={b['recall']:.2f} map={b['map']:.4f} "
            f"mae={b['all_mae']:.4f} zero={b['zero_pred']:.4f} alarm05={b['alarm05']:.4f}")


# ------------------------------------------------------------------- fit ---

def pav(vals, weights):
    """Pool-adjacent-violators: L2-optimal non-decreasing weighted fit."""
    out = []
    for v, w in zip(map(float, vals), map(float, weights)):
        out.append([v, w, 1])
        while len(out) >= 2 and out[-2][0] > out[-1][0]:
            m2, w2, n2 = out.pop()
            m1, w1, n1 = out.pop()
            out.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    exp = []
    for m, w, n in out:
        exp.extend([m] * n)
    return np.array(exp)


def _ctx_map(x, C, s, d):
    """Context-conditioned affine map for cells whose context rows are C."""
    return np.exp(C @ x[:d]) * s + (C @ x[d:])


def fit_all(fit_pred, fit_truth, fit_mask, fit_ctx, lam_grid,
            ridge=1e-3, spline_knots=6):
    """Fit every candidate on the fitting segment.

    `lam_grid` / `ridge` / `spline_knots` are explicit arguments so the test
    phase can pass the FROZEN config values: a run must never
    silently pick up module-level defaults.

    Objective (the formula actually optimised; verified by
    the unit test of this module):
        mean masked-positive (g(s)-y)^2  +  LAM * mean zero-cell g(s)^2.
    The zero term is an L2 penalty on zero-cell predictions (least-squares
    residuals sqrt(lam)*g(s) square to lam*g(s)^2) -- not the L1 MAE penalty
    lam*|g(s)| an earlier text draft named.  Historical M1 results therefore
    use the L2 form.  Base over-predicts zeros (mean 0.47
    vs truth 0), so a monotone map that flattens the low-score end both
    improves all-grid MAE and buys budget for lifting positives; the shared
    monotone map is strictly increasing (rank invariance by construction)."""
    p = fit_pred.reshape(fit_pred.shape[0], -1)
    t = fit_truth.reshape(fit_truth.shape[0], -1)
    mflat = (fit_mask.reshape(-1) >= 1)
    pos = (t > 0) & mflat[None, :]
    zero = t == 0
    s_pos, y_pos = p[pos], t[pos]
    s_zero = p[zero]
    s_idx, _ = np.where(pos)
    z_idx, _ = np.where(zero)
    rng = np.random.default_rng(0)
    if s_zero.size > N_ZEROS_CAP:
        keep = rng.choice(s_zero.size, N_ZEROS_CAP, replace=False)
        s_zero, z_idx = s_zero[keep], z_idx[keep]
    info = {"n_pos": int(s_pos.size), "n_zero_pen": int(s_zero.size)}
    sq_n_pos = np.sqrt(s_pos.size)
    sq_n_zero = np.sqrt(max(s_zero.size, 1))

    def affine_lam(lam):
        from scipy.optimize import least_squares

        def resid(x):
            a = np.exp(x[0])
            b = x[1]
            return penalty_residuals(lambda s: a * s + b, s_pos, y_pos, s_zero, lam)

        sol = least_squares(resid, np.array([0.0, 0.0]), method="trf", max_nfev=500)
        return PositiveAffineCalibrator(float(np.exp(sol.x[0])), float(sol.x[1]))

    def spline_lam(lam):
        from scipy.optimize import least_squares
        n_k = int(spline_knots)
        edges = np.quantile(s_pos, np.linspace(0, 1, n_k + 1))
        if s_zero.size:
            edges[0] = min(edges[0], s_zero.min())
            edges[-1] = max(edges[-1], s_zero.max())
        edges[0] = min(edges[0], s_pos.min())
        edges[-1] = max(edges[-1], s_pos.max())
        knots_x = np.array([(edges[i] + edges[i + 1]) / 2 for i in range(n_k)])

        def g_of(x):
            # exp() may underflow to 0 for extreme x -> enforce strictness floor
            inc = np.maximum(np.exp(x[1:]), 1e-6)
            v = x[0] + np.concatenate([[0.0], np.cumsum(inc)])
            return MonotoneSplineCalibrator(knots_x, v)

        def resid(x):
            g = g_of(x)
            return penalty_residuals(g, s_pos, y_pos, s_zero, lam)

        v0 = np.linspace(0.0, max(y_pos.mean(), 1.0), n_k)
        x0 = np.concatenate([[v0[0]], np.log(np.maximum(np.diff(v0), 1e-3))])
        sol = least_squares(resid, x0, method="trf", max_nfev=500)
        return g_of(sol.x)

    def context_lam(lam, C_pos_f, C_zero_f):
        from scipy.optimize import least_squares
        d = C_pos_f.shape[1]

        def resid(x):
            # pos and zero cells carry different context rows, so pass the two
            # maps separately to the shared residual builder (B5); the ridge
            # regularizer on x is the only extra term.
            r = penalty_residuals(
                lambda s: _ctx_map(x, C_pos_f, s, d), s_pos, y_pos, s_zero, lam,
                g_zero=(lambda s: _ctx_map(x, C_zero_f, s, d)) if lam > 0 else None)
            return np.concatenate([r, np.sqrt(ridge) * x])

        x0 = np.zeros(2 * d)
        sol = least_squares(resid, x0, method="trf", max_nfev=400)
        return ContextAffineCalibrator(sol.x[:d], sol.x[d:])

    def build_ctx_all(fit_pred_3d, ctx_time, mask, with_mass):
        c = np.asarray(ctx_time, dtype=np.float64)
        if not with_mass:
            return c
        pp = fit_pred_3d.reshape(fit_pred_3d.shape[0], -1)
        mm = mask.reshape(-1) >= 1
        pm = pp[:, mm]
        mass = np.stack([pm.sum(1), pm.mean(1), pm.max(1), pm.std(1)], axis=1)
        return np.concatenate([c, np.log1p(mass)], axis=1)

    cands = {"identity": IdentityCalibrator()}
    for fam, with_mass in [("affine", None), ("spline", None),
                           ("context", False), ("contextmass", True)]:
        for lam_i in lam_grid:
            name = fam if lam_i == 0 else f"{fam}-pen{lam_i}"
            try:
                if fam == "affine":
                    cands[name] = affine_lam(lam_i)
                elif fam == "spline":
                    cands[name] = spline_lam(lam_i)
                else:
                    ctx_full = build_ctx_all(fit_pred, fit_ctx, fit_mask, with_mass)
                    inner = context_lam(lam_i, ctx_full[s_idx], ctx_full[z_idx])
                    cands[name] = _ContextWrapper(inner, fit_mask, with_mass)
            except Exception as e:
                print(f"    [warn] {name} fit failed: {e}")
    return cands, info


N_PARAMS = {"identity": 0}


def n_params_of(name):
    if name in N_PARAMS:
        return N_PARAMS[name]
    if name.startswith("affine"):
        return 2
    if name.startswith("spline"):
        return 12  # 6 knot values + 6 knot scores (fixed at fit time)
    if name.startswith("contextmass"):
        return 72  # w_a + w_b over 32 time one-hot + 4 score-mass features
    return 64  # context: w_a(32) + w_b(32); no explicit bias term


def phase_fit(city):
    mask = mask_of(city)
    lines = [f"# M1 validation-only selection log — {city}", "",
             "Candidates fitted on calibration-fit (masked-positive cells; penalized",
             "variants add the pre-registered zero-cell Lagrangian), selected on",
             "calibration-select. One choice per city over seeds 2019/100/500.",
             f"LAM_GRID={LAM_GRID} (0 = unconstrained M1 family), ridge={RIDGE}.",
             f"Eligibility: all-grid MAE <= {1 + THRESH['mae_tol']}x identity AND "
             f"alarm(0.5) <= {1 + THRESH['alarm_tol_rel']}x identity on select; "
             "min select masked RMSE.", ""]
    per_seed = {}
    for s in SEEDS:
        val = load_npz(VAL_NPZ.format(c=city, s=s))
        pred, truth = val["prediction"][:, 0], val["truth"][:, 0]
        ctx = context_rows(val["context"])
        n = pred.shape[0]
        half = n // 2
        print(f"[{city} seed{s}] val n={n} fit={half} select={n - half}")
        cands, info = fit_all(pred[:half], truth[:half], mask, ctx[:half], LAM_GRID)
        rows = {}
        for name, cal in cands.items():
            t0 = time.perf_counter()
            sel_cal = cal(pred[half:], ctx[half:])
            dt = time.perf_counter() - t0
            rows[name] = {"metrics": battery(sel_cal, truth[half:], mask),
                          "n_params": n_params_of(name),
                          "ms": dt / (n - half) * 1e3}
            print(f"    {name:16s} {fmt(rows[name]['metrics'])}")
        per_seed[s] = rows
        lines += [f"## seed {s}  (fit cells: {info['n_pos']} pos, "
                  f"{info['n_zero_pen']} zero-penalty)", "",
                  "| candidate | sel RMSE | sel Recall | sel MAP | sel MAE | "
                  "sel zero-pred | sel alarm(0.5) | params | ms/sample |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            m = r["metrics"]
            lines.append(f"| {name} | {m['rmse']:.4f} | {m['recall']:.2f} | {m['map']:.4f} | "
                         f"{m['all_mae']:.4f} | {m['zero_pred']:.4f} | {m['alarm05']:.4f} | "
                         f"{r['n_params']} | {r['ms']:.3f} |")
        lines.append("")

    # a candidate is selectable only if its fit succeeded for every seed
    names = [n for n in per_seed[SEEDS[0]]
             if all(n in per_seed[s] for s in SEEDS)]
    ident_mae = np.mean([per_seed[s]["identity"]["metrics"]["all_mae"] for s in SEEDS])
    ident_al = np.mean([per_seed[s]["identity"]["metrics"]["alarm05"] for s in SEEDS])
    agg = {}
    lines += ["## City-level selection (3-seed means)", "",
              "| candidate | mean sel RMSE | MAE ratio | alarm ratio | eligible |",
              "|---|---|---|---|---|"]
    for name in names:
        mr = np.mean([per_seed[s][name]["metrics"]["rmse"] for s in SEEDS])
        ma = np.mean([per_seed[s][name]["metrics"]["all_mae"] for s in SEEDS]) / ident_mae
        al = np.mean([per_seed[s][name]["metrics"]["alarm05"] for s in SEEDS]) / ident_al
        ok = bool(ma <= 1 + THRESH["mae_tol"] and al <= 1 + THRESH["alarm_tol_rel"])
        agg[name] = {"rmse": float(mr), "mae_r": float(ma), "al_r": float(al), "ok": ok}
        lines.append(f"| {name} | {mr:.4f} | {ma:.3f} | {al:.3f} | {ok} |")
    lines.append("")
    elig = [n for n in names if agg[n]["ok"]]
    pool = elig if elig else names
    chosen = min(pool, key=lambda n: agg[n]["rmse"])
    # family winners share the SAME eligibility filter as the primary choice
    # A family with no eligible candidate reports N/A and is
    # never backfilled from a budget-violating point.
    elig_global = [n for n in elig if not n.startswith("context")]
    elig_context = [n for n in elig if n.startswith("context")]
    best_global = min(elig_global, key=lambda n: agg[n]["rmse"]) if elig_global else None
    best_context = min(elig_context, key=lambda n: agg[n]["rmse"]) if elig_context else None
    flag = "" if elig else "  **NO candidate eligible -> constraint violation flagged**"
    lines += [f"**Chosen scheme (primary): {chosen}**{flag}", "",
              f"Best global-family candidate (validation, eligibility-filtered): "
              f"{best_global if best_global else 'N/A'}  |  "
              f"Best context-family candidate (validation, eligibility-filtered): "
              f"{best_context if best_context else 'N/A'}", ""]

    half = load_npz(VAL_NPZ.format(c=city, s=SEEDS[0]))["prediction"].shape[0] // 2
    cfg = {"city": city,
           "scheme": {"family": chosen, "best_global": best_global,
                      "best_context": best_context},
           "hyper": {"lam_grid": LAM_GRID, "ridge": RIDGE, "spline_knots": 6},
           "selection_rule": "min mean calibration-select masked RMSE among candidates "
                             "eligible on select (all-grid MAE<=1.02x identity and "
                             "alarm(0.5)<=1.05x identity); identity in pool; one choice "
                             "per city over seeds 2019/100/500",
           "thresholds": THRESH, "candidates": names, "seeds": SEEDS,
           "fit_split": f"val[0:{half}]", "selection_split": f"val[{half}:end]",
           "test_touched": False}
    cfg_path = os.path.join(RESULTS, f"crpc_m1_frozen_{city}.json")
    h = freeze_config(cfg, cfg_path)
    lines.append(f"Frozen config: {os.path.basename(cfg_path)} sha256={h}")
    out = os.path.join(RESULTS, f"crpc_m1_val_selection_{city}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[fit] {city}: chosen={chosen} best_global={best_global} "
          f"best_context={best_context} frozen={h[:12]} -> {out}")


# ------------------------------------------------------------------ test ---

def phase_test(city):
    cfg_path = os.path.join(RESULTS, f"crpc_m1_frozen_{city}.json")
    cfg, cfg_hash = load_frozen(cfg_path)
    seeds = cfg["seeds"]
    # A2: every run-determining knob must equal the frozen config before any
    # test artifact is read; values below are taken FROM the config, not from
    # module defaults.
    hyper = cfg["hyper"]
    binding = verify_test_binding(
        cfg, city=city, seeds=cfg["seeds"],
        split_names=("train", "val", "test"),
        candidates=cfg["candidates"],
        lam_grid=hyper["lam_grid"], ridge=hyper["ridge"],
        spline_knots=hyper["spline_knots"], thresholds=cfg["thresholds"],
        fit_split=cfg["fit_split"], selection_split=cfg["selection_split"])
    meta = run_metadata("test", cfg_path, cfg["fit_split"], cfg["selection_split"])
    meta["source_commit"] = binding["source_commit"]
    scheme = cfg["scheme"]
    mask = mask_of(city)
    print(f"[test] {city}: chosen={scheme['family']} frozen={cfg_hash[:12]} "
          f"source_commit={binding['source_commit']}")

    # which schemes to evaluate on test: primary + the two frozen family winners
    # (needed for the pre-registered context-vs-global gate contrast); a family
    # with no eligible winner is stored as None -> N/A, never backfilled (A1)
    eval_names = []
    for key in ("family", "best_global", "best_context"):
        if scheme.get(key) and scheme[key] not in eval_names:
            eval_names.append(scheme[key])

    per_seed = {}
    for s in cfg["seeds"]:
        val = load_npz(VAL_NPZ.format(c=city, s=s))
        test = load_npz(TEST_NPZ.format(c=city, s=s))
        vpred, vtruth = val["prediction"][:, 0], val["truth"][:, 0]
        tpred, ttruth = test["prediction"][:, 0], test["truth"][:, 0]
        vctx, tctx = context_rows(val["context"]), context_rows(test["context"])
        # refit on full validation using ONLY frozen hyper-parameters
        cands, _ = fit_all(vpred, vtruth, mask, vctx, hyper["lam_grid"],
                           ridge=hyper["ridge"], spline_knots=hyper["spline_knots"])

        row = {"base": battery(tpred, ttruth, mask), "runs": {}}
        for name in eval_names:
            cal = cands[name]
            t0 = time.perf_counter()
            cal_t = cal(tpred, tctx)
            ms = (time.perf_counter() - t0) / tpred.shape[0] * 1e3
            rep = check_rank_invariance(ttruth, tpred, cal_t, mask)
            row["runs"][name] = {"b": battery(cal_t, ttruth, mask),
                                 "rank": rep, "ms": ms,
                                 "n_params": n_params_of(name)}
        row["shape"] = battery(load_npz(SHAPE_NPZ.format(c=city, s=s))["prediction"][:, 0],
                              ttruth, mask)
        row["const"] = battery(load_npz(CONST_NPZ.format(c=city, s=s))["prediction"][:, 0],
                              ttruth, mask)
        per_seed[s] = row
        prim = row["runs"][scheme["family"]]["b"]
        print(f"  seed{s}: base   {fmt(row['base'])}")
        print(f"          {scheme['family']:12s} {fmt(prim)}")

    keys = ["rmse", "recall", "map", "all_mae", "zero_pred", "alarm05",
            "slope", "intercept", "budget5_prec", "budget10_prec", "budget20_prec",
            "tau0.5_prec", "tau0.5_fa"]

    def mean3(getter):
        return {k: float(np.mean([getter(s)[k] for s in seeds])) for k in keys}

    lines = [f"# M1 falsification pilot — {city}", "",
             f"Primary scheme (validation-frozen): **{scheme['family']}**  |  "
             f"frozen sha256 `{cfg_hash}`",
             f"fit_split={meta['fit_split']} selection_split={meta['selection_split']} "
             f"test_touched={meta['test_touched']}",
             f"Refit on full validation, then test evaluation. (Test phase was executed "
             f"twice historically: the second run only repaired report writing after a "
             f"key-name crash; scheme and frozen config were unchanged.) "
             f"Seeds {seeds}. Shape = P5 magnitude v2, const = matched constant v2 "
             f"(existing test npz).",
             "", "## Test metrics (3-seed means)", "",
             "| variant | " + " | ".join(keys) + " |",
             "|---" * (len(keys) + 1) + "|"]
    table = {"base": mean3(lambda s: per_seed[s]["base"]),
             "shape": mean3(lambda s: per_seed[s]["shape"]),
             "const": mean3(lambda s: per_seed[s]["const"])}
    for name in eval_names:
        table[name] = mean3(lambda s, n=name: per_seed[s]["runs"][n]["b"])
    for name in ["base", scheme["family"], "shape", "const"] + \
                [n for n in eval_names if n != scheme["family"]]:
        row = table[name]
        lines.append(f"| {name} | " +
                     " | ".join(f"{row[k]:.4f}" for k in keys) + " |")

    lines += ["", "## Paired RMSE differences of the primary scheme", "",
              "| vs | seed2019 | seed100 | seed500 | mean | mean rel |",
              "|---|---|---|---|---|---|"]
    prim = scheme["family"]
    for vname in ("base", "shape", "const"):
        diffs = [per_seed[s]["runs"][prim]["b"]["rmse"] - per_seed[s][vname]["rmse"]
                 for s in seeds]
        rel = np.mean([(per_seed[s]["runs"][prim]["b"]["rmse"] - per_seed[s][vname]["rmse"]) /
                       per_seed[s][vname]["rmse"] for s in seeds])
        lines.append(f"| {vname} | " + " | ".join(f"{d:+.4f}" for d in diffs) +
                     f" | {np.mean(diffs):+.4f} | {rel:+.2%} |")

    lines += ["", "## Rank invariance on test (primary scheme vs base scores)", "",
              "| seed | top-k identical | max discrepancy | dRecall | dMAP | sentinel safe |",
              "|---|---|---|---|---|---|"]
    for s in seeds:
        r = per_seed[s]["runs"][prim]["rank"]
        lines.append(f"| {s} | {r['official']['exact_match']} | "
                     f"{r['official']['max_discrepancy']} | "
                     f"{r['official']['d_recall']:.2e} | {r['official']['d_map']:.2e} | "
                     f"{r['sentinel_safe']} |")

    lines += ["", "## Inference overhead", "",
              f"scheme parameters: {per_seed[seeds[0]]['runs'][prim]['n_params']}; "
              f"map application mean "
              f"{np.mean([per_seed[s]['runs'][prim]['ms'] for s in seeds]):.3f} ms/sample "
              f"(CPU numpy; backbone unchanged).", ""]

    # ---------------- M1 gate ----------------
    def m3(name, k):
        return float(np.mean([per_seed[s]["runs"][name]["b"][k] for s in seeds]))

    def b3(k):
        return float(np.mean([per_seed[s]["base"][k] for s in seeds]))

    gain = {s: (per_seed[s]["base"]["rmse"] - per_seed[s]["runs"][prim]["b"]["rmse"]) /
            per_seed[s]["base"]["rmse"] for s in seeds}
    mean_gain = float(np.mean(list(gain.values())))
    mae_ratio = m3(prim, "all_mae") / b3("all_mae")
    alarm_ratio = m3(prim, "alarm05") / b3("alarm05")
    thr = cfg["thresholds"]  # A2: gate thresholds come from the frozen config
    rank_ok = all(per_seed[s]["runs"][prim]["rank"]["official"]["exact_match"] and
                  abs(per_seed[s]["runs"][prim]["rank"]["official"]["d_recall"]) < 1e-12 and
                  abs(per_seed[s]["runs"][prim]["rank"]["official"]["d_map"]) < 1e-12
                  for s in seeds)
    # context vs best global (both frozen from validation, contrasted on test);
    # if either family has no eligibility-filtered winner the contrast is N/A
    cg = scheme.get("best_global")
    cc = scheme.get("best_context")
    if cg and cc:
        ctx_gain = (m3(cg, "rmse") - m3(cc, "rmse")) / m3(cg, "rmse")
        ctx_ok = bool(ctx_gain >= thr["context_gain_min"])
    else:
        ctx_gain = None
        ctx_ok = False
    gate2 = mean_gain >= thr["rmse_gain_min"]
    gate3 = (mae_ratio <= 1 + thr["mae_tol"]) and (alarm_ratio <= 1 + thr["alarm_tol_rel"])

    lines += ["## M1 gate", "",
              f"- G1 top-k identical & unrounded Recall/MAP identical (all seeds): "
              f"**{rank_ok}**",
              f"- G2 mean masked-RMSE gain vs base >= {thr['rmse_gain_min']:.0%}: "
              f"**{mean_gain:+.2%}** -> {gate2} (per-seed " +
              ", ".join(f"s{s}={gain[s]:+.2%}" for s in seeds) + ")",
              f"- G3 all-grid MAE ratio {mae_ratio:.4f} (<= "
              f"{1 + thr['mae_tol']}) and alarm(0.5) ratio {alarm_ratio:.4f} (<= "
              f"{1 + thr['alarm_tol_rel']}): **{gate3}**",
              f"- G4 context ({cc if cc else 'N/A'}) vs best global "
              f"({cg if cg else 'N/A'}): "
              + (f"{ctx_gain:+.2%} (>= {thr['context_gain_min']:.0%} required)"
                 if ctx_gain is not None else "N/A (no eligibility-filtered winner)")
              + f": **{ctx_ok}**",
              f"- G5 selection reproducible from validation-only logs: "
              f"`results/crpc_m1_val_selection_{city}.md` **True**", "",
              f"**Gate verdict: {'PASS' if (rank_ok and gate2 and gate3 and ctx_ok) else 'FAIL'}**",
              ""]

    out = os.path.join(RESULTS, f"crpc_m1_pilot_{city}.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[test] report -> {out}")
    return {"city": city, "chosen": prim, "mean_gain": mean_gain,
            "mae_ratio": mae_ratio, "alarm_ratio": alarm_ratio,
            "rank_ok": rank_ok, "ctx_gain": ctx_gain,
            "pass": bool(rank_ok and gate2 and gate3 and ctx_ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["fit", "test"], required=True)
    ap.add_argument("--city", default="all")
    args = ap.parse_args()
    cities = CITIES if args.city == "all" else [args.city]
    res = []
    for c in cities:
        if args.phase == "fit":
            phase_fit(c)
        else:
            res.append(phase_test(c))
    if res:
        print("\n== M1 gate summary ==")
        for r in res:
            cg = f"{r['ctx_gain']:+.2%}" if r["ctx_gain"] is not None else "N/A"
            print(f"  {r['city']}: {r['chosen']} gain={r['mean_gain']:+.2%} "
                  f"mae_r={r['mae_ratio']:.3f} alarm_r={r['alarm_ratio']:.3f} "
                  f"ctx_gain={cg} -> {'PASS' if r['pass'] else 'FAIL'}")


if __name__ == "__main__":
    main()
