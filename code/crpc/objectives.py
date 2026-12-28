"""Single source of truth for the CRPC/CMRF penalized-fit objective.

Objective (historical M1 form, L2 zero penalty):
    mean masked-positive (g(s)-y)^2  +  LAM * mean zero-cell g(s)^2

`penalty_residuals` builds the least-squares residual vector whose squared sum
equals that objective; `objective_value` recomputes the formula directly from a
map.  m1_pilot.py's candidate fitters and its unit test both import these
functions, so the algebra cannot silently drift from the implementation (B5).
"""
import numpy as np

EPS = 1e-12


def objective_value(g, s_pos, y_pos, s_zero, lam):
    """Direct evaluation of the documented objective for a map g."""
    mse = float(np.mean((g(s_pos) - y_pos) ** 2))
    pen = float(np.mean(np.asarray(g(s_zero), dtype=np.float64) ** 2))
    return mse + lam * pen


def objective_value_l1_reference(g, s_pos, y_pos, s_zero, lam):
    """The L1 form an earlier text draft named (lam*mean|g|).  Kept only so
    tests can assert it differs from the implemented L2 form; never used in
    fitting."""
    mse = float(np.mean((g(s_pos) - y_pos) ** 2))
    pen = float(np.mean(np.abs(np.asarray(g(s_zero), dtype=np.float64))))
    return mse + lam * pen


def penalty_residuals(g, s_pos, y_pos, s_zero, lam, eps=EPS, g_zero=None):
    """Least-squares residuals of the objective above for one candidate map.

    Squared sum equals objective_value(g, ...) up to the smooth-abs eps:
        [ (g(s_pos)-y_pos)/sqrt(n_pos) ;
          sqrt(lam)*sqrt(g(s_zero)^2+eps)/sqrt(n_zero) ]      (lam > 0)

    `g_zero` optionally maps zero-cell scores with a different (per-sample
    context) map; it defaults to `g` (shared map).  The residual LAYOUT lives
    only here -- callers and tests must not re-derive it.
    """
    s_pos = np.asarray(s_pos, dtype=np.float64)
    y_pos = np.asarray(y_pos, dtype=np.float64)
    s_zero = np.asarray(s_zero, dtype=np.float64)
    gz_fn = g_zero if g_zero is not None else g
    n_pos = max(s_pos.size, 1)
    parts = [(np.asarray(g(s_pos), dtype=np.float64) - y_pos) / np.sqrt(n_pos)]
    if lam > 0 and s_zero.size:
        gz = np.asarray(gz_fn(s_zero), dtype=np.float64)
        parts.append(np.sqrt(lam) * np.sqrt(gz * gz + eps) /
                     np.sqrt(max(s_zero.size, 1)))
    return np.concatenate(parts)


def residual_ss_from_map(g, s_pos, y_pos, s_zero, lam, eps=EPS):
    """Sum of squared residuals (the exact quantity least_squares minimises)."""
    return float(np.sum(penalty_residuals(g, s_pos, y_pos, s_zero, lam, eps) ** 2))
