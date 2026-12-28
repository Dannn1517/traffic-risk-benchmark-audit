"""CRPC calibration-head family.

Every map is shared across all grid cells of one sample and strictly increasing
in the score, so within-sample pairwise order (and therefore the official top-k
ranking inside the risk mask) is preserved exactly.  Output non-negativity must
NOT be enforced by hard clipping (it creates ties); callers that need it should
use a strictly increasing soft map whose range stays non-negative.

Family order (low complexity first):
  identity            g(s) = s
  positive affine     g(s) = a*s + b,  a = exp(theta) > 0
  monotone spline     strictly monotone piecewise-linear (M1 fits it)
  context affine      a_t, b_t = h(c_t)  (M1 fits it)

M0 only exercises identity and positive affine; fitting for the spline and the
context-conditioned variants lands with M1.
"""
import numpy as np


class IdentityCalibrator:
    name = "identity"

    def __call__(self, scores, context=None):
        return np.asarray(scores, dtype=np.float64)


class PositiveAffineCalibrator:
    """g(s) = a*s + b with strictly positive slope a = exp(theta)."""

    name = "positive-affine"

    def __init__(self, a=1.0, b=0.0):
        a = float(a)
        if not a > 0:
            raise ValueError("slope a must be strictly positive, got %r" % a)
        self.a, self.b = a, float(b)

    def __call__(self, scores, context=None):
        return self.a * np.asarray(scores, dtype=np.float64) + self.b


def fit_positive_affine(scores, targets):
    """Least-squares fit of g(s)=a*s+b on (score, target) pairs.

    The unconstrained OLS slope is used when it is positive; otherwise the slope
    falls back to a small positive value and only the intercept is fitted (a
    strictly increasing map is required for the rank-preservation guarantee).
    """
    s = np.asarray(scores, dtype=np.float64).ravel()
    y = np.asarray(targets, dtype=np.float64).ravel()
    if s.shape != y.shape or s.size == 0:
        raise ValueError("scores and targets must be non-empty and same shape")
    s_mean, y_mean = s.mean(), y.mean()
    var = ((s - s_mean) ** 2).sum()
    if var <= 0:
        return PositiveAffineCalibrator(a=1.0, b=float(y_mean - s_mean))
    slope = ((s - s_mean) * (y - y_mean)).sum() / var
    if slope > 0:
        return PositiveAffineCalibrator(a=float(slope), b=float(y_mean - slope * s_mean))
    return PositiveAffineCalibrator(a=1e-3, b=float(y_mean - 1e-3 * s_mean))


class MonotoneSplineCalibrator:
    """Strictly monotone piecewise-linear map (3--5 knots), for M1.

    Knot values are parameterized as cumulative softplus increments so the map
    is strictly increasing by construction.  `fit` lands with M1; M0 only keeps
    the forward map for rank-invariance tests.
    """

    name = "monotone-spline"

    def __init__(self, knot_scores, knot_values):
        ks = np.asarray(knot_scores, dtype=np.float64)
        kv = np.asarray(knot_values, dtype=np.float64)
        if ks.ndim != 1 or ks.shape != kv.shape or ks.size < 2:
            raise ValueError("need >=2 knots with matching shapes")
        if not np.all(np.diff(ks) > 0):
            raise ValueError("knot scores must be strictly increasing")
        if not np.all(np.diff(kv) > 0):
            raise ValueError("knot values must be strictly increasing "
                             "(strict monotonicity is the rank-preservation contract)")
        self.knot_scores, self.knot_values = ks, kv

    def __call__(self, scores, context=None):
        s = np.asarray(scores, dtype=np.float64)
        flat = s.ravel()
        out = np.interp(flat, self.knot_scores, self.knot_values)
        # np.interp clamps outside the knot range, which would collapse all
        # out-of-range scores onto one value (ties can change the top-k set).
        # Linear extrapolation with the end segment slopes keeps the map
        # strictly increasing everywhere.
        left_slope = ((self.knot_values[1] - self.knot_values[0]) /
                      (self.knot_scores[1] - self.knot_scores[0]))
        right_slope = ((self.knot_values[-1] - self.knot_values[-2]) /
                       (self.knot_scores[-1] - self.knot_scores[-2]))
        lo = flat < self.knot_scores[0]
        hi = flat > self.knot_scores[-1]
        out[lo] = self.knot_values[0] + (flat[lo] - self.knot_scores[0]) * left_slope
        out[hi] = self.knot_values[-1] + (flat[hi] - self.knot_scores[-1]) * right_slope
        return out.reshape(s.shape)


class ContextAffineCalibrator:
    """a_t, b_t = h(c_t): per-sample affine with slope exp(theta_t) > 0.

    The context vector c_t must come from information available at prediction
    time (e.g. the sample's one-hot time features), never from future labels.
    """

    name = "context-affine"

    def __init__(self, w_a, w_b):
        self.w_a = np.asarray(w_a, dtype=np.float64)
        self.w_b = np.asarray(w_b, dtype=np.float64)

    def __call__(self, scores, context):
        s = np.asarray(scores, dtype=np.float64)
        c = np.asarray(context, dtype=np.float64)
        theta = (c * self.w_a).sum(-1)
        b = (c * self.w_b).sum(-1)
        a = np.exp(theta)
        # broadcast per-sample slope/intercept over the grid cells
        shape = (-1,) + (1,) * (s.ndim - 1)
        return a.reshape(shape) * s + b.reshape(shape)
