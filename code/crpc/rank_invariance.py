"""Rank-preservation invariance machinery for the CRPC calibration head.

Contract: any map shared across all cells of one sample and
strictly increasing in the score preserves the within-sample pairwise order,
hence the top-k set and Recall/MAP inside the risk mask.  Two ranking
implementations must be checked:

  * the official upstream one, which pushes out-of-mask cells down with a
    finite -1000 sentinel (lib.metrics.Recall/MAP) -- the guarantee holds only
    when calibrated values stay in a range where the sentinel still excludes
    out-of-mask cells;
  * an explicit-mask reference that ranks only inside the mask.

The helpers here compute top-k indices per sample (in ranked order, like the
official dict-sorted list) and the largest rank discrepancy between two score
tensors, so tests can assert exact index equality and measure perturbation
size.  Metric recomputation uses the upstream functions verbatim where
available, and a self-contained fallback otherwise.
"""
import os
import sys

import numpy as np

UPSTREAM = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..",
                                        "upstream", "MG-STNET", "MG-STNET"))
if UPSTREAM not in sys.path:
    sys.path.insert(0, UPSTREAM)


def official_topk_indices(scores, n_positive, region_mask):
    """Per-sample top-k indices exactly as upstream lib.metrics.get_top.

    scores: (n, W, H) or (n, 1, W, H); n_positive: list/array of k per sample;
    region_mask: (W, H) with >=1 meaning inside mask.  Cells outside the mask
    are pushed by -1000 first (the official sentinel), then all 400 cells are
    ranked.  Ties keep insertion (flat-index) order like the upstream dict.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim >= 3:
        s = s.reshape(s.shape[0], -1)
    if s.ndim != 2:
        raise ValueError("scores must be (n, W*H) or (n, 1, W, H)")
    offset = np.where(np.asarray(region_mask) >= 1, 0.0, -1000.0).reshape(-1)
    tmp = s + offset
    out = []
    for i in range(tmp.shape[0]):
        k = int(n_positive[i])
        # stable descending sort == sorted(dict.items(), key=value, reverse=True)
        order = np.argsort(-tmp[i], kind="stable")[:k]
        out.append(order.tolist())
    return out


def explicit_mask_topk_indices(scores, n_positive, region_mask):
    """Reference ranking restricted to cells inside the risk mask."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim >= 3:
        s = s.reshape(s.shape[0], -1)
    inside = np.where(np.asarray(region_mask).reshape(-1) >= 1)[0]
    out = []
    for i in range(s.shape[0]):
        k = int(n_positive[i])
        sub = s[i, inside]
        order = np.argsort(-sub, kind="stable")[:k]
        out.append(inside[order].tolist())
    return out


def n_positive_cells(truth, region_mask):
    """Per-sample positive-cell count inside the mask (official nonzero_num).

    The official code adds the -1000 sentinel to the truth as well before
    counting, which zeroes out out-of-mask cells for any realistic count range.
    """
    y = np.asarray(truth, dtype=np.float64)
    if y.ndim >= 3:
        y = y.reshape(y.shape[0], -1)
    offset = np.where(np.asarray(region_mask) >= 1, 0.0, -1000.0).reshape(-1)
    return (y + offset > 0).sum(axis=1).astype(int)


def max_rank_discrepancy(order_a, order_b):
    """Largest per-sample symmetric difference size between two ranked lists."""
    worst = 0
    for a, b in zip(order_a, order_b):
        sa, sb = set(a), set(b)
        worst = max(worst, len(sa ^ sb))
    return worst


def recall_map_from_indices(true_idx, pred_idx):
    """Recall (%) and MAP from ranked index lists (official formulas)."""
    hit_sum, n_true_total, ap_sum = 0, 0, 0
    for t_list, p_list in zip(true_idx, pred_idx):
        n_true_total += len(t_list)
        hits, sum_precs = 0, 0.0
        for n, idx in enumerate(p_list):
            if idx in t_list:
                hits += 1
                sum_precs += hits / (n + 1.0)
        ap_sum += (sum_precs / len(t_list)) if (hits > 0 and t_list) else 0.0
        hit_sum += len([v for v in t_list if v in set(p_list)])
    recall = hit_sum / n_true_total * 100 if n_true_total else 0.0
    mean_ap = ap_sum / len(true_idx) if len(true_idx) else 0.0
    return recall, mean_ap


def evaluate_ranking(truth, pred, region_mask, mode="official"):
    """Recall/MAP under the chosen ranking implementation, unrounded."""
    k = n_positive_cells(truth, region_mask)
    topk = official_topk_indices if mode == "official" else explicit_mask_topk_indices
    true_idx = topk(truth, k, region_mask)
    pred_idx = topk(pred, k, region_mask)
    recall, mean_ap = recall_map_from_indices(true_idx, pred_idx)
    return recall, mean_ap, true_idx, pred_idx


def check_rank_invariance(truth, pred_base, pred_cal, region_mask):
    """Full invariance report of a calibrated score tensor vs its base.

    Returns a dict with, for both ranking implementations:
      exact_match          -- per-sample top-k index lists identical
      max_discrepancy      -- symmetric-difference size of top-k sets
      recall/map delta     -- unrounded metric deltas (cal - base)
    plus the sentinel safety margin: the smallest gap between any in-mask
    calibrated value and any (out-of-mask calibrated value - 1000), i.e. how
    much headroom remains before the official -1000 sentinel stops excluding
    out-of-mask cells.
    """
    report = {}
    for mode in ("official", "explicit-mask"):
        r0, m0, t0, p0 = evaluate_ranking(truth, pred_base, region_mask, mode)
        r1, m1, t1, p1 = evaluate_ranking(truth, pred_cal, region_mask, mode)
        report[mode] = {
            "exact_match": p0 == p1,
            "max_discrepancy": max_rank_discrepancy(p0, p1),
            "recall_base": r0, "recall_cal": r1, "d_recall": r1 - r0,
            "map_base": m0, "map_cal": m1, "d_map": m1 - m0,
            "true_topk_match": t0 == t1,
        }

    cal = np.asarray(pred_cal, dtype=np.float64)
    if cal.ndim >= 3:
        cal = cal.reshape(cal.shape[0], -1)
    in_mask = np.asarray(region_mask).reshape(-1) >= 1
    in_vals = cal[:, in_mask]
    out_vals = cal[:, ~in_mask]
    if out_vals.size:
        margin = float(in_vals.min() - (out_vals.max() - 1000.0))
        report["sentinel_margin"] = margin
        report["sentinel_safe"] = bool(margin > 0)
    else:
        report["sentinel_margin"] = float("inf")
        report["sentinel_safe"] = True
    return report
