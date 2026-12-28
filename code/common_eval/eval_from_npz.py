"""Recompute RMSE / Recall / MAP from the prediction npz files shipped in the
MG-STNET repo (results/*.npz), using the upstream evaluation code verbatim.

This is a CPU-only protocol check: it confirms that our understanding of the
evaluation (risk-mask RMSE, top-k Recall, MAP) matches the code that produced
the paper tables, and identifies which paper seed each npz corresponds to.

Run: python code/common_eval/eval_from_npz.py
"""
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPSTREAM_MGSTNET = os.path.join(REPO_ROOT, "upstream", "MG-STNET", "MG-STNET")
sys.path.insert(0, UPSTREAM_MGSTNET)

from lib.metrics import mask_evaluation_np  # noqa: E402
from lib.dataloader import get_mask  # noqa: E402

RESULTS_DIR = os.path.join(UPSTREAM_MGSTNET, "results")

# Paper Table R1/R2 (docx: "Reporting confidence intervals ..."): seed -> (all-day RMSE, Recall%, MAP)
PAPER = {
    "GSNet-nyc": {100: (7.5838, 33.32, 0.1823), 500: (7.5148, 32.96, 0.1825),
                  1000: (7.5388, 33.88, 0.1868), 1500: (7.5471, 33.13, 0.1854),
                  2019: (7.6150, 33.16, 0.1786)},
    "MGSTN-NYC": {100: (7.1489, 33.22, 0.1816), 500: (7.0137, 34.08, 0.1876),
                  1000: (7.1595, 33.87, 0.1858), 1500: (7.0492, 33.78, 0.1870),
                  2019: (7.1288, 34.76, 0.1933)},
    "C-ViT-nyc": {100: (7.0799, 31.02, 0.1702), 500: (7.0875, 32.27, 0.1745),
                  1000: (6.9115, 32.50, 0.1833), 1500: (7.1718, 32.16, 0.1746),
                  2019: (7.0053, 33.86, 0.1875)},
    "GSNet-chicago": {100: (11.2496, 20.45, 0.0943), 500: (10.8845, 21.47, 0.1059),
                      1000: (11.2174, 17.77, 0.0705), 1500: (11.1431, 19.38, 0.0748),
                      2019: (10.8617, 19.80, 0.0843)},
    "MGSTN-chicago": {100: (9.1687, 22.24, 0.0967), 500: (9.4668, 22.18, 0.1051),
                      1000: (9.1154, 22.42, 0.0948), 1500: (9.0398, 21.82, 0.0961),
                      2019: (9.1195, 22.12, 0.0985)},
    "C-ViT-chicago": {100: (9.0152, 18.90, 0.0816), 500: (9.3244, 20.69, 0.0926),
                      1000: (9.4602, 20.16, 0.0921), 1500: (9.7179, 20.39, 0.0903),
                      2019: (9.4456, 20.93, 0.0980)},
}

# Paper Table R1/R2 high-frequency columns, seed 2019: (RMSE, Recall%, MAP)
PAPER_HIGH = {
    "GSNet-nyc": (6.7758, 34.15, 0.1767),
    "MGSTN-NYC": (6.4459, 35.58, 0.1869),
    "C-ViT-nyc": (6.2658, 34.46, 0.1802),
    "GSNet-chicago": (8.2382, 20.85, 0.1047),
    "MGSTN-chicago": (6.4882, 23.18, 0.1206),
    "C-ViT-chicago": (7.0350, 21.95, 0.1247),
}


def test_target_hours(city):
    """Hour-of-day of each test sample's target time, read from all_data one-hot.

    Test samples follow upstream `split_and_norm_data_time`: for the test split
    (start=int(T*0.8)), sample i has target time t = i + 672 (week_prior*days*24).
    npz sample order equals the (unshuffled) test loader order.
    """
    import pickle as pkl
    d = os.path.join(REPO_ROOT, "data", city, "all_data.pkl")
    with open(d, "rb") as f:
        all_data = pkl.load(f)
    T = all_data.shape[0]
    start = int(T * 0.8)
    n_test = T - start - 672  # == len(norm_data)-week_prior*days*day-pre_len+1 with pre_len=1
    hours = []
    for i in range(n_test):
        t = start + i + 672
        hours.append(int(np.argmax(all_data[t, 1:25, 0, 0])))
    return np.array(hours)


def main():
    out_lines = ["# Metric recomputation from results/*.npz", "",
                 "Uses upstream `lib.metrics.mask_evaluation_np` (risk-mask RMSE, top-k Recall, MAP).", "",
                 "## All-day (test set)", "",
                 "| npz | recomputed RMSE | Recall% | MAP | closest paper seed | paper (RMSE, Rec%, MAP) | match |",
                 "|---|---|---|---|---|---|---|"]
    hour_cache = {}
    hi_results = {}
    for name in ["MGSTN-NYC", "GSNet-nyc", "C-ViT-nyc", "MGSTN-chicago", "GSNet-chicago", "C-ViT-chicago"]:
        city = "chicago" if "chicago" in name.lower() else "nyc"
        mask = get_mask(os.path.join(REPO_ROOT, "data", city, "risk_mask.pkl"))
        d = np.load(os.path.join(RESULTS_DIR, f"{name}.npz"))
        pre, truth = d["prediction"], d["truth"]
        rmse, recall, mp = mask_evaluation_np(truth, pre, mask, 0)
        # find closest paper row
        best_seed, best_row, best_err = None, None, float("inf")
        for seed, (r, rc, m) in PAPER[name].items():
            err = abs(r - rmse) / r + abs(rc - recall) / rc + abs(m - mp) / m
            if err < best_err:
                best_seed, best_row, best_err = seed, (r, rc, m), err
        r, rc, m = best_row
        rel = f"{abs(r - rmse) / r * 100:.2f}% RMSE dev"
        out_lines.append(f"| {name} | {rmse:.4f} | {recall:.2f} | {mp:.4f} | {best_seed} | "
                         f"({r:.4f}, {rc:.2f}, {m:.4f}) | {rel} |")
        print(f"{name}: RMSE {rmse:.4f} Recall {recall:.2f}% MAP {mp:.4f} "
              f"-> closest paper seed {best_seed} ({rel})")

        # high-frequency subset (upstream high_fre_hour)
        if city not in hour_cache:
            hour_cache[city] = test_target_hours(city)
        hours = hour_cache[city]
        hi = np.isin(hours, [6, 7, 8, 15, 16, 17, 18])
        assert len(hours) == pre.shape[0], (len(hours), pre.shape[0])
        h_rmse, h_recall, h_map = mask_evaluation_np(truth[hi], pre[hi], mask, 0)
        hi_results[name] = (h_rmse, h_recall, h_map, int(hi.sum()))
        print(f"  high-frequency ({int(hi.sum())} samples): RMSE {h_rmse:.4f} "
              f"Recall {h_recall:.2f}% MAP {h_map:.4f}")

    out_lines += ["", "## High-frequency accident periods (target hour in {6,7,8,15,16,17,18})", "",
                  "| npz | #samples | RMSE | Recall% | MAP | paper seed 2019 (RMSE, Rec%, MAP) |",
                  "|---|---|---|---|---|---|"]
    for name, (h_rmse, h_recall, h_map, n) in hi_results.items():
        out_lines.append(f"| {name} | {n} | {h_rmse:.4f} | {h_recall:.2f} | {h_map:.4f} | "
                         f"{PAPER_HIGH.get(name, '-')} |")

    text = "\n".join(out_lines)
    out_path = os.path.join(REPO_ROOT, "results", "4.3_npz_metric_recomputation.md")
    with open(out_path, "w") as f:
        f.write(text + "\n")
    print("written:", out_path)


if __name__ == "__main__":
    main()
