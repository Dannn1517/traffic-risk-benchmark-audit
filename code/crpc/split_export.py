"""Split exporter: per-split inverse-scaled predictions with leakage metadata.

Wraps the upstream MG-STNET dataloader/model without touching upstream sources
Every split is exported with inverse-scaled prediction and
truth, sample id / absolute target time id, hour-of-day, and the per-sample
context vector c_t (the one-hot time features available at prediction time).

Protocol facts surfaced in the run report:
  * chronological 60/20/20 split with per-split warm-up of 672 steps
    (week_prior * 7 * 24) before the first usable sample of EACH split;
  * validation is re-split chronologically into calibration-fit (first half)
    and calibration-select (second half) -- never mixed, never random;
  * the test split may only be exported against a frozen config (hash-checked),
    and every output records fit_split / selection_split / test_touched.

Usage (CPU smoke):
  python code/crpc/split_export.py --city nyc \
      --weights <CKPT_DIR>/mgstnet_nyc_seed2019.pth \
      --splits val --out-prefix crpc_smoke_nyc
"""
import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPSTREAM = os.path.join(REPO_ROOT, "upstream", "MG-STNET", "MG-STNET")
sys.path.insert(0, UPSTREAM)
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmark", "adapters"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

import torch  # noqa: E402

from lib.dataloader import (normal_and_generate_dataset_time, get_mask,  # noqa: E402
                            get_grid_node_map_maxtrix)
import model.MGSTNET as _mg  # noqa: E402
import types  # noqa: E402

# shipped checkpoints were pickled as model.M2STN.M2STN; alias (same shim as
# eval_checkpoint_cpu) so torch.load works without editing upstream sources
_shim = types.ModuleType("model.M2STN")
for _n in ["Embedding", "Nconv", "Linear", "AdaptiveGCN", "gatedFusion",
           "STGeoModule", "STSemModule"]:
    setattr(_shim, _n, getattr(_mg, _n))
_shim.M2STN = _mg.MGSTNET
sys.modules["model.M2STN"] = _shim

from frozen_config import run_metadata  # noqa: E402

RECENT_PRIOR, WEEK_PRIOR, PRE_LEN = 3, 4, 1
WARMUP = WEEK_PRIOR * 7 * 24  # 672 steps of history before the first sample
N_CHANNELS = {"nyc": 48, "chicago": 41}
CTX_CHANNELS = {"nyc": [0, 46, 47], "chicago": [0, 39, 40]}  # graph-feature channels

_all_data_cache = {}


def all_data(city):
    """all_data.pkl is ~1 GB raw; load once per process."""
    if city not in _all_data_cache:
        import pickle as pkl
        d = os.path.join(REPO_ROOT, "data", city,
                         "all_data.pkl")
        _all_data_cache[city] = pkl.load(open(d, "rb"))
    return _all_data_cache[city]


def split_layout(city):
    """Static split arithmetic, shared by exporter and tests (no model needed)."""
    T = all_data(city).shape[0]
    train_line, valid_line = int(T * 0.6), int(T * 0.8)
    n = {}
    for name, (start, end) in (("train", (0, train_line)),
                               ("val", (train_line, valid_line)),
                               ("test", (valid_line, T))):
        n[name] = end - start - WARMUP  # samples with a full history window
    half = n["val"] // 2
    return {
        "T": T, "train_line": train_line, "valid_line": valid_line,
        "warmup": WARMUP, "n_samples": n,
        "calib_fit_split": "val[0:%d]" % half,
        "calib_select_split": "val[%d:%d]" % (half, n["val"]),
        "calib_fit_range": (0, half),
        "calib_select_range": (half, n["val"]),
    }


def load_model(weights, variant, device):
    from variant_patches import apply_variant
    apply_variant(variant)
    model = torch.load(weights, map_location=device, weights_only=False)
    model.eval()
    return model


def export_split(model, city, split, device, batch_size=32, max_samples=None):
    """Run the model on one split; return arrays + alignment metadata."""
    data_root = os.path.join(REPO_ROOT, "data", city)
    grid_node_map = get_grid_node_map_maxtrix(os.path.join(data_root, "grid_node_map.pkl"))
    risk_mask = get_mask(os.path.join(data_root, "risk_mask.pkl"))
    layout = split_layout(city)

    wanted = {"train": 0, "val": 1, "test": 2}[split]
    x = y = tt = gx = None
    scaler = None
    for idx, (sx, sy, stt, hx, hy, hts, sc) in enumerate(
            normal_and_generate_dataset_time(
                os.path.join(data_root, "all_data.pkl"),
                train_rate=0.6, valid_rate=0.2, recent_prior=RECENT_PRIOR,
                week_prior=WEEK_PRIOR, one_day_period=24, days_of_week=7,
                pre_len=PRE_LEN)):
        scaler = sc
        if idx != wanted:
            continue
        x, y, tt = sx, sy, stt
        chans = CTX_CHANNELS[city]
        gx = x[:, :, chans, :, :].reshape((x.shape[0], x.shape[1], -1, 400)).dot(grid_node_map)
        break
    if x is None:
        raise RuntimeError("split %s not yielded" % split)

    n = x.shape[0]
    if max_samples:
        n = min(n, max_samples)
    preds, truths = [], []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            sl = slice(i, min(i + batch_size, n))
            fx = torch.from_numpy(x[sl]).to(device)
            ft = torch.from_numpy(tt[sl]).to(device)
            fg = torch.from_numpy(gx[sl]).to(device)
            preds.append(model(fx, ft, fg, grid_node_map).cpu().numpy())
            truths.append(y[sl])
    pred = scaler.inverse_transform(np.concatenate(preds, 0))
    truth = scaler.inverse_transform(np.concatenate(truths, 0))

    # sample/alignment metadata: absolute target time id of each sample
    start_line = {"train": 0, "val": layout["train_line"],
                  "test": layout["valid_line"]}[split]
    sample_ids = np.arange(n)
    time_ids = start_line + WARMUP + sample_ids
    hour_ids = []
    _ad = all_data(city)
    for t in time_ids:
        hour_ids.append(int(np.argmax(_ad[t, 1:25, 0, 0])))
    context = tt[:n]  # per-sample one-hot time features (available at t)

    return {
        "prediction": pred, "truth": truth,
        "sample_id": sample_ids, "time_id": time_ids,
        "hour_id": np.array(hour_ids), "context": context,
        "risk_mask": risk_mask, "grid_node_map": grid_node_map,
        "layout": layout, "scaler_mean0": float(scaler.mean[0]),
        "scaler_std0": float(scaler.std[0]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", choices=["nyc", "chicago"], required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--variant", default="none")
    ap.add_argument("--splits", default="val", help="comma list of train/val/test")
    ap.add_argument("--out-prefix", default="crpc_export")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="CPU smoke limit per split")
    ap.add_argument("--frozen-config", default=None,
                    help="required before any test-split export")
    ap.add_argument("--fit-split", default="val[0:half]")
    ap.add_argument("--select-split", default="val[half:end]")
    args = ap.parse_args()

    device = torch.device(args.device)
    model = load_model(args.weights, args.variant, device)
    layout = split_layout(args.city)

    for split in args.splits.split(","):
        split = split.strip()
        meta = run_metadata(split, args.frozen_config, args.fit_split, args.select_split)
        out = export_split(model, args.city, split, device, args.batch_size,
                           args.max_samples)
        out_dir = os.path.join(REPO_ROOT, "results")
        path = os.path.join(out_dir, f"{args.out_prefix}_{split}.npz")
        np.savez_compressed(
            path,
            prediction=out["prediction"], truth=out["truth"],
            sample_id=out["sample_id"], time_id=out["time_id"],
            hour_id=out["hour_id"], context=out["context"],
            risk_mask=out["risk_mask"],
            leakage_meta=np.array([str(meta)]),
            split_layout=np.array([str({k: v for k, v in layout.items()
                                        if k != "calib_fit_range" and
                                        k != "calib_select_range"})]),
        )
        n = out["prediction"].shape[0]
        print(f"[split_export] {split}: n={n} time_id "
              f"[{out['time_id'][0]}..{out['time_id'][-1]}] -> {path}")
        print(f"  fit_split={meta['fit_split']} selection_split={meta['selection_split']} "
              f"test_touched={meta['test_touched']}")
    print("[split_export] layout:", {k: layout[k] for k in
                                     ("T", "train_line", "valid_line", "warmup",
                                      "n_samples", "calib_fit_split", "calib_select_split")})


if __name__ == "__main__":
    main()
