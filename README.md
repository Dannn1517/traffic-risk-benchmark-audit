# traffic-risk-benchmark-audit

Code and results for "Lower Masked RMSE, Worse Risk Ranking: Auditing Traffic
Accident Forecasting Benchmarks" (ICAIIC 2027). The paper audits the
risk-weighted training loss and the masked-RMSE evaluation protocol of the NYC
and Chicago grid accident-risk benchmarks across four forecasting
implementations.

## Layout

- `code/adapters/` loss variants (positive-to-zero ratio, matched constant,
  global-scale control) and the upstream training runner.
- `code/common_eval/` metrics, loss-weight/population decomposition,
  historical risk-score baselines, controls, mask-leakage sensitivity, cost
  sweep.
- `code/crpc/` rank-preserving probe: validation-split selection and frozen
  configurations.
- `code/run_variant.py` training entrypoint; patches an upstream `train.py`.
- `configs/` run configurations, seed-2019 templates; other seeds differ only
  in the `seed` field.
- `results/` paper tables as CSV.

## Setup

    pip install -r requirements.txt

Clone the upstream repositories at the commits listed in `BASELINES.md`;
training uses each repository's own PyTorch environment (GPU). Our scripts
here are CPU-only.

## Usage

    # training (GPU), variant in {none, loss-p5-mild, loss-p5, loss-posconst-v2, loss-gscale}
    python code/run_variant.py --variant loss-p5-mild <MG-STNET-repo>/train.py --config configs/p5mild_nyc_seed2019.json
    # matched constant reuses the P5 config; cbar is computed from the config data
    python code/run_variant.py --variant loss-posconst-v2 <MG-STNET-repo>/train.py --config configs/p5mild_nyc_seed2019.json

    # metrics from prediction npz, tables, controls, baselines, probe (CPU)
    python code/common_eval/eval_from_npz.py
    python code/common_eval/objective_decomposition.py
    python code/common_eval/audit_global_scale_control.py
    python code/common_eval/trr_screening_budget.py
    python code/crpc/m1_pilot.py
    # train-only top-50 masks used by the m2b_* configs
    python code/common_eval/train_only_mask_sensitivity.py

Seeds: five-seed set {2019, 100, 500, 1000, 1500}; three-seed set
{2019, 100, 500}. Per-table seed usage is stated in `results/main_tables.csv`
headers.

Datasets, checkpoints and prediction `.npz` artifacts regenerate with the
commands above; see `DATA.md` for sources.
