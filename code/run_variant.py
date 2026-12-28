"""Run upstream MG-STNET train.py with a model variant patch (Stage 5 audit).

Upstream sources stay untouched; variants are installed as monkeypatches via
code/adapters/variant_patches.py before the upstream entrypoint runs.

Usage:
  python code/run_variant.py --variant nodevec-register \
      <MG-STNET-repo>/train.py --config <config.json> --gpus 0
"""
import argparse
import os
import runpy
import sys

import numpy as np

if not hasattr(np, "Inf"):
    np.Inf = np.inf

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "benchmark", "adapters"))

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="none",
                help="none | nodevec-register | nodevec-register-topkK | no-adaptive | ccf")
ap.add_argument("rest", nargs=argparse.REMAINDER)
args = ap.parse_args()

script = os.path.abspath(args.rest[0])
sys.path.insert(0, os.path.dirname(script))
sys.argv = args.rest

from variant_patches import apply_variant  # noqa: E402

# loss-p5-freq / loss-p5-freqonly / loss-mag / loss-posconst derive per-cell
# weights from the training data named in --config
if args.variant in ("loss-p5-freq", "loss-p5-freqonly", "loss-mag", "loss-posconst",
                    "loss-mag-v2", "loss-posconst-v2", "lossposconst2", "loss-gscale"):
    import json as _json
    for i, a in enumerate(args.rest):
        if a == "--config" and i + 1 < len(args.rest):
            cfg = _json.load(open(args.rest[i + 1]))
            os.environ["P5_ALL_DATA"] = cfg["all_data_filename"]
            break

apply_variant(args.variant)
print(f"[run_variant] variant={args.variant} patch applied")

runpy.run_path(script, run_name="__main__")
