"""Run an upstream train.py entrypoint with environment compat shims, without
modifying upstream sources.

Currently shims:
- numpy>=2.0 removed `np.Inf` (used by GSNet lib/early_stop.py); re-alias to np.inf.

Usage:
    python code/adapters/run_upstream.py <script.py> [script args...]
e.g.
    python code/adapters/run_upstream.py <GSNet-repo>/train.py \
        --config /abs/path/GSNET_NYC_repro.json --gpus 0
"""
import os
import runpy
import sys

import numpy as np

if not hasattr(np, "Inf"):
    np.Inf = np.inf  # numpy>=2.0 removed alias; upstream code still uses it

if len(sys.argv) < 2:
    print(__doc__)
    sys.exit(2)

script = os.path.abspath(sys.argv[1])
sys.path.insert(0, os.path.dirname(script))
sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
