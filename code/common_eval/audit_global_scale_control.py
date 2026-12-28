"""Global-scale control audit (ICAIIC 2027 review R1-W5), single source.

Contrasts three MG-STNET loss arms on identical seeds/splits (z-score family):
  base     : collapsed standard scheme {0: 0.05, >0: 0.5}          (ratio 10:1)
  gscale   : both levels x s = cbar/0.5                            (ratio 10:1, scale of matched arm)
  matched  : loss-posconst-v2 {0: 0.05, >0: cbar}                  (ratio cbar/0.05, positive scale of gscale)
gscale-vs-base isolates a pure loss-scale effect at unchanged ratio;
matched-vs-gscale isolates the positive-to-zero ratio at unchanged positive scale.

Run: python code/common_eval/audit_global_scale_control.py
Writes: results/audit_global_scale_control.md
"""
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPSTREAM = os.path.join(REPO_ROOT, "upstream", "MG-STNET", "MG-STNET")
sys.path.insert(0, UPSTREAM)
from lib.metrics import mask_evaluation_np  # noqa: E402
from lib.dataloader import get_mask  # noqa: E402

RESULTS = os.path.join(REPO_ROOT, "results")
CITIES = ["nyc", "chicago"]
SEEDS = [2019, 100, 500]
_mask = {}


def mask_of(city):
    if city not in _mask:
        _mask[city] = get_mask(os.path.join(
            REPO_ROOT, "data", city, "risk_mask.pkl"))
    return _mask[city]


def npz_paths(city, seed):
    base = (f"repro_mgstnet_{city}_seed2019.npz" if seed == 2019
            else f"mgstnet_{city}_seed{seed}.npz")
    return {"base": os.path.join(RESULTS, base),
            "gscale": os.path.join(RESULTS, f"gscale_{city}_seed{seed}.npz"),
            "matched": os.path.join(RESULTS, f"lossposconst2_{city}_seed{seed}.npz")}


def metrics(path):
    d = np.load(path)
    city = path.split("_")[-2] if "gscale" in path or "lossposconst2" in path else path.split("_")[-2]
    r, rc, mp = mask_evaluation_np(d["truth"], d["prediction"], mask_of(city), 0)
    return float(r), float(rc), float(mp)


def main():
    rows = {}
    for city in CITIES:
        for arm in ("base", "gscale", "matched"):
            vals = []
            for s in SEEDS:
                p = npz_paths(city, s)[arm]
                assert os.path.exists(p), f"missing {p}"
                vals.append(metrics(p))
            rows[(city, arm)] = vals
    lines = ["# Global-scale control (MG-STNET, 3 seeds, masked test metrics)",
             "",
             "Arms: base = collapsed standard scheme {0.05, 0.5}; gscale = both levels",
             "x s = cbar/0.5 (ratio 10:1 unchanged, positive weight equal to the matched",
             "arm); matched = loss-posconst-v2 {0.05, cbar}. gscale-vs-base isolates pure",
             "loss scale; matched-vs-gscale isolates the ratio at fixed positive scale.",
             ""]
    for city in CITIES:
        lines.append(f"## {city.upper()}")
        lines.append("")
        lines.append("| arm | masked RMSE (per seed) | mean+-sd | Recall% mean | MAP mean |")
        lines.append("|---|---|---|---|---|")
        for arm in ("base", "gscale", "matched"):
            v = rows[(city, arm)]
            rm = np.mean([x[0] for x in v])
            lines.append(
                f"| {arm} | " + ", ".join(f"{x[0]:.3f}" for x in v) +
                f" | {rm:.3f}+-{np.std([x[0] for x in v]):.3f} | "
                f"{np.mean([x[1] for x in v]):.2f} | {np.mean([x[2] for x in v]):.3f} |")
        b = np.mean([x[0] for x in rows[(city, "base")]])
        g = np.mean([x[0] for x in rows[(city, "gscale")]])
        m = np.mean([x[0] for x in rows[(city, "matched")]])
        lines.append("")
        lines.append(f"- gscale vs base masked RMSE: {(g / b - 1) * 100:+.2f}%")
        lines.append(f"- matched vs base masked RMSE: {(m / b - 1) * 100:+.2f}%")
        lines.append(f"- matched vs gscale masked RMSE: {(m / g - 1) * 100:+.2f}%")
        lines.append("")
    out = os.path.join(RESULTS, "audit_global_scale_control.md")
    open(out, "w").write("\n".join(lines))
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
