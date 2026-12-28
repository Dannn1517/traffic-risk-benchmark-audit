"""Train-only risk-mask sensitivity (M2-A; CPU, zero training).

The official benchmark mask is the top-50 of the FULL-period count series
(train+val+test). This script:

1. builds the train-only top-50 mask from raw train-60% totals and persists it
   (the shared dataset and the official risk_mask.pkl are
   NOT modified); asserts the overlap with the official mask is 48/50 (NYC) and
   47/50 (Chicago), matching the P1-A protocol check;
2. re-evaluates the existing MG-STNET base and repository-native P5 (a=1) 5-seed
   test NPZs under BOTH masks (RMSE / Recall / MAP), per seed and mean±std, with
   paired P5-minus-base deltas and 95% t-CIs (n=5).

SCOPE (also printed in the report): these models were TRAINED with the official
mask; only the EVALUATION mask changes here. This is an evaluation-mask
sensitivity conditional on official-mask training --- it does not remove the
training-side leakage and is not a leakage-free result. The training-side check
is the separate retraining check (runs retrained under the train-only mask).

Run: python code/common_eval/train_only_mask_sensitivity.py
Output: results/audit_train_only_mask_sensitivity.md
        masks/train_only_top50_{city}.pkl
"""
import hashlib
import os
import pickle
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
UPSTREAM = os.path.join(REPO_ROOT, "upstream", "MG-STNET", "MG-STNET")
sys.path.insert(0, UPSTREAM)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.metrics import mask_evaluation_np  # noqa: E402
from lib.dataloader import get_mask  # noqa: E402

RESULTS = os.path.join(REPO_ROOT, "results")
DATA = os.path.join(REPO_ROOT, "data")
MASK_DIR = os.path.join(REPO_ROOT, "masks")
SEEDS5 = [2019, 100, 500, 1000, 1500]
T_CRIT_DF4 = 2.7764451051977987
EXPECTED_OVERLAP = {"nyc": 48, "chicago": 47}
VARIANTS = [("base", "repro_mgstnet_{c}_seed2019.npz", "mgstnet_{c}_seed{s}.npz"),
            ("repo-native P5 a=1", "p5mild_{c}_seed2019.npz", "p5mild_{c}_seed{s}.npz")]


def raw_counts(city):
    with open(os.path.join(DATA, city, "all_data.pkl"), "rb") as f:
        return np.asarray(pickle.load(f)[:, 0], dtype=np.float64)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def build_train_only_mask(city):
    """Top-50 cells by raw-count total over the train 60% segment (all hours)."""
    y = raw_counts(city)
    ytr = y[: int(y.shape[0] * 0.6)]
    totals = ytr.sum(axis=0).reshape(-1)
    top = np.argsort(-totals)[:50]
    mask = np.zeros((20, 20), dtype=np.float64)
    mask.reshape(-1)[top] = 1.0
    official = get_mask(os.path.join(DATA, city, "risk_mask.pkl"))
    off_set = set(map(tuple, np.argwhere(official >= 1).tolist()))
    tr_set = set(map(tuple, np.argwhere(mask >= 1).tolist()))
    overlap = len(off_set & tr_set)
    assert overlap == EXPECTED_OVERLAP[city], \
        f"{city}: train-only overlap {overlap} != expected {EXPECTED_OVERLAP[city]}"
    os.makedirs(MASK_DIR, exist_ok=True)
    out = os.path.join(MASK_DIR, f"train_only_top50_{city}.pkl")
    with open(out, "wb") as f:
        pickle.dump(mask.astype(np.float64), f)
    return mask, overlap, sorted(off_set ^ tr_set), out


def evaluate(city, mask):
    """{(variant, seed): (rmse, recall, map)} under the given mask."""
    out = {}
    for label, tpl2019, tpl in VARIANTS:
        for s in SEEDS5:
            name = tpl2019 if s == 2019 else tpl
            p = os.path.join(RESULTS, name.format(c=city, s=s))
            assert os.path.exists(p), f"missing NPZ for the 5-seed set: {p}"
            d = np.load(p)
            r, rc, mp = mask_evaluation_np(d["truth"], d["prediction"], mask, 0)
            out[(label, s)] = (float(r), float(rc), float(mp))
    return out


def paired(deltas):
    a = np.array(deltas)
    m = a.mean()
    half = T_CRIT_DF4 * a.std(ddof=1) / np.sqrt(len(a))
    return m, (m - half, m + half), a


M2B_SEEDS = [2019, 100, 500]


def _m2b_npz(tag, city, seed):
    return f"m2b_{tag}_{city}_seed{seed}.npz"


def _official_npz(tag, city, seed):
    if tag == "base":
        return (f"repro_mgstnet_{city}_seed{seed}.npz" if seed == 2019
                else f"mgstnet_{city}_seed{seed}.npz")
    return f"p5mild_{city}_seed{seed}.npz"


def _metrics(npz_name, mask):
    d = np.load(os.path.join(RESULTS, npz_name))
    r, rc, mp = mask_evaluation_np(d["truth"], d["prediction"], mask, 0)
    return float(r), float(rc), float(mp)


def _m2b_seeds_ready():
    """Seeds whose full 2x2 set (base+p5, both cities) has been evaluated."""
    ready = []
    for s in M2B_SEEDS:
        names = [_m2b_npz(t, c, s) for t in ("base", "p5") for c in ("nyc", "chicago")]
        present = [n for n in names if os.path.exists(os.path.join(RESULTS, n))]
        if len(present) == len(names):
            ready.append(s)
        elif present:
            raise AssertionError(f"partial M2-B state for seed {s}: {present} of {names}")
    return ready


def section_b():
    """M2-B: 2x2 (training mask x evaluation mask) + expansion Gate.

    Seed 2019 is the mandatory minimal check; seeds {100,500} are included only if
    the Gate triggered expansion and those runs have been evaluated. The Gate is
    computed on the mean over all available M2-B seeds (per-seed values shown)."""
    seeds = _m2b_seeds_ready()
    if not seeds:
        return ["", "## M2-B (training-side) — PENDING", "",
                "No `m2b_*` NPZs in results/ yet; the minimal retraining runs",
                "have not been evaluated.", ""]
    lines = ["", f"## M2-B: training-mask sensitivity (seeds {seeds})", "",
             "The training-side runs retrained MG-STNET base and repository-native P5 (a=1)",
             "with the train-only top-50 mask used for training, validation loss and",
             "evaluation; every other setting is identical to the official-protocol",
             "configs of the same seeds. Predictions are CPU-evaluated under BOTH masks,",
             "giving the 2x2 training-mask x evaluation-mask comparison below.", ""]
    if seeds == [2019]:
        lines += ["Single-seed diagnostic so far; the Gate below decides whether seeds",
                  "{100,500} must be expanded.", ""]
    mets = {}  # (city, train_mask, variant, eval_mask, seed) -> (rmse, recall, map)
    for city in ("nyc", "chicago"):
        official = get_mask(os.path.join(DATA, city, "risk_mask.pkl"))
        tr_only = get_mask(os.path.join(MASK_DIR, f"train_only_top50_{city}.pkl"))
        for s in seeds:
            for tname, npz_name in (("official", _official_npz), ("train-only", _m2b_npz)):
                for variant in ("base", "p5"):
                    fn = (npz_name(variant, city, s) if tname == "official"
                          else _m2b_npz(variant, city, s))
                    for ename, mask in (("official", official), ("train-only", tr_only)):
                        mets[(city, tname, variant, ename, s)] = _metrics(fn, mask)
    lines += ["### 2x2 per seed", "",
              "| city | seed | variant | trained with | evaluated with | RMSE | Recall% | MAP |",
              "|---|---|---|---|---|---|---|---|"]
    for city in ("nyc", "chicago"):
        for s in seeds:
            for tname in ("official", "train-only"):
                for variant in ("base", "p5"):
                    for ename in ("official", "train-only"):
                        m = mets[(city, tname, variant, ename, s)]
                        lines.append(f"| {city} | {s} | {variant} | {tname} | {ename} | "
                                     f"{m[0]:.4f} | {m[1]:.2f} | {m[2]:.4f} |")
    lines += ["", f"### Mean±std over seeds {seeds}", "",
              "| city | variant | trained with | evaluated with | RMSE | Recall% | MAP |",
              "|---|---|---|---|---|---|---|"]
    for city in ("nyc", "chicago"):
        for tname in ("official", "train-only"):
            for variant in ("base", "p5"):
                for ename in ("official", "train-only"):
                    v = np.array([mets[(city, tname, variant, ename, s)] for s in seeds])
                    lines.append(f"| {city} | {variant} | {tname} | {ename} | "
                                 f"{v[:, 0].mean():.4f}±{v[:, 0].std():.4f} | "
                                 f"{v[:, 1].mean():.2f}±{v[:, 1].std():.2f} | "
                                 f"{v[:, 2].mean():.4f}±{v[:, 2].std():.4f} |")
    lines += ["", "### Gate: P5-vs-base, official protocol vs train-only protocol",
              "",
              "Each protocol compares like with like: official-trained + official-eval",
              "(the paper protocol) vs train-only-trained + train-only-eval (the",
              "leakage-reduced diagnostic). Expansion triggers: |change in relative RMSE",
              "improvement| >= 2 pp, sign reversal of the RMSE improvement, or sign",
              "reversal of the mean Recall/MAP trade-off, in EITHER city.", "",
              "| city | protocol | rel. dRMSE (mean) | per-seed rel. dRMSE | dRecall% | dMAP |",
              "|---|---|---|---|---|---|"]
    gate = {"expand": False, "reasons": []}
    stats = {}
    for city in ("nyc", "chicago"):
        for pname, tmask, emask in (("official (paper protocol)", "official", "official"),
                                    ("train-only (diagnostic)", "train-only", "train-only")):
            rels, drecs, dmaps = [], [], []
            for s in seeds:
                b = mets[(city, tmask, "base", emask, s)]
                p = mets[(city, tmask, "p5", emask, s)]
                rels.append((p[0] - b[0]) / b[0])
                drecs.append(p[1] - b[1])
                dmaps.append(p[2] - b[2])
            stats[(city, pname)] = (float(np.mean(rels)), float(np.mean(drecs)),
                                    float(np.mean(dmaps)), rels)
            per = ", ".join(f"{r * 100:+.2f}%" for r in rels)
            lines.append(f"| {city} | {pname} | {np.mean(rels) * 100:+.2f}% | {per} | "
                         f"{np.mean(drecs):+.2f} | {np.mean(dmaps):+.4f} |")
        (ro, rro, rmo, _) = stats[(city, "official (paper protocol)")]
        (rt, rrt, rmt, _) = stats[(city, "train-only (diagnostic)")]
        d_pp = (rt - ro) * 100
        lines.append(f"| {city} | change vs official | {d_pp:+.2f} pp | | "
                     f"{rrt - rro:+.2f} | {rmt - rmo:+.4f} |")
        if abs(d_pp) >= 2.0:
            gate["expand"] = True
            gate["reasons"].append(f"{city}: rel. dRMSE changed {d_pp:+.2f} pp (>= 2)")
        if (rt >= 0) != (ro >= 0):
            gate["expand"] = True
            gate["reasons"].append(f"{city}: RMSE improvement direction reversed")
        for nm, a, b in (("Recall", rro, rrt), ("MAP", rmo, rmt)):
            if (b >= 0) != (a >= 0):
                gate["expand"] = True
                gate["reasons"].append(f"{city}: mean {nm} trade-off direction reversed")
    expanded = set(seeds) >= set(M2B_SEEDS)
    if gate["expand"]:
        verdict = ("EXPAND seeds {100,500} (same 2x2 configuration, 8 additional runs)"
                   if not expanded else
                   "EXPANSION EXHAUSTED — triggers persist at 3 seeds; report the "
                   "sensitivity honestly and keep the official-mask leakage limitation "
                   "(no further seeds authorized)")
    else:
        verdict = ("STOP — no (further) seed expansion; report the diagnostic and keep "
                   "the official-mask leakage limitation")
    lines += ["", f"**Gate verdict: {verdict}**"]
    if gate["reasons"]:
        lines.append("")
        lines += [f"- trigger: {r}" for r in gate["reasons"]]
    lines += ["", "Whichever way the Gate falls, the official-mask leakage limitation is",
              "NOT removed; the result only tightens or loosens the statement about",
              "sensitivity of the relative paired effect.", ""]
    return lines


def main():
    lines = ["# Train-only risk-mask sensitivity (M2-A; evaluation-mask only)", "",
             "**Scope**: the models below were TRAINED with the official (full-period)",
             "top-50 mask; only the EVALUATION mask is swapped here. This is an",
             "evaluation-mask sensitivity conditional on official-mask training --- it",
             "does not remove training-side leakage and is not a leakage-free result.",
             "The training-side check is the separate retraining runs.", "",
             "## Mask construction (train 60% totals, top-50)", ""]
    masks = {}
    for city in ("nyc", "chicago"):
        m, overlap, diff, path = build_train_only_mask(city)
        masks[city] = m
        lines.append(f"- **{city}**: overlap with official mask = **{overlap}/50** "
                     f"(expected {EXPECTED_OVERLAP[city]}) [PASS]; differing cells: {diff}")
        lines.append(f"  - saved: `{os.path.relpath(path, REPO_ROOT)}` "
                     f"(sha256 {sha256(path)}); official `risk_mask.pkl` untouched")
    lines += ["", "## Per-seed metrics under both masks (MG-STNET, 5 seeds)", "",
              "| city | variant | seed | mask | RMSE | Recall% | MAP |",
              "|---|---|---|---|---|---|---|"]
    evals = {}
    for city in ("nyc", "chicago"):
        official = get_mask(os.path.join(DATA, city, "risk_mask.pkl"))
        for mname, mask in (("official", official), ("train-only", masks[city])):
            evals[(city, mname)] = evaluate(city, mask)
            for label, _t1, _t in VARIANTS:
                for s in SEEDS5:
                    r, rc, mp = evals[(city, mname)][(label, s)]
                    lines.append(f"| {city} | {label} | {s} | {mname} | {r:.4f} | "
                                 f"{rc:.2f} | {mp:.4f} |")
    lines += ["", "## Mean±std over 5 seeds", "",
              "| city | variant | mask | RMSE | Recall% | MAP |", "|---|---|---|---|---|---|"]
    for city in ("nyc", "chicago"):
        for mname in ("official", "train-only"):
            for label, _t1, _t in VARIANTS:
                vals = np.array([evals[(city, mname)][(label, s)] for s in SEEDS5])
                lines.append(f"| {city} | {label} | {mname} | "
                             f"{vals[:, 0].mean():.4f}±{vals[:, 0].std():.4f} | "
                             f"{vals[:, 1].mean():.2f}±{vals[:, 1].std():.2f} | "
                             f"{vals[:, 2].mean():.4f}±{vals[:, 2].std():.4f} |")
    lines += ["", "## Paired P5-minus-base deltas (n=5, 95% t-CI)", "",
              "| city | mask | metric | per-seed deltas | mean | 95% CI |",
              "|---|---|---|---|---|---|"]
    for city in ("nyc", "chicago"):
        for mname in ("official", "train-only"):
            ev = evals[(city, mname)]
            for mi, mlabel in ((0, "dRMSE"), (1, "dRecall%"), (2, "dMAP")):
                deltas = [ev[("repo-native P5 a=1", s)][mi] - ev[("base", s)][mi]
                          for s in SEEDS5]
                m, ci, a = paired(deltas)
                per = ", ".join(f"{x:+.4f}" for x in a)
                lines.append(f"| {city} | {mname} | {mlabel} | {per} | {m:+.4f} | "
                             f"[{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines += ["", "## Relative RMSE improvement (P5 vs base) by evaluation mask", "",
              "| city | mask | mean relative dRMSE |", "|---|---|---|"]
    for city in ("nyc", "chicago"):
        for mname in ("official", "train-only"):
            ev = evals[(city, mname)]
            rel = [(ev[("repo-native P5 a=1", s)][0] - ev[("base", s)][0]) / ev[("base", s)][0]
                   for s in SEEDS5]
            lines.append(f"| {city} | {mname} | {np.mean(rel) * 100:+.2f}% |")
    lines += section_b()
    text = "\n".join(lines).rstrip() + "\n"
    out = os.path.join(RESULTS, "audit_train_only_mask_sensitivity.md")
    with open(out, "w") as f:
        f.write(text)
    print("written:", out)
    print(text)


if __name__ == "__main__":
    main()
