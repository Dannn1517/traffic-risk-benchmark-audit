"""Frozen-config and test-touch guard for the CRPC calibration protocol.

Leakage rules:

  * candidate family / knots / regularization may only be fitted on
    calibration-fit and selected on calibration-select (both chronological
    halves of the validation split);
  * any script that enters a *test* branch must load a frozen config whose
    content hash verifies, and its outputs must record
    fit_split / selection_split / test_touched;
  * after selection freezes the scheme, full-validation refit is allowed once,
    then the test split is evaluated once.

This module is the single implementation of those rules: `freeze_config`
writes the config plus its sha256; `load_frozen` verifies the hash before the
config may drive any test-touching code path; `run_metadata` builds the
provenance block every exporter run embeds in its output.
"""
import hashlib
import json
import os


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def config_hash(obj):
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def freeze_config(obj, path):
    """Write config json + sidecar .sha256; returns the hash."""
    h = config_hash(obj)
    with open(path, "w", encoding="utf-8") as f:
        f.write(canonical_json(obj) + "\n")
    with open(path + ".sha256", "w", encoding="utf-8") as f:
        f.write(h + "\n")
    return h


def load_frozen(path):
    """Load a frozen config and verify its hash; raise on mismatch/missing."""
    if not os.path.exists(path) or not os.path.exists(path + ".sha256"):
        raise FileNotFoundError(
            "frozen config or .sha256 sidecar missing: %s" % path)
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    with open(path + ".sha256", encoding="utf-8") as f:
        expected = f.read().strip()
    actual = config_hash(obj)
    if actual != expected:
        raise ValueError(
            "frozen config hash mismatch: expected %s, got %s (config was "
            "modified after freeze)" % (expected, actual))
    return obj, actual


def run_metadata(split, config_path, fit_split, selection_split):
    """Provenance block embedded in every export/report output."""
    touched = split in ("test",)
    meta = {
        "split": split,
        "fit_split": fit_split,
        "selection_split": selection_split,
        "test_touched": touched,
        "frozen_config": None,
        "frozen_config_hash": None,
    }
    if touched:
        if not config_path:
            raise ValueError(
                "a frozen config is required before any test-split run")
        obj, h = load_frozen(config_path)
        meta["frozen_config"] = os.path.abspath(config_path)
        meta["frozen_config_hash"] = h
        meta["frozen_scheme"] = obj.get("scheme")
    return meta


class BindingMismatch(ValueError):
    """Raised when a test-run binding does not match the frozen config."""


def source_commit():
    """HEAD of the repo at run time (recorded in every test-run binding)."""
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=os.path.dirname(
                                  os.path.abspath(__file__))).stdout.strip()[:12]
    except Exception:
        return "unknown"


def verify_test_binding(cfg, city, seeds, split_names, candidates,
                        lam_grid, ridge, spline_knots, thresholds,
                        fit_split, selection_split):
    """Assert every run-determining knob equals the frozen config.  The point: a changed codebase must NOT be able to drive a different
    experiment through an old hash -- the run reads its values from the config
    and refuses to start on any mismatch.

    Fields checked (any mismatch -> BindingMismatch):
      city, seeds, fit_split, selection_split, candidate names,
      lam_grid, ridge, spline_knots, thresholds (all keys).
    """
    errs = []
    if cfg.get("city") != city:
        errs.append(f"city: cfg={cfg.get('city')!r} run={city!r}")
    if list(cfg.get("seeds", [])) != list(seeds):
        errs.append(f"seeds: cfg={cfg.get('seeds')!r} run={list(seeds)!r}")
    if cfg.get("fit_split") != fit_split:
        errs.append(f"fit_split: cfg={cfg.get('fit_split')!r} run={fit_split!r}")
    if cfg.get("selection_split") != selection_split:
        errs.append(f"selection_split: cfg={cfg.get('selection_split')!r} "
                    f"run={selection_split!r}")
    if list(cfg.get("candidates", [])) != list(candidates):
        errs.append(f"candidates: cfg={cfg.get('candidates')!r} run={list(candidates)!r}")
    hyper = cfg.get("hyper", {})
    if list(hyper.get("lam_grid", [])) != list(lam_grid):
        errs.append(f"lam_grid: cfg={hyper.get('lam_grid')!r} run={list(lam_grid)!r}")
    if hyper.get("ridge") != ridge:
        errs.append(f"ridge: cfg={hyper.get('ridge')!r} run={ridge!r}")
    if hyper.get("spline_knots") != spline_knots:
        errs.append(f"spline_knots: cfg={hyper.get('spline_knots')!r} run={spline_knots!r}")
    cfg_thresh = cfg.get("thresholds", {})
    for k in sorted(set(cfg_thresh) | set(thresholds)):
        if cfg_thresh.get(k) != thresholds.get(k):
            errs.append(f"thresholds[{k}]: cfg={cfg_thresh.get(k)!r} "
                        f"run={thresholds.get(k)!r}")
    if errs:
        raise BindingMismatch("test-run binding mismatch vs frozen config:\n  "
                              + "\n  ".join(errs))
    return {"source_commit": source_commit(),
            "binding": "all fields match frozen config"}
