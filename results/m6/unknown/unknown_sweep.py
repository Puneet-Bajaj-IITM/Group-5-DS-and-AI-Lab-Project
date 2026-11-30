"""How far "unknown" can go: the unfamiliarity cut (tau_unknown) against the cost on known harmless snakes.

DR0 checks for danger first, so "unknown" replaces a "not_listed" (harmless, named) answer, or a "dangerous" that
rested only on the genus guard (which needs a familiar photo); make_m6_thresholds.py checks WHO recall holds.
Two numbers trade:
  unseen named harmless  photos of species the model never trained on that get a species name and "not listed"
  known lost to unknown  photos of known species that would have been "not_listed" and become "unknown"

The 49 held-back species in the unknown pool are split in two by species (seed 42): the cut is read on the fitting half and the
calibration photos only; the checking half and validation are only scored. Thresholds otherwise are the M6
snake-check refit (results/m6/safety/refit_snake_check.json).

Usage: python unknown_sweep.py --m5-data <work-dirs/m5-results>
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
from serpentguard import decide  # noqa: E402

VARIANT, SEED = "flip + prior", 42
QUANTILES = np.round(np.arange(0.0, 0.51, 0.05), 2)  # cut = this quantile of known calibration photos' best cosine
OUT = HERE / "unknown_sweep.csv"


def shares(outputs, thresholds, prototypes, tables):
    d = decide.decide(outputs, thresholds, prototypes, tables, np.ones(len(outputs["labels"]), bool), None)
    return {"dangerous": float((d.label == "dangerous").mean()), "not_listed": float((d.label == "not_listed").mean()),
            "unknown": float((d.label == "unknown").mean())}, d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5-data", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.m5_data / "g3"))
    import refit_new as rn
    run_dir = args.m5_data / "g3/out_kd/M5_KD"
    tables = decide.repo_tables()
    prototypes = np.load(run_dir / "prototypes.npz")["plain"]
    sets, _ = rn.variant_outputs(run_dir, VARIANT)
    refit = decide.Thresholds(**json.loads((REPO / "results/m6/safety/refit_snake_check.json").read_text())
                              ["chosen"]["thresholds"])
    unknown = sets["unknown"]
    species = np.unique(unknown["species"])
    fitting = set(np.random.default_rng(SEED).permutation(species)[: len(species) // 2])
    half = np.isin(unknown["species"], list(fitting))
    split = {"unseen fitting half": {k: v[half] for k, v in unknown.items() if len(v) == len(half)},
             "unseen checking half": {k: v[~half] for k, v in unknown.items() if len(v) == len(half)}}
    _, base = shares(sets["calib"], refit, prototypes, tables)
    cosines = base.signals.best_cosine
    rows = []
    for q in QUANTILES:
        cut = float(np.quantile(cosines, q)) if q > 0 else refit.tau_unknown
        t = replace(refit, tau_unknown=max(cut, refit.tau_unknown))
        row = {"quantile": float(q), "tau_unknown": t.tau_unknown}
        for name, outputs in {"calibration": sets["calib"], "validation": sets["val"], **split}.items():
            s, _ = shares(outputs, t, prototypes, tables)
            row |= {f"{name}: {k}": v for k, v in s.items()}
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False)
    cols = ["tau_unknown"] + [c for c in table.columns if c.endswith("not_listed") or c.endswith("unknown")]
    print(table[cols].round(3).to_string(index=False))
    print(f"fitting species {len(fitting)}, checking {len(species) - len(fitting)}; "
          f"photos {int(half.sum())} / {int((~half).sum())}")


if __name__ == "__main__":
    main()
