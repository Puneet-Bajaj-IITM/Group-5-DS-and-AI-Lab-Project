"""Safety behind the snake check: refit the M5 decision thresholds with the snake check as the gate.

M5 fitted the thresholds behind the M4 gate (results/m5/g3/refit_new.py) and the app runs the snake check instead,
which gave a WHO recall lower bound of 0.946 on the held-out set. This repeats refit_new's search with the gate
replaced by the snake check's call (P(snake) >= the frozen cut): the target is raised in steps of 0.0025 until the
bound on calibration, behind the snake check, reaches 0.95. A WHO-listed snake the check drops counts as a miss.
Calibration only for the fit; validation only scored. No test photo is read.

The classifier, tau, prototypes and snake check are the frozen M5 ones; only the thresholds move.
Unknown-species photos have no snake-check score, so they are scored as if the check let them through.

Checks: the frozen thresholds behind the snake check are reported first (the "before"); refitted thresholds on
calibration outputs with logits shuffled across photos must fall below 0.95 (negative control).

Usage: python refit_snake_check.py --m5-data <folder holding g3/out_kd and g4/runs, e.g. work-dirs/m5-results>
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
from serpentguard import decide  # noqa: E402

SNAKE_CUT = 0.20484977503483762
VARIANT = "flip + prior"
TARGETS = np.round(np.arange(0.950, 0.9951, 0.0025), 4)
OUT = HERE / "refit_snake_check.json"


def with_snake_check(outputs, scores_csv):
    p_snake = pd.read_csv(scores_csv).set_index("path")["p_snake"].reindex(outputs["paths"]).to_numpy(float)
    assert not np.isnan(p_snake).any(), f"{scores_csv.name}: photos without a snake-check score"
    return {**outputs, "gate_snake": p_snake >= SNAKE_CUT}


def snake_check_scores(outputs):
    return {**outputs, "gate_snake": np.ones(len(outputs["labels"]), bool)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5-data", type=Path, required=True)
    parser.add_argument("--mark", type=float, default=0.95, help="0.97 = the app's stricter bound (tool/m5/refit_strict.py)")
    args = parser.parse_args()
    out = OUT if args.mark == 0.95 else OUT.with_name(f"{OUT.stem}_{args.mark:.2f}.json")
    # the M5 helpers resolve their data paths from where they sit, so they are imported from the data folder
    sys.path.insert(0, str(args.m5_data / "g3"))
    global rn
    import refit_new as rn
    run_dir = args.m5_data / "g3/out_kd/M5_KD"
    scores = args.m5_data / "g4/runs/distil_oi/scores_kernel"
    tables = decide.repo_tables()
    prototypes = np.load(run_dir / "prototypes.npz")["plain"]
    sets, tau = rn.variant_outputs(run_dir, VARIANT)
    calib = with_snake_check(sets["calib"], scores / "scores_calib.csv")
    val = with_snake_check(sets["val"], scores / "scores_val.csv")
    unknown = snake_check_scores(sets["unknown"])

    frozen = decide.Thresholds(**json.loads((args.m5_data / "g3/refit_new.json").read_text())
                               [f"KD {VARIANT}"]["chosen"]["thresholds"])
    result = {"variant": VARIANT, "tau": tau, "snake_cut": SNAKE_CUT,
              "snake_check_kept": {"calibration": float(calib["gate_snake"].mean()),
                                   "validation": float(val["gate_snake"].mean())},
              "frozen_thresholds": {"calibration": rn.calib_row(calib, frozen, prototypes, tables),
                                    "validation": rn.val_row(val, unknown, frozen, prototypes, tables)},
              "search": [], "chosen": None}
    for target in TARGETS:
        thresholds = decide.fit_thresholds(calib, prototypes, tables, who_recall_target=float(target))
        row = {"target": float(target), **rn.calib_row(calib, thresholds, prototypes, tables),
               "thresholds": asdict(thresholds)}
        result["search"].append(row)
        print(f"target {target:.4f}: bound behind snake check {row['bound_behind_gate']:.4f}", flush=True)
        if row["bound_behind_gate"] >= args.mark:
            result["chosen"] = row
            break
    if result["chosen"]:
        refitted = decide.Thresholds(**result["chosen"]["thresholds"])
        result["refit_validation"] = rn.val_row(val, unknown, refitted, prototypes, tables)
        order = np.random.default_rng(0).permutation(len(calib["labels"]))
        control = {k: (v[order] if k in rn.SHUFFLED else v) for k, v in calib.items()}
        result["negative_control_shuffled_logits"] = rn.calib_row(control, refitted, prototypes, tables)
        assert result["negative_control_shuffled_logits"]["bound_behind_gate"] < args.mark, "the control passed"
    out.write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps({k: result[k] for k in ("snake_check_kept", "frozen_thresholds", "chosen")}, default=str)[:3000])


if __name__ == "__main__":
    main()
