"""The M6 decision thresholds: the snake-check refit at the 0.97 bound (../safety, the app's M5 policy) with the
unknown cut, both chosen by Puneet on 1 Dec 2026.

The cut is the sweep's 30% quantile of known calibration photos' best cosine (../unknown/unknown_sweep.csv), the
"balanced" point: on the checking half of the unseen species 11% are still named harmless, and 21% of known
validation photos become "unknown". Every other threshold is the refit's. DR0 checks for danger first, but the
genus guard needs a familiar photo, so a stricter cut can drop a genus-only "dangerous"; this script asserts
WHO recall does not move on calibration or validation and writes both rows.

Usage: python make_m6_thresholds.py --m5-data <work-dirs/m5-results>
"""
import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M6 = HERE.parent
sys.path.insert(0, str(M6.parents[1] / "src"))
sys.path.insert(0, str(M6 / "safety"))
from serpentguard import decide  # noqa: E402
import refit_snake_check as rsc  # noqa: E402

CHOSEN_QUANTILE = 0.30
SAFETY_BOUND = 0.97
OUT = HERE / "m6_thresholds.json"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5-data", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.m5_data / "g3"))
    import refit_new as rn
    run_dir = args.m5_data / "g3/out_kd/M5_KD"
    scores = args.m5_data / "g4/runs/distil_oi/scores_kernel"
    tables = decide.repo_tables()
    prototypes = np.load(run_dir / "prototypes.npz")["plain"]
    sets, _ = rn.variant_outputs(run_dir, rsc.VARIANT)
    calib = rsc.with_snake_check(sets["calib"], scores / "scores_calib.csv")
    val = rsc.with_snake_check(sets["val"], scores / "scores_val.csv")
    unknown = rsc.snake_check_scores(sets["unknown"])

    refit = decide.Thresholds(**json.loads((M6 / "safety/refit_snake_check_0.97.json").read_text())["chosen"]["thresholds"])
    sweep = pd.read_csv(M6 / "unknown/unknown_sweep.csv").set_index("quantile")
    m6 = replace(refit, tau_unknown=float(sweep.loc[CHOSEN_QUANTILE, "tau_unknown"]))
    rows = {name: {"calibration": rn.calib_row(calib, t, prototypes, tables),
                   "validation": rn.val_row(val, unknown, t, prototypes, tables)}
            for name, t in (("refit", refit), ("m6", m6))}
    for split, key in (("calibration", "recall_behind_gate"), ("validation", "who_recall")):
        assert rows["m6"][split][key] == rows["refit"][split][key], f"the unknown cut moved WHO recall on {split}"
    assert rows["m6"]["calibration"]["bound_behind_gate"] >= SAFETY_BOUND
    OUT.write_text(json.dumps({"thresholds": asdict(m6), "snake_cut": rsc.SNAKE_CUT, "tau_prior": 0.5,
                               "unknown_quantile": CHOSEN_QUANTILE, "rows": rows}, indent=1, default=str) + "\n")
    for name, r in rows.items():
        v = r["validation"]
        print(name, {"calib_bound": round(r["calibration"]["bound_behind_gate"], 4),
                     "val_who_recall": round(v["who_recall"], 4), "val_false_alarm": round(v["false_alarm"], 4),
                     "val_verdicts": {k: v["verdicts"][k] for k in ("dangerous", "not_listed", "unknown")},
                     "unseen": {k: v["unknown_species_verdicts"][k] for k in ("dangerous", "not_listed", "unknown")}})


if __name__ == "__main__":
    main()
