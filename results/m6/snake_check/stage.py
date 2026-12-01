"""Stage the private Kaggle dataset for distil_oi_v3: distil_oi's data plus the new kinds, with M5's refusal checks.

results/m5/g4/scripts/stage_dataset.py does the work unchanged (no snake training photographer in calibration or
validation; no non-snake training owner in notebook 19's validation or test split; no non-snake training photo within
8 pHash bits of a validation or test photo, read from stored hashes). Only the paths are set here, and the M5
round-two lookalikes (negatives_v2) are refused, because distil_oi did not train on them.

Usage: python -I stage.py --work <work-dirs/ds-lab-feasibility> --new <set> [--new <set> ...] --out <folder>
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "results/m5/g4/scripts"))
import stage_dataset  # noqa: E402

DATASET = {"title": "sg-m6-g4-train", "id": "vikas25s/sg-m6-g4-train", "licenses": [{"name": "other"}],
           "isPrivate": True}
NOT_IN_DISTIL_OI = "negatives_v2"


def main(args):
    work = Path(args.work).resolve()
    if any(Path(folder).name == NOT_IN_DISTIL_OI for folder in args.new):
        raise ValueError(f"{NOT_IN_DISTIL_OI} is not part of distil_oi's data")
    probe = work / "m5-g4-probe"
    stage_dataset.PROBE, stage_dataset.HARD = probe, probe / "hard_negatives"
    stage_dataset.CALIBRATION, stage_dataset.VALIDATION = (probe / "results/snakes_calib.csv",
                                                           probe / "results/snakes_val_all.csv")
    stage_dataset.METADATA = work / "kaggle/clean_build/out/metadata.csv"
    stage_dataset.NB19 = work / "kaggle/m4_runs/non_snake/out_full/manifest.csv"
    stage_dataset.main(argparse.Namespace(new=[str(Path(f).resolve()) for f in args.new], out=args.out))
    (Path(args.out) / "dataset-metadata.json").write_text(json.dumps(DATASET, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--new", action="append", default=[])
    parser.add_argument("--out", required=True)
    main(parser.parse_args())
