"""Run a filled-in training kernel on CPU over a tiny copy of the staged dataset (the template's G4_SMOKE mode).

The tiny copy keeps a few non-snake photos from every origin, with the staged lists' own paths, and stands the
calibration snakes on the laptop in for the training snakes (the training snakes are only on Kaggle). BioCLIP is read
from local weights, so nothing is downloaded.

Usage: python smoke.py --staged <kaggle_dataset> --snakes <photos/snakes> --kernel <kernel .py> --bioclip <weights>
                       --out <folder>
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

PER_ORIGIN = 4
SNAKES = 16
SCORED = 10
NEW_SUFFIX = "_v3"


def tiny_copy(staged, snakes_root, ours):
    ours.mkdir(parents=True, exist_ok=True)
    score = pd.read_csv(staged / "snakes_score.csv")
    score = score[[(snakes_root / p).exists() for p in score["path"]]]
    score[score["set"].eq("calib")].head(SNAKES).drop(columns="set").to_csv(ours / "snakes_train.csv", index=False)
    score.groupby("set").head(SCORED // 2).to_csv(ours / "snakes_score.csv", index=False)
    for name in ("nonsnake_train.csv", "nonsnake_val.csv"):
        rows = pd.read_csv(staged / name)
        if "origin" in rows:  # the new sets first, so the template's few smoke photos include them
            rows = rows.groupby("origin").head(PER_ORIGIN)
            rows = rows.sort_values("origin", key=lambda o: ~o.str.endswith(NEW_SUFFIX), kind="stable")
        else:
            rows = rows.head(PER_ORIGIN)
        for path in rows["path"]:
            (ours / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(staged / path, ours / path)
        rows.to_csv(ours / name, index=False)
    shutil.copyfile(staged / "g4_data_manifest.json", ours / "g4_data_manifest.json")


def main(args):
    out = Path(args.out).resolve()
    ours, run = out / "ours", out / "run"
    shutil.rmtree(out, ignore_errors=True)
    tiny_copy(Path(args.staged), Path(args.snakes), ours)
    run.mkdir(parents=True)
    env = {**os.environ, "G4_SMOKE": "1", "G4_SNAKES": str(Path(args.snakes).resolve()), "G4_OURS": str(ours),
           "G4_OUT": str(run), "G4_BIOCLIP_WEIGHTS": str(Path(args.bioclip).resolve())}
    subprocess.run([sys.executable, "-I", str(Path(args.kernel).resolve())], env=env, check=True)
    config = json.loads((run / "train_config.json").read_text())
    scores = pd.read_csv(run / "scores_torch.csv")
    print(json.dumps({"variant": config["variant"], "epochs_run": len(config["history"]),
                      "training_photos": config["training_photos"], "scored_rows": len(scores),
                      "finite_logits": bool(scores.filter(like="logit_").notna().all().all())}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("staged", "snakes", "kernel", "bioclip", "out"):
        parser.add_argument(f"--{name}", required=True)
    main(parser.parse_args())
