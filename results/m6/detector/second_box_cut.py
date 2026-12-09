"""A minimum score for every box after the first: does it keep the retrained detector's multi-snake gain and drop its
phantom boxes?

On the frozen validation sets (val_sets.json) the retrained detectors find both snakes in more pairs than M4 but add
second boxes on one-snake photos and non-snakes; the phantoms we looked at (a crack, a glove, a leaf, a branch, a
bracelet, a pipe) score 0.27-0.57 while the snake scores 0.7-0.9. Rule: the app's boxes (split_pass.APP_RULE), then
keep the top box and only those others scoring at least `cut`.

Each set is split in two at random (seed 42). The cut is chosen on the FIT half only, by a rule fixed before any
result was read: the lowest cut at which the fit half meets the M6 pass mark scaled to its size (one-snake photos
with 2+ boxes at most 0.3%, non-snakes with 2+ boxes at most 1 in 600); the detector with the most pairs found on the
fit half at its cut wins. The CHECK half is only scored, and every detector is shown on it at its own cut.

Usage: python second_box_cut.py --work <ds-lab-feasibility folder> --detectors M4=<onnx> n320=<onnx> n640=<onnx>
"""
import argparse
import json
import pickle
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "multi_snake"))
import split_pass as sp  # noqa: E402

CUTS = np.round(np.arange(0.25, 0.81, 0.05), 2)
ONE_SNAKE_MAX_SHARE, NONSNAKE_MAX_SHARE = 0.003, 1 / 600
SEED = 42
OUT = HERE / "second_box_cut.json"


def app_boxes(detect, rgb):
    raw = detect(rgb)
    tiled = sp.tile_boxes(detect, rgb) if not raw or raw[0][0] < sp.APP_RULE[0] else None
    return sp.rule(raw, tiled, *sp.APP_RULE)


def with_cut(boxes, cut):
    return boxes[:1] + [b for b in boxes[1:] if b[0] >= cut]


def all_boxes(detect, load, sets, work):
    snakes, nonsnakes = work / "m5-g4-probe/photos/snakes", work / "m5-g4-probe/photos/val_nonsnake"
    out = {"one_snake": [app_boxes(detect, load(snakes / e["path"])) for e in sets["one_snake"]],
           "nonsnake": [app_boxes(detect, load(nonsnakes / e["path"])) for e in sets["nonsnake"]], "pairs": []}
    for i, p in enumerate(sets["pairs"]):
        img, gts = sp.compose(load(snakes / p["a"]["path"]), p["box_a"], load(snakes / p["b"]["path"]), p["box_b"],
                              i % 2 == 0)
        out["pairs"].append((app_boxes(detect, img), gts))
    return out


def score(boxes, halves, half, cut):
    pick = lambda name: [b for b, h in zip(boxes[name], halves[name]) if h == half]
    one, non, pairs = pick("one_snake"), pick("nonsnake"), pick("pairs")
    both = sum(all(any(sp.iou(g[1], gt) >= sp.MATCH_IOU for g in with_cut(b, cut)) for gt in gts) for b, gts in pairs)
    return {"cut": float(cut), "pairs": len(pairs), "pairs_both_found": int(both),
            "one_snake": len(one), "one_snake_2plus": sum(len(with_cut(b, cut)) >= 2 for b in one),
            "one_snake_no_box": sum(len(b) == 0 for b in one),
            "nonsnake": len(non), "nonsnake_2plus": sum(len(with_cut(b, cut)) >= 2 for b in non)}


def passes(row):
    return (row["one_snake_2plus"] <= ONE_SNAKE_MAX_SHARE * row["one_snake"]
            and row["nonsnake_2plus"] <= NONSNAKE_MAX_SHARE * row["nonsnake"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--detectors", nargs="+", required=True, help="name=path.onnx")
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    sets = json.loads((HERE / "val_sets.json").read_text())
    rng = random.Random(SEED)
    halves = {name: [rng.random() < 0.5 for _ in sets[name]] for name in ("one_snake", "nonsnake", "pairs")}
    settings = json.loads(sp.SETTINGS_FILE.read_text())
    load = sp.photo_loader(settings)
    result = {}
    for spec in args.detectors:
        name, path = spec.split("=", 1)
        cache = args.cache / f"{name}.pkl" if args.cache else None
        if cache and cache.exists():
            boxes = pickle.loads(cache.read_bytes())
        else:
            boxes = all_boxes(sp.OnnxDetector(path, settings), load, sets, args.work)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(pickle.dumps(boxes))
        fit = [score(boxes, halves, True, c) for c in CUTS]
        chosen = next((r for r in fit if passes(r)), None)
        result[name] = {"fit": fit, "chosen_cut": None if chosen is None else chosen["cut"],
                        "check_at_chosen": None if chosen is None else score(boxes, halves, False, chosen["cut"]),
                        "check_no_cut": score(boxes, halves, False, 0.0)}
        print(name, "cut", result[name]["chosen_cut"], "check", result[name]["check_at_chosen"], flush=True)
    passing = {n: r for n, r in result.items() if r["chosen_cut"] is not None}
    winner = max(passing, key=lambda n: next(f for f in passing[n]["fit"] if f["cut"] == passing[n]["chosen_cut"])
                 ["pairs_both_found"]) if passing else None
    OUT.write_text(json.dumps({"winner": winner, "detectors": result}, indent=1) + "\n")
    print("winner:", winner)


if __name__ == "__main__":
    main()
