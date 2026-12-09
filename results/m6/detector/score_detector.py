"""Score a detector.onnx on frozen validation sets with the multi-snake measurement (results/m6/multi_snake/split_pass.py).

freeze (once, with the M4 detector): writes val_sets.json, the 1,000 one-snake photos, the 600 non-snakes and the 300
  pairs exactly as split_pass.py draws them (each pair photo's M4 sure box is its truth), as paths under the dataset
  with each file's SHA-1, so a Kaggle run scores the same photos and the numbers compare.
score: every rule on every set, plus a negative control: each pair's boxes matched against the next pair's truth.
  The control must find both snakes in almost no pair; if it does, the instrument is broken and the run stops.

Usage: python score_detector.py freeze --detector <M4 detector.onnx> --work <ds-lab-feasibility folder>
       python score_detector.py score --detector <detector.onnx> --snakes <folder holding val/> \
           --nonsnakes <folder holding the 600 non-snakes> --out <result.json>
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "multi_snake"))
import split_pass as sp  # noqa: E402

VAL_SETS = HERE / "val_sets.json"
CONTROL_SHIFT = 1        # the control pairs each composed photo with the next pair's truth
CONTROL_MAX_BOTH = 0.05  # the control may find both snakes in at most this share of pairs
APP = sp.name(*sp.APP_RULE)
BASE = sp.name(*sp.SETTINGS[0])


def sha1(path):
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def entry(path, root):
    return {"path": Path(path).relative_to(root).as_posix(), "sha1": sha1(path)}


def freeze(args):
    settings = json.loads(sp.SETTINGS_FILE.read_text())
    detect, load = sp.OnnxDetector(args.detector, settings), sp.photo_loader(settings)
    snake_root = args.work / "m5-g4-probe/photos/snakes"
    nonsnake_root = args.work / "m5-g4-probe/photos/val_nonsnake"
    snakes = sorted((snake_root / "val").rglob("*.jpg"))
    pairs = sp.select_pairs(detect, snakes, load)
    sets = {"detector_sha1": sha1(args.detector),
            "one_snake": [entry(p, snake_root) for p in random.Random(sp.SEED).sample(snakes, sp.N_ONE)],
            "nonsnake": [entry(p, nonsnake_root) for p in sorted(nonsnake_root.rglob("*.jpg"))],
            "pairs": [{"a": entry(pa, snake_root), "box_a": ba, "b": entry(pb, snake_root), "box_b": bb}
                      for pa, ba, pb, bb in pairs]}
    VAL_SETS.write_text(json.dumps(sets) + "\n")
    print({k: len(v) for k, v in sets.items() if isinstance(v, list)}, "->", VAL_SETS)


def checked(entries, root):
    """The frozen paths, after checking every file under root is the one frozen."""
    wrong = [e["path"] for e in entries if sha1(root / e["path"]) != e["sha1"]]
    if wrong:
        raise ValueError(f"{len(wrong)} photos differ from val_sets.json, e.g. {wrong[:3]}")
    return [e["path"] for e in entries]


def score(detector, snake_root, nonsnake_root, limit=None):
    """The measurement on the frozen sets (the first `limit` of each, for a smoke run) and the control."""
    sets = json.loads(VAL_SETS.read_text())
    settings = json.loads(sp.SETTINGS_FILE.read_text())
    detect, load = sp.OnnxDetector(detector, settings), sp.photo_loader(settings)
    snake, nonsnake = (lambda path: load(snake_root / path)), (lambda path: load(nonsnake_root / path))
    pairs = sets["pairs"][:limit]
    checked([e for p in pairs for e in (p["a"], p["b"])], snake_root)
    composed = sp.run_pairs(detect, [(p["a"]["path"], p["box_a"], p["b"]["path"], p["box_b"]) for p in pairs], snake)
    result = {"detector_input_size": detect.size,
              "one_snake_val": sp.count_boxes(detect, checked(sets["one_snake"][:limit], snake_root), snake),
              "nonsnake_val": sp.count_boxes(detect, checked(sets["nonsnake"][:limit], nonsnake_root), nonsnake),
              "pairs_val": sp.find_pairs(composed),
              "control_pairs_wrong_truth": sp.find_pairs(composed, control_shift=CONTROL_SHIFT)}
    result["summary"] = summary(result)
    control = result["summary"]["control_both_share"]
    if control > CONTROL_MAX_BOTH:
        raise AssertionError(f"the control found both snakes in {control:.1%} of pairs: the instrument is broken")
    return result


def summary(result):
    one, non, pairs = result["one_snake_val"], result["nonsnake_val"], result["pairs_val"]
    control = result["control_pairs_wrong_truth"]
    return {rule: {"pairs_both_found": pairs["found"][rule]["both"], "pairs": pairs["pairs"],
                   "one_snake_2plus_boxes": one["counts"][rule]["2+ boxes"],
                   "one_snake_no_box": one["counts"][rule]["0 boxes"], "one_snake_photos": one["photos"],
                   "nonsnake_2plus_boxes": non["counts"][rule]["2+ boxes"],
                   "nonsnake_any_box": non["photos"] - non["counts"][rule]["0 boxes"], "nonsnake_photos": non["photos"]}
            for rule in (BASE, APP)} | {"control_both_share": control["found"][APP]["both"] / control["pairs"]}


def main(args):
    if args.command == "freeze":
        return freeze(args)
    result = score(args.detector, args.snakes, args.nonsnakes, args.limit)
    args.out.write_text(json.dumps(result, indent=1, default=str) + "\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("freeze", "score"))
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--snakes", type=Path)
    parser.add_argument("--nonsnakes", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=int)
    main(parser.parse_args())
