"""Two checks on each extra box. Do they keep the retrained detector's multi-snake gain and drop its phantoms?

The retrained detectors find both snakes in more validation pairs than M4 but add second boxes on cracks, gloves,
leaves and pipes (README, second_box_cut.py). Rule tested here: the app's boxes (split_pass.APP_RULE), then keep the
top box and every other box whose crop (padded by PAD of its size on each side) the M5 snake check passes at the
app's own cut. Nothing is fitted, so every set is scored whole.

Pass mark, fixed before any result was read (the M6 mark of second_box_cut.py, on the whole sets):
  one-snake photos with 2+ boxes <= 3 of 1,000; non-snakes with 2+ boxes <= 1 of 600;
  one-snake photos with no box no worse than M4 (the rule never removes the top box, so this cannot change);
  pairs with both snakes found above M4's 90 of 300.
The detector that passes with the most pairs wins. The negative control (boxes matched to the next pair's true boxes)
must stay at or under 5% or the result is void.

Second check, after the first one failed its mark (`verify_boxes.json`, crop check): the share of each extra box the
U-Net's snake mask covers, from the whole-photo mask the app already computes (no extra model run on the phone).
Extra boxes covered below `cut` are dropped. The cut is fitted as in second_box_cut.py: seed-42 halves; the lowest cut
in MASK_CUTS at which the FIT half meets the same mark scaled to its size (one-snake 2+ boxes <= 0.3%, non-snakes 2+
boxes <= 1 in 600); the CHECK half is only scored, and must also find both snakes in more pairs than M4 on that half.

Usage: python verify_boxes.py --work <ds-lab-feasibility folder> --cache <box_cache folder> --detectors M4 n320 n640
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
sys.path.insert(0, str(HERE.parent / "video_gate"))
import split_pass as sp  # noqa: E402
from snake_check_video import SNAKE_CUT, SnakeCheck  # noqa: E402

SNAKE_CHECK_ONNX = "m5-results/g4/runs/distil_oi/snake_check.onnx"
PAD = 0.1
M4_PAIRS = 90
ONE_SNAKE_MAX, NONSNAKE_MAX, CONTROL_MAX_SHARE = 3, 1, 0.05
ONE_SNAKE_SHARE, NONSNAKE_SHARE = 0.003, 1 / 600
OUT = HERE / "verify_boxes.json"
MASK_OUT = HERE / "verify_boxes_mask.json"
MASK_CUTS = np.round(np.arange(0.05, 0.61, 0.05), 2)
MODELS = "m5-results/test/g5/models_frozen"
SEED = 42


def crop(rgb, box):
    x1, y1, x2, y2 = box
    px, py = PAD * (x2 - x1), PAD * (y2 - y1)
    h, w = rgb.shape[:2]
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return np.ascontiguousarray(rgb[y1:y2, x1:x2])


def verified(boxes, rgb, check):
    extra = boxes[1:]
    if not extra:
        return boxes
    p = check.p_snake_batch([crop(rgb, b[1]) for b in extra])
    return boxes[:1] + [b for b, s in zip(extra, p) if s >= SNAKE_CUT]


def both_found(boxes, gts):
    return all(any(sp.iou(b[1], gt) >= sp.MATCH_IOU for b in boxes) for gt in gts)


def score(boxes, sets, work, load, check):
    snakes, nonsnakes = work / "m5-g4-probe/photos/snakes", work / "m5-g4-probe/photos/val_nonsnake"
    one = [verified(b, load(snakes / e["path"]), check) for b, e in zip(boxes["one_snake"], sets["one_snake"])]
    non = [verified(b, load(nonsnakes / e["path"]), check) for b, e in zip(boxes["nonsnake"], sets["nonsnake"])]
    pairs = []
    for i, ((b, gts), p) in enumerate(zip(boxes["pairs"], sets["pairs"])):
        img, _ = sp.compose(load(snakes / p["a"]["path"]), p["box_a"], load(snakes / p["b"]["path"]), p["box_b"],
                            i % 2 == 0)
        pairs.append((verified(b, img, check), gts))
    control = sum(both_found(b, pairs[(i + 1) % len(pairs)][1]) for i, (b, _) in enumerate(pairs))
    row = {"pairs_both_found": sum(both_found(b, gts) for b, gts in pairs),
           "pairs_both_found_before": sum(both_found(b, gts) for b, gts in boxes["pairs"]),
           "one_snake_2plus": sum(len(b) >= 2 for b in one),
           "one_snake_2plus_before": sum(len(b) >= 2 for b in boxes["one_snake"]),
           "one_snake_no_box": sum(len(b) == 0 for b in one),
           "nonsnake_2plus": sum(len(b) >= 2 for b in non),
           "nonsnake_2plus_before": sum(len(b) >= 2 for b in boxes["nonsnake"]),
           "control_both_found": control}
    row["passes"] = (row["one_snake_2plus"] <= ONE_SNAKE_MAX and row["nonsnake_2plus"] <= NONSNAKE_MAX
                     and row["pairs_both_found"] > M4_PAIRS)
    row["control_ok"] = control <= CONTROL_MAX_SHARE * len(pairs)
    return row


def coverage(mask, box):
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    window = mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    return float(window.mean()) if window.size else 0.0


def mask_rows(boxes, sets, work, load, pipeline):
    """Per photo: the boxes with each box's mask coverage, plus the pairs' true boxes."""
    snakes, nonsnakes = work / "m5-g4-probe/photos/snakes", work / "m5-g4-probe/photos/val_nonsnake"
    covered = lambda bs, rgb: [(b, coverage(pipeline.gate(rgb)[1], b[1])) for b in bs] if len(bs) > 1 else \
        [(b, 1.0) for b in bs]
    out = {"one_snake": [covered(b, load(snakes / e["path"])) for b, e in zip(boxes["one_snake"], sets["one_snake"])],
           "nonsnake": [covered(b, load(nonsnakes / e["path"])) for b, e in zip(boxes["nonsnake"], sets["nonsnake"])],
           "pairs": []}
    for i, ((b, gts), p) in enumerate(zip(boxes["pairs"], sets["pairs"])):
        img, _ = sp.compose(load(snakes / p["a"]["path"]), p["box_a"], load(snakes / p["b"]["path"]), p["box_b"],
                            i % 2 == 0)
        out["pairs"].append((covered(b, img), gts))
    return out


def kept(covered, cut):
    return [b for k, (b, c) in enumerate(covered) if k == 0 or c >= cut]


def mask_score(rows, halves, half, cut):
    pick = lambda name: [r for r, h in zip(rows[name], halves[name]) if h == half]
    one, non, pairs = pick("one_snake"), pick("nonsnake"), pick("pairs")
    return {"cut": float(cut), "pairs": len(pairs),
            "pairs_both_found": sum(both_found(kept(c, cut), gts) for c, gts in pairs),
            "one_snake": len(one), "one_snake_2plus": sum(len(kept(c, cut)) >= 2 for c in one),
            "nonsnake": len(non), "nonsnake_2plus": sum(len(kept(c, cut)) >= 2 for c in non),
            "control_both_found": sum(both_found(kept(c, cut), pairs[(i + 1) % len(pairs)][1])
                                      for i, (c, _) in enumerate(pairs))}


def mask_main(args, sets, settings, load):
    pipeline = sp.ref.Pipeline(args.work / MODELS)
    rng = random.Random(SEED)
    halves = {name: [rng.random() < 0.5 for _ in sets[name]] for name in ("one_snake", "nonsnake", "pairs")}
    result = {}
    for name in args.detectors:
        cache = args.cache / f"{name}_mask.pkl"
        if cache.exists():
            rows = pickle.loads(cache.read_bytes())
        else:
            rows = mask_rows(pickle.loads((args.cache / f"{name}.pkl").read_bytes()), sets, args.work, load, pipeline)
            cache.write_bytes(pickle.dumps(rows))
        fit = [mask_score(rows, halves, True, c) for c in MASK_CUTS]
        chosen = next((r for r in fit if r["one_snake_2plus"] <= ONE_SNAKE_SHARE * r["one_snake"]
                       and r["nonsnake_2plus"] <= NONSNAKE_SHARE * r["nonsnake"]), None)
        check = None if chosen is None else mask_score(rows, halves, False, chosen["cut"])
        m4_check = mask_score(pickle.loads((args.cache / "M4_mask.pkl").read_bytes()), halves, False, 1.01) \
            if (args.cache / "M4_mask.pkl").exists() else None
        result[name] = {"fit": fit, "chosen_cut": None if chosen is None else chosen["cut"], "check": check,
                        "check_no_cut": mask_score(rows, halves, False, 0.0), "m4_check_top_only": m4_check}
        print(name, "cut", result[name]["chosen_cut"], "check", check, flush=True)
    MASK_OUT.write_text(json.dumps(result, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--detectors", nargs="+", required=True)
    parser.add_argument("--mask", action="store_true", help="the mask-coverage check instead of the crop check")
    args = parser.parse_args()
    sets = json.loads((HERE / "val_sets.json").read_text())
    settings = json.loads(sp.SETTINGS_FILE.read_text())
    if args.mask:
        return mask_main(args, sets, settings, sp.photo_loader(settings))
    load, check = sp.photo_loader(settings), SnakeCheck(args.work / SNAKE_CHECK_ONNX, sp.ref, settings)
    result = {}
    for name in args.detectors:
        result[name] = score(pickle.loads((args.cache / f"{name}.pkl").read_bytes()), sets, args.work, load, check)
        print(name, result[name], flush=True)
    passing = [n for n, r in result.items() if r["passes"] and r["control_ok"]]
    winner = max(passing, key=lambda n: result[n]["pairs_both_found"]) if passing else None
    OUT.write_text(json.dumps({"winner": winner, "pad": PAD, "snake_cut": SNAKE_CUT, "detectors": result},
                              indent=1) + "\n")
    print("winner:", winner)


if __name__ == "__main__":
    main()
