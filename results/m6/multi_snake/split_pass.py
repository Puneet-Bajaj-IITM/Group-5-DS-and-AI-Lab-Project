"""Second detector pass on two overlapping halves when the top box is unconfident: does it find the second snake
without phantom boxes? Validation photos only.

Why: on two snakes side by side, the 320 px detector's top box spans both at a low score (0.24-0.30), while each
half alone scores 0.73-0.85. Rule (one place, as the app runs it, app/lib/inference/detections.dart):
  base  = snakeBoxes: score >= 0.25, NMS IoU 0.5, containment 0.6, at most 3
  split = when the top base box scores under TRIGGER (and the top raw box at least FLOOR), run the detector on the
          two halves along the long side (0-60% and 40-100%); keep tile boxes scoring >= TILE_SCORE and at least
          EDGE of the long side from their tile's inner cut through the same NMS + containment; if that leaves 2+
          snakes they replace the base boxes, else the base boxes stand.
Sets: 1,000 one-snake validation photos (seed 42, the extra_boxes.py sample) and the 600 validation non-snakes for
phantom boxes; 300 validation pairs (two photos with one sure box each, 150 side by side, 150 stacked) for how
often both snakes are found (IoU >= 0.3 with each photo's own box).

The detector is a parameter (OnnxDetector), so a retrained detector is scored by the same code (results/m6/detector).
Usage (M5, the M4 detector): python split_pass.py --detector <detector.onnx> --work <ds-lab-feasibility folder>
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extra_boxes import boxes, iou, ref  # noqa: E402

SETTINGS_FILE = HERE.parents[2] / "app/assets/model/pipeline.json"
MIN_SCORE, NMS_IOU, CONTAIN, MAX_SNAKES, FLOOR = 0.25, 0.5, 0.6, 3, 0.05
TILE = 0.6  # each half covers 60% of the long side, so they overlap by 20%
SEED, N_ONE, N_PAIRS, POOL, SURE, MATCH_IOU = 42, 1000, 300, 3000, 0.5, 0.3
PAIR_SIDE = 700  # a pair is joined at this height (side by side) or width (stacked)
# (trigger, tile score, edge, floor); None is the base rule. The app ships the last one.
SETTINGS = [(None, None, None, None)] + [(0.6, 0.6, 0.02, f) for f in (None, 0.1, 0.15)]
APP_RULE = (0.6, 0.6, 0.02, 0.1)


class OnnxDetector:
    """A detector exported as the app's detector.onnx: detect(rgb) gives (score, box) pairs after NMS, best first."""

    def __init__(self, path, settings, threads=1):
        options = ort.SessionOptions()
        options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.size = self.session.get_inputs()[0].shape[2]
        self.pad, self.cls = settings["detector"]["pad_value"], settings["detector"]["snake_class"]

    def __call__(self, rgb, floor=FLOOR):
        out = self.session.run(None, {"images": ref.detector_input(rgb, self.size, self.pad)})[0]
        return boxes(out, rgb.shape[1], rgb.shape[0], self.size, self.cls, floor)


def containment(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    return w * h / min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))


def keep(cands):
    kept = []
    for c in sorted(cands, key=lambda c: -c[0]):
        if all(iou(k[1], c[1]) < NMS_IOU and containment(k[1], c[1]) < CONTAIN for k in kept):
            kept.append(c)
            if len(kept) == MAX_SNAKES: break
    return kept


def tiles(rgb):
    """The two overlapping halves along the long side, as (image, x offset, y offset)."""
    h, w = rgb.shape[:2]
    if w >= h:
        cut = round(w * TILE)
        return [(rgb[:, :cut], 0, 0), (rgb[:, w - cut:], w - cut, 0)]
    cut = round(h * TILE)
    return [(rgb[:cut], 0, 0), (rgb[h - cut:], 0, h - cut)]


def tile_boxes(detect, rgb):
    """Every tile box in photo pixels, with how far it stays from its tile's inner cut (share of the long side)."""
    h, w = rgb.shape[:2]
    long = max(h, w)
    out = []
    for i, (part, dx, dy) in enumerate(tiles(rgb)):
        ph, pw = part.shape[:2]
        for sc, b in detect(part):
            if w >= h:
                gap = (pw - b[2]) if i == 0 else b[0]
            else:
                gap = (ph - b[3]) if i == 0 else b[1]
            out.append((sc, [b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy], gap / long))
    return out


def rule(raw, tiled, trigger, tile_score, edge=None, floor=None):
    base = keep([c for c in raw if c[0] >= MIN_SCORE])
    if trigger is None or (base and base[0][0] >= trigger) or tiled is None:
        return base
    if floor is not None and (not raw or raw[0][0] < floor):
        return base  # nothing snake-like at all: no second look (keeps empty live scenes at one detector run)
    split = keep([c[:2] for c in tiled if c[0] >= tile_score and (edge is None or c[2] >= edge)])
    return split if len(split) >= 2 else base


def name(t, ts, e, f=None):
    return ("base" if t is None else f"split trigger<{t} tile>={ts}" + ("" if e is None else f" edge>={e}")
            + ("" if f is None else f" top>={f}"))


def compose(a, ba, b, bb, side):
    """Two photos joined (side by side at the same height, or stacked at the same width), with each box moved."""
    if side:
        sa, sb = PAIR_SIDE / a.shape[0], PAIR_SIDE / b.shape[0]
        a2 = cv2.resize(a, (round(a.shape[1] * sa), PAIR_SIDE), interpolation=cv2.INTER_AREA)
        b2 = cv2.resize(b, (round(b.shape[1] * sb), PAIR_SIDE), interpolation=cv2.INTER_AREA)
        img = np.concatenate([a2, b2], axis=1)
        gta = [v * sa for v in ba]
        gtb = [bb[0] * sb + a2.shape[1], bb[1] * sb, bb[2] * sb + a2.shape[1], bb[3] * sb]
    else:
        sa, sb = PAIR_SIDE / a.shape[1], PAIR_SIDE / b.shape[1]
        a2 = cv2.resize(a, (PAIR_SIDE, round(a.shape[0] * sa)), interpolation=cv2.INTER_AREA)
        b2 = cv2.resize(b, (PAIR_SIDE, round(b.shape[0] * sb)), interpolation=cv2.INTER_AREA)
        img = np.concatenate([a2, b2], axis=0)
        gta = [v * sa for v in ba]
        gtb = [bb[0] * sb, bb[1] * sb + a2.shape[0], bb[2] * sb, bb[3] * sb + a2.shape[0]]
    return img, [gta, gtb]


def count_boxes(detect, photos, load):
    """Per rule, the photos given 2+ boxes, and the photos given none (a missed snake, or a correct no-snake)."""
    needs_tiles = max(t for t, *_ in SETTINGS if t is not None)
    counts = {name(*k): {"2+ boxes": 0, "0 boxes": 0} for k in SETTINGS}
    examples = {name(*k): [] for k in SETTINGS}
    for path in photos:
        rgb = load(path)
        raw = detect(rgb)
        tiled = tile_boxes(detect, rgb) if not raw or raw[0][0] < needs_tiles else None
        for k in SETTINGS:
            found = len(rule(raw, tiled, *k))
            counts[name(*k)]["2+ boxes"] += found >= 2
            counts[name(*k)]["0 boxes"] += found == 0
            if found >= 2:
                examples[name(*k)].append(str(path))
    return {"photos": len(photos), "counts": counts, "examples": examples}


def run_pairs(detect, pairs, load):
    """Each pair joined and run: (raw boxes, tile boxes, the two true boxes)."""
    composed = []
    for i, (pa, ba, pb, bb) in enumerate(pairs):
        img, gts = compose(load(pa), ba, load(pb), bb, i % 2 == 0)
        composed.append((detect(img), tile_boxes(detect, img), gts))
    return composed


def find_pairs(composed, control_shift=0):
    """Per rule, how many pairs have both, one or none of their two snakes found. control_shift > 0 matches each
    pair's boxes against the true boxes of the pair that many places on: a control that must find almost none."""
    found = {name(*k): {"both": 0, "one": 0, "none": 0} for k in SETTINGS}
    for i, (raw, tiled, _) in enumerate(composed):
        gts = composed[(i + control_shift) % len(composed)][2]
        for k in SETTINGS:
            got = rule(raw, tiled, *k)
            hits = sum(any(iou(g[1], gt) >= MATCH_IOU for g in got) for gt in gts)
            found[name(*k)][["none", "one", "both"][hits]] += 1
    return {"pairs": len(composed), "side_by_side": (len(composed) + 1) // 2, "found": found}


def select_pairs(detect, snakes, load):
    """Photos with exactly one sure box on their own, two per pair, as (photo a, box a, photo b, box b)."""
    sure = []
    for path in random.Random(SEED + 1).sample(snakes, POOL):
        k = keep([c for c in detect(load(path)) if c[0] >= MIN_SCORE])
        if len(k) == 1 and k[0][0] >= SURE:
            sure.append((path, k[0][1]))
        if len(sure) == 2 * N_PAIRS: break
    return [(*sure[2 * i], *sure[2 * i + 1]) for i in range(N_PAIRS)]


def photo_loader(settings):
    return lambda path: ref.load_photo(path, settings["exposure_fix"])


def main(args):
    settings = json.loads(SETTINGS_FILE.read_text())
    detect, load = OnnxDetector(args.detector, settings), photo_loader(settings)
    snakes = sorted((args.work / "m5-g4-probe/photos/snakes/val").rglob("*.jpg"))
    nonsnakes = sorted((args.work / "m5-g4-probe/photos/val_nonsnake").rglob("*.jpg"))
    result = {"one_snake_val": count_boxes(detect, random.Random(SEED).sample(snakes, N_ONE), load),
              "nonsnake_val": count_boxes(detect, nonsnakes, load),
              "pairs_val": find_pairs(run_pairs(detect, select_pairs(detect, snakes, load), load))}
    args.out.write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({k: v["found"] if "found" in v else {r: c["2+ boxes"] for r, c in v["counts"].items()}
                      for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "split_pass.json")
    main(parser.parse_args())
