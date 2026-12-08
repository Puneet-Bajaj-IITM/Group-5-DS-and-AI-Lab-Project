"""Score detectors on real multi-snake photos: Open Images train photos with human-drawn snake boxes.

The validation pairs in val_sets.json are two one-snake photos joined together, and our own dataset has almost no real
multi-snake photos (its two-box labels are nearly all a whole-snake box with a head or coil box inside it). Open Images
snake photos were never used to train any of our detectors, and their boxes are drawn by people.

Kept: photos whose snake boxes are all individual (IsGroupOf 0) and real (IsDepiction 0). Multi: 2+ such boxes.
One: exactly one box, a fixed sample (seed 42) of ONE_SAMPLE photos, for extra boxes on single snakes.
A snake counts as found when a box of its own from the app's rule (split_pass.APP_RULE) has IoU >= split_pass.MATCH_IOU
with it; boxes and snakes are matched one to one, so one box over two snakes finds only one of them.
Negative control: each multi photo's boxes matched against the next photo's true boxes (scaled to its size); must stay
at or under 5% of photos.

Usage: python score_real.py --boxes <train_snake_boxes.csv> --images <folder of <ImageID>.jpg> --detectors name=onnx ...
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "multi_snake"))
sys.path.insert(0, str(HERE))
import split_pass as sp  # noqa: E402
from second_box_cut import app_boxes  # noqa: E402

ONE_SAMPLE, SEED, CONTROL_MAX_SHARE = 500, 42, 0.05
OUT = HERE / "score_real.json"
COLUMNS = ["ImageID", "Source", "LabelName", "Confidence", "XMin", "XMax", "YMin", "YMax", "IsOccluded",
           "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside"]


def photo_sets(boxes_csv):
    boxes = pd.read_csv(boxes_csv, header=None, usecols=range(len(COLUMNS)), names=COLUMNS)
    bad = boxes.groupby("ImageID")[["IsGroupOf", "IsDepiction"]].max().max(axis=1)
    boxes = boxes[boxes["ImageID"].isin(bad[bad == 0].index)]
    count = boxes.groupby("ImageID").size()
    multi = sorted(count[count >= 2].index)
    one = count[count == 1].sample(n=min(ONE_SAMPLE, int((count == 1).sum())), random_state=SEED).index
    return boxes, multi, sorted(one)


def true_boxes(boxes, image_id, height, width):
    rows = boxes[boxes["ImageID"] == image_id]
    return [[r.XMin * width, r.YMin * height, r.XMax * width, r.YMax * height] for r in rows.itertuples()]


def found(got, gts):
    """Which true snakes get a box of their own: pairs matched one to one, best IoU first, at IoU >= MATCH_IOU."""
    pairs = sorted(((sp.iou(b[1], gt), i, j) for i, b in enumerate(got) for j, gt in enumerate(gts)), reverse=True)
    used_box, hit = set(), [False] * len(gts)
    for value, i, j in pairs:
        if value >= sp.MATCH_IOU and i not in used_box and not hit[j]:
            used_box.add(i)
            hit[j] = True
    return hit


def score(detect, load, boxes, multi, one, images):
    rows = []
    for image_id in multi:
        rgb = load(images / f"{image_id}.jpg")
        gts = true_boxes(boxes, image_id, *rgb.shape[:2])
        rows.append({"id": image_id, "shape": rgb.shape[:2], "gts": gts, "got": app_boxes(detect, rgb)})
    hits = [found(r["got"], r["gts"]) for r in rows]
    control = 0
    for i, r in enumerate(rows):
        nxt = rows[(i + 1) % len(rows)]
        sy, sx = r["shape"][0] / nxt["shape"][0], r["shape"][1] / nxt["shape"][1]
        moved = [[g[0] * sx, g[1] * sy, g[2] * sx, g[3] * sy] for g in nxt["gts"]]
        control += all(found(r["got"], moved))
    singles = [app_boxes(detect, load(images / f"{image_id}.jpg")) for image_id in one]
    return {"multi_photos": len(rows), "multi_all_found": sum(all(h) for h in hits),
            "snakes": sum(len(h) for h in hits), "snakes_found": sum(sum(h) for h in hits),
            "multi_two_plus_boxes": sum(len(r["got"]) >= 2 for r in rows),
            "one_photos": len(singles), "one_2plus": sum(len(b) >= 2 for b in singles),
            "one_no_box": sum(len(b) == 0 for b in singles),
            "control_all_found": control, "control_ok": control <= CONTROL_MAX_SHARE * len(rows),
            "per_photo": [{"id": r["id"], "found": h, "boxes": len(r["got"])} for r, h in zip(rows, hits)]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--detectors", nargs="+", required=True, help="name=path.onnx")
    args = parser.parse_args()
    boxes, multi, one = photo_sets(args.boxes)
    have = {p.stem for p in args.images.glob("*.jpg")}
    multi, one = [i for i in multi if i in have], [i for i in one if i in have]
    settings = json.loads(sp.SETTINGS_FILE.read_text())
    load = sp.photo_loader(settings)
    result = {"multi_ids": multi, "one_ids": one}
    for spec in args.detectors:
        name, path = spec.split("=", 1)
        result[name] = score(sp.OnnxDetector(path, settings), load, boxes, multi, one, args.images)
        print(name, {k: v for k, v in result[name].items() if k != "per_photo"}, flush=True)
    OUT.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
