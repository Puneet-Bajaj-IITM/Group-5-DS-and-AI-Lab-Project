"""Turn the team's labels_<pack>.json files (labeller.html) into detector training rows for real multi-snake photos.

Only photos marked done are used: skipped photos (one snake, no snake, a tangle) carry no box anyone checked. Each
box is clipped to its photo and dropped if a side is under MIN_SIDE px; of two boxes overlapping at IoU >= DUPLICATE_IOU
one is dropped, because a kept guess plus a redrawn box would teach the detector two boxes per snake, the very error
we are fixing. A photo left with fewer than 2 boxes is dropped. A photo labelled in two files, an unknown photo or a
file of the wrong shape stops the run: those are mistakes to sort out by hand, not to average away.

Writes to --out: images/ (the used photos), labelled.csv (path, photo_id, pack, snake_boxes as pixel JSON, the
columns train_detector.py reads), CREDITS.csv, summary.json, and check_sheet.jpg with SHEET_PHOTOS random photos and
their boxes, to look at before any training. Photos with one box inside another (head boxed apart from its body, or
a small snake on a big coil) are listed in summary.json and always shown on the sheet.

Usage: python read_labels.py --labels labels_pack*.json --candidates candidates.csv --prelabels prelabels.json
                             --images <folder> --out <folder>
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

MIN_SIDE = 6
DUPLICATE_IOU = 0.8
NESTED_COVER = 0.9
MIN_SNAKES = 2
SHEET_PHOTOS = 16
SHEET_TILE = 320
SHEET_COLUMNS = 4
SHEET_LINE = 3
SHEET_COLOUR = (54, 211, 107)
SEED = 42
FOLDER = "inat"
CREDIT_COLUMNS = ["photo_id", "obs_id", "license", "attribution", "taxon"]


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (area(a) + area(b) - inter)


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def covered(inner, outer):
    """The share of inner's area that lies inside outer."""
    w, h = min(inner[2], outer[2]) - max(inner[0], outer[0]), min(inner[3], outer[3]) - max(inner[1], outer[1])
    return max(w, 0) * max(h, 0) / area(inner)


def clean_boxes(boxes, w, h):
    """Clipped to the photo, at least MIN_SIDE px a side, near-duplicates dropped (the larger box kept)."""
    kept = []
    for x1, y1, x2, y2 in sorted(boxes, key=lambda b: -abs((b[2] - b[0]) * (b[3] - b[1]))):
        b = [max(0.0, min(x1, x2)), max(0.0, min(y1, y2)), min(float(w), max(x1, x2)), min(float(h), max(y1, y2))]
        if b[2] - b[0] >= MIN_SIDE and b[3] - b[1] >= MIN_SIDE and all(iou(b, k) < DUPLICATE_IOU for k in kept):
            kept.append(b)
    return kept


def nested(boxes):
    return any(covered(a, b) >= NESTED_COVER for a in boxes for b in boxes if a is not b)


def read_files(files, known):
    """{photo_id: (pack, boxes)} for photos marked done; raises on unknown photos, repeats or a malformed file."""
    done, seen = {}, {}
    for f in files:
        payload = json.loads(Path(f).read_text())
        if not isinstance(payload.get("labels"), dict) or not payload.get("pack"):
            raise ValueError(f"{f}: not a labeller file (needs 'pack' and 'labels')")
        pack = payload["pack"]
        for photo_id, label in payload["labels"].items():
            if photo_id not in known:
                raise ValueError(f"{f}: photo {photo_id} is not a candidate")
            if photo_id in seen:
                raise ValueError(f"photo {photo_id} is labelled in both {seen[photo_id]} and {pack}")
            seen[photo_id] = pack
            if label.get("status") == "done":
                done[photo_id] = (pack, label["boxes"])
    return done, seen


def check_sheet(rows, images, target, must_show):
    """SHEET_PHOTOS photos with their boxes: every nested photo first, the rest drawn at random."""
    rest = [r for r in rows if r["photo_id"] not in must_show]
    picks = [r for r in rows if r["photo_id"] in must_show]
    picks += random.Random(SEED).sample(rest, max(0, min(len(rest), SHEET_PHOTOS - len(picks))))
    if not picks:
        return 0
    rows_n = -(-len(picks) // SHEET_COLUMNS)
    sheet = Image.new("RGB", (SHEET_COLUMNS * SHEET_TILE, rows_n * SHEET_TILE))
    for i, r in enumerate(picks):
        photo = Image.open(images / f"{r['photo_id']}.jpg").convert("RGB")
        draw = ImageDraw.Draw(photo)
        for b in r["boxes"]:
            draw.rectangle(b, outline=SHEET_COLOUR, width=SHEET_LINE)
        photo.thumbnail((SHEET_TILE, SHEET_TILE))
        sheet.paste(photo, (i % SHEET_COLUMNS * SHEET_TILE, i // SHEET_COLUMNS * SHEET_TILE))
    sheet.save(target, quality=90)
    return len(picks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--prelabels", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cands = pd.read_csv(args.candidates, dtype={"photo_id": str, "obs_id": str})
    sizes = json.loads(args.prelabels.read_text())
    done, seen = read_files(args.labels, set(cands["photo_id"]))
    rows, dropped = [], []
    for photo_id, (pack, boxes) in sorted(done.items()):
        kept = clean_boxes(boxes, sizes[photo_id]["w"], sizes[photo_id]["h"])
        (rows if len(kept) >= MIN_SNAKES else dropped).append({"photo_id": photo_id, "pack": pack, "boxes": kept,
                                                               "drawn": len(boxes)})
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    for r in rows:
        shutil.copy(args.images / f"{r['photo_id']}.jpg", args.out / "images" / f"{r['photo_id']}.jpg")
    pd.DataFrame({"path": [f"{FOLDER}/{r['photo_id']}.jpg" for r in rows], "photo_id": [r["photo_id"] for r in rows],
                  "pack": [r["pack"] for r in rows], "snake_boxes": [json.dumps(r["boxes"]) for r in rows]}
                 ).to_csv(args.out / "labelled.csv", index=False)
    cands[cands["photo_id"].isin({r["photo_id"] for r in rows})][CREDIT_COLUMNS].to_csv(args.out / "CREDITS.csv",
                                                                                     index=False)
    nested_ids = [r["photo_id"] for r in rows if nested(r["boxes"])]
    shown = check_sheet(rows, args.images, args.out / "check_sheet.jpg", set(nested_ids))
    packs = sorted(set(seen.values()))
    summary = {
        "per_pack": {p: {"labelled": sum(v == p for v in seen.values()),
                         "done": sum(d[0] == p for d in done.values()),
                         "used": sum(r["pack"] == p for r in rows)} for p in packs},
        "photos_used": len(rows), "snakes": sum(len(r["boxes"]) for r in rows),
        "snakes_per_photo": pd.Series([len(r["boxes"]) for r in rows], dtype=int).value_counts().sort_index().to_dict(),
        "boxes_dropped": sum(r["drawn"] - len(r["boxes"]) for r in rows + dropped),
        "photos_dropped_under_2_boxes": [r["photo_id"] for r in dropped],
        "nested": nested_ids, "sheet_photos": shown,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=int) + "\n")
    print(json.dumps(summary, indent=1, default=int))


if __name__ == "__main__":
    main()
