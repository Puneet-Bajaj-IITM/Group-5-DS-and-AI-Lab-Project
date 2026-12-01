"""Multi-snake training photos for the detector: SAM-mask cutouts of training snakes pasted onto a training photo of
one snake or onto a non-snake training photo, each snake labelled with the box of the part of its mask that shows.

Every snake, pasted or underneath, is a training-split photo whose photographer has no calibration, validation or
test photo (held_observers). A composite holds 2-3 snakes: 1-2 cutouts on a one-snake photo, or 2-3 on a non-snake
photo. Each cutout is scaled, rotated and flipped; about half are dropped onto a snake already there (touching or
crossing it, the case the 320 px detector merges). None may hide more than MAX_COVER of another snake, and no two
boxes may overlap so much that the app's box rule (NMS, containment) would drop one: the app could never show both.
The rows returned (path, image_file, snake_boxes in pixels) join the detector's training frame as they are:
front_end.write_yolo_set writes them like any photo with boxes.

Usage (local): python make_composites.py --count 50 --out <folder> --metadata <metadata.csv> --subset <subset.csv>
    --mask-stats <mask_stats.csv> --masks <folder holding masks/> --snakes <folder holding train/>
    --backgrounds <folder of non-snake training photos>
"""
import argparse
import json
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE.parent / "multi_snake"))
from serpentguard import data  # noqa: E402
from split_pass import CONTAIN, NMS_IOU, containment, iou  # noqa: E402

SEED = 42
SNAKE_BASE_SHARE = 0.5            # composites built on a one-snake photo; the rest on a non-snake photo
PASTED_ON_SNAKE = (1, 2)          # cutouts on a snake photo: 2-3 snakes in all
PASTED_ON_BACKGROUND = (2, 3)
MIN_SNAKES = 2                    # a composite with fewer snakes left is drawn again
SCALE = (0.2, 0.55)               # a cutout's long side as a share of the photo's long side
MAX_UPSCALE = 1.5                 # never enlarge a cutout more than this
ROTATION = 45                     # degrees, either way
FLIP_LR, FLIP_UD = 0.5, 0.2       # the detector recipe's own flip chances (front_end.YOLO_ARGS)
NEAR_SHARE = 0.5                  # cutouts centred inside a snake already there
MAX_COVER = 0.3                   # a cutout may hide at most this share of a snake already there
MIN_SHOWN = 0.6                   # at least this share of a cutout must land inside the photo
ALPHA_SHOWN = 0.5                 # a pixel counts as snake where the feathered alpha reaches this
MIN_SNAKE_PX = 64                 # fewer pixels showing than this is no snake to label
MIN_MASK_SHARE = 0.03             # a source mask covers at least this share of its photo
FEATHER = data.MASK_BLUR          # softens the cut edge, as swap_scenery does
PLACE_TRIES, COMPOSITE_TRIES = 30, 10
JPEG_QUALITY = 95
FOLDER = "composites"
WORKERS = os.cpu_count() or 2
SHEET_TILE, SHEET_ROW, BOX_BGR = 320, 4, (0, 0, 255)  # label_sheet: tile width, tiles per row, box colour


def held_observers(metadata, calibration):
    """Photographers never pasted: the calibration photographers and anyone with a photo outside the training split."""
    return set(calibration["observer_id"]) | set(metadata.loc[metadata["split"].ne("train"), "observer_id"])


def snake_pool(metadata, mask_stats, held, masks_root, photos_root):
    """Training photos of one snake with an unflagged SAM mask of at least MIN_MASK_SHARE of the photo, by a
    photographer not held out: (path, observer_id, image_file, mask_file)."""
    rows = metadata[metadata["split"].eq("train") & ~metadata["observer_id"].isin(held)][["path", "observer_id"]]
    rows = rows.merge(mask_stats[["path", "n_snake_boxes", "flagged", "mask_path", "mask_area_fraction"]],
                      on="path", validate="one_to_one")
    rows = rows[rows["n_snake_boxes"].eq(1) & rows["flagged"].eq(False) & rows["mask_path"].notna()
                & rows["mask_area_fraction"].ge(MIN_MASK_SHARE)]
    return rows.assign(image_file=[str(Path(photos_root, p)) for p in rows["path"]],
                       mask_file=[str(Path(masks_root, "masks", p)) for p in rows["mask_path"]],
                       )[["path", "observer_id", "image_file", "mask_file"]].reset_index(drop=True)


def read_rgb(path):
    """The photo as stored; the exposure fix is applied once, when the composite is written for training."""
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def box_of(mask):
    """A 0/1 mask's box as [x1, y1, x2, y2] pixel edges (the last pixel's far edge), or None."""
    corners = data.mask_box(mask)
    return None if corners is None else [float(corners[0]), float(corners[1]), corners[2] + 1.0, corners[3] + 1.0]


def cutout(rgb, mask):
    """The snake cut to its mask's box: (pixels, feathered alpha in 0..1)."""
    x1, y1, x2, y2 = data.mask_box(mask)
    alpha = cv2.GaussianBlur(mask.astype(np.float32), FEATHER, 0)
    return rgb[y1:y2 + 1, x1:x2 + 1], alpha[y1:y2 + 1, x1:x2 + 1]


def transform(pixels, alpha, scale, angle, flip_lr, flip_ud):
    """Resized by scale, flipped, then turned by angle degrees on a canvas grown to hold all of it."""
    size = (max(1, round(alpha.shape[1] * scale)), max(1, round(alpha.shape[0] * scale)))
    pixels, alpha = (cv2.resize(a, size, interpolation=cv2.INTER_LINEAR) for a in (pixels, alpha))
    if flip_lr:
        pixels, alpha = pixels[:, ::-1], alpha[:, ::-1]
    if flip_ud:
        pixels, alpha = pixels[::-1], alpha[::-1]
    h, w = alpha.shape
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(turn[0, 0]), abs(turn[0, 1])
    out = (math.ceil(h * sin + w * cos), math.ceil(h * cos + w * sin))
    turn[:, 2] += ((out[0] - w) / 2, (out[1] - h) / 2)
    return tuple(cv2.warpAffine(np.ascontiguousarray(a), turn, out, flags=cv2.INTER_LINEAR) for a in (pixels, alpha))


def window(alpha_shape, x, y, shape):
    """The part of a cutout at top-left (x, y) that lies inside the photo: (photo slices, cutout slices), or None."""
    (h, w), (height, width) = alpha_shape, shape
    x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    if x2 <= x1 or y2 <= y1:
        return None
    return (slice(y1, y2), slice(x1, x2)), (slice(y1 - y, y2 - y), slice(x1 - x, x2 - x))


def footprint(alpha, x, y, shape):
    """Where the cutout would show in the photo, as a photo-size boolean mask."""
    shown = np.zeros(shape, bool)
    placed = window(alpha.shape, x, y, shape)
    if placed:
        shown[placed[0]] = alpha[placed[1]] >= ALPHA_SHOWN
    return shown


def paste(canvas, pixels, alpha, x, y):
    """Blend the cutout into canvas, in place, with its top-left corner at (x, y)."""
    placed = window(alpha.shape, x, y, canvas.shape[:2])
    if placed:
        a, region = alpha[placed[1]][..., None], canvas[placed[0]]
        region[:] = (a * pixels[placed[1]] + (1 - a) * region).round().astype(np.uint8)


def place(size, shown, shape, rng):
    """A top-left corner for a cutout of this size: centred inside a snake's box, or anywhere in the photo."""
    (h, w), (height, width) = size, shape
    if shown and rng.random() < NEAR_SHARE:
        x1, y1, x2, y2 = box_of(rng.choice(shown))
        cx, cy = rng.uniform(x1, x2), rng.uniform(y1, y2)
    else:
        cx, cy = rng.uniform(0, width), rng.uniform(0, height)
    return round(cx - w / 2), round(cy - h / 2)


def compose(base, base_mask, cutouts, rng):
    """base with the cutouts pasted in turn; base_mask is its own snake's mask (None for a non-snake photo).
    Returns (image, boxes): one box per snake still showing, from the part of its mask that shows."""
    canvas, shape = base.copy(), base.shape[:2]
    shown = [] if base_mask is None else [base_mask.astype(bool)]
    for pixels, alpha in cutouts:
        native = max(alpha.shape)
        scale = min(rng.uniform(*SCALE) * max(shape), native * MAX_UPSCALE) / native
        piece = transform(pixels, alpha, scale, rng.uniform(-ROTATION, ROTATION),
                          rng.random() < FLIP_LR, rng.random() < FLIP_UD)
        whole = (piece[1] >= ALPHA_SHOWN).sum()
        for _ in range(PLACE_TRIES):
            x, y = place(piece[1].shape, shown, shape, rng)
            new = footprint(piece[1], x, y, shape)
            if new.sum() < MIN_SHOWN * whole or any((new & s).sum() > MAX_COVER * s.sum() for s in shown):
                continue
            after = [s & ~new for s in shown] + [new]
            if kept_apart([box_of(s) for s in after if s.sum() >= MIN_SNAKE_PX]):
                paste(canvas, *piece, x, y)
                shown = after
                break
    return canvas, [box_of(s) for s in shown if s.sum() >= MIN_SNAKE_PX]


def kept_apart(boxes):
    """True when the app's box rule (NMS and containment, split_pass.keep) would keep every one of these boxes."""
    return all(iou(a, b) < NMS_IOU and containment(a, b) < CONTAIN
               for i, a in enumerate(boxes) for b in boxes[i + 1:])


def load_snake(row):
    rgb = read_rgb(row["image_file"])
    return rgb, data.load_mask(row["mask_file"], rgb.shape[:2])


def make_one(index, pool, backgrounds, out_dir, seed):
    """Composite number index, drawn with its own seed; None when COMPOSITE_TRIES draws all leave too few snakes."""
    rng = random.Random(f"{seed}-{index}")
    for _ in range(COMPOSITE_TRIES):
        on_snake = rng.random() < SNAKE_BASE_SHARE
        pasted = rng.randint(*(PASTED_ON_SNAKE if on_snake else PASTED_ON_BACKGROUND))
        picks = [pool.iloc[i] for i in rng.sample(range(len(pool)), pasted + on_snake)]
        snakes = [(row["path"], *load_snake(row)) for row in picks]
        if any(mask is None for _, _, mask in snakes):
            continue
        if on_snake:
            (base_path, base, base_mask), snakes = snakes[0], snakes[1:]
        else:
            base_path = backgrounds[rng.randrange(len(backgrounds))]
            base, base_mask = read_rgb(base_path), None
        image, boxes = compose(base, base_mask, [cutout(rgb, mask) for _, rgb, mask in snakes], rng)
        if len(boxes) >= MIN_SNAKES:
            target = out_dir / f"{index:05d}.jpg"
            Image.fromarray(image).save(target, quality=JPEG_QUALITY)
            return {"path": f"{FOLDER}/{target.name}", "image_file": str(target), "snake_boxes": boxes,
                    "base": str(base_path), "base_is_snake": on_snake, "pasted": [p for p, _, _ in snakes]}
    return None


def build(pool, backgrounds, count, out_dir, seed=SEED):
    """count composites written under out_dir; their rows for the detector's training frame."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    backgrounds = list(backgrounds)
    with ThreadPoolExecutor(WORKERS) as threads:
        rows = threads.map(lambda i: make_one(i, pool, backgrounds, out_dir, seed), range(count))
        return pd.DataFrame([row for row in rows if row is not None])


def snake_sources(composites, pool):
    """Every snake photo a composite took (base or pasted), as pool rows: what the photographer check audits."""
    used = set(composites["pasted"].explode().dropna())
    used |= set(composites.loc[composites["base_is_snake"], "base"])
    return pool[pool["path"].isin(used)]


def drawn(image_file, label_file):
    """A photo of a YOLO set with the boxes of its label file drawn on it (BGR)."""
    image = cv2.imread(str(image_file))
    h, w = image.shape[:2]
    for line in Path(label_file).read_text().splitlines():
        _, cx, cy, bw, bh = map(float, line.split())
        cv2.rectangle(image, (round((cx - bw / 2) * w), round((cy - bh / 2) * h)),
                      (round((cx + bw / 2) * w), round((cy + bh / 2) * h)), BOX_BGR, 2)
    return image


def label_sheet(images, labels, stems, target):
    """The photos named by stems, boxes drawn from their label files, tiled SHEET_ROW to a row into target."""
    tiles = [drawn(Path(images, f"{s}.jpg"), Path(labels, f"{s}.txt")) for s in stems]
    tiles = [cv2.resize(t, (SHEET_TILE, SHEET_TILE * t.shape[0] // t.shape[1])) for t in tiles]
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % SHEET_ROW)
    rows = [np.concatenate(tiles[k:k + SHEET_ROW], axis=1) for k in range(0, len(tiles), SHEET_ROW)]
    cv2.imwrite(str(target), np.concatenate(rows, axis=0))


def main(args):
    ids = data.ID_TYPES
    metadata = pd.read_csv(args.metadata, dtype=ids, low_memory=False)
    subset = pd.read_csv(args.subset, dtype=ids)
    held = held_observers(metadata, data.calibration_set(metadata[metadata["split"].eq("train")], subset))
    pool = snake_pool(metadata, pd.read_csv(args.mask_stats), held, args.masks, args.snakes)
    pool = pool[[Path(f).exists() and Path(m).exists() for f, m in zip(pool["image_file"], pool["mask_file"])]]
    backgrounds = sorted(str(p) for p in args.backgrounds.rglob("*.jpg"))
    print(f"{len(pool):,} snake photos to cut from, {len(backgrounds):,} non-snake photos")
    composites = build(pool.reset_index(drop=True), backgrounds, args.count, args.out)
    assert not set(snake_sources(composites, pool)["observer_id"]) & held, "a held-out photographer was pasted"
    composites.assign(snake_boxes=composites["snake_boxes"].map(json.dumps),
                      pasted=composites["pasted"].map(json.dumps)).to_csv(args.out / "manifest.csv", index=False)
    print(f"{len(composites):,} composites, snakes per composite:",
          composites["snake_boxes"].map(len).value_counts().sort_index().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("metadata", "subset", "mask-stats", "masks", "snakes", "backgrounds", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--count", type=int, required=True)
    main(parser.parse_args())
