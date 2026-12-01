"""Multi-snake composites (results/m6/detector/make_composites.py): label boxes against the pasted pixels, and the
photographers a composite may take snakes from."""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "results/m6/detector"))
import make_composites as mc  # noqa: E402
from serpentguard import front_end  # noqa: E402

CANVAS = (120, 160)
COLOURS = ((255, 0, 0), (0, 255, 0), (0, 0, 255))
SHOWN_LEVEL = 127  # a channel above this is where a pure-colour cutout shows over black


def snake_mask(height=60, width=90, thickness=7, phase=0.0):
    """A wavy band, the shape of a snake seen from above."""
    mask = np.zeros((height, width), np.uint8)
    for x in range(width):
        y = int(height / 2 + height / 3 * np.sin(x / width * 2 * np.pi + phase))
        mask[max(y - thickness, 0):y + thickness, x] = 1
    return mask


def coloured_cutout(colour, **shape):
    mask = snake_mask(**shape)
    pixels = np.zeros((*mask.shape, 3), np.uint8)
    pixels[mask == 1] = colour
    return mc.cutout(pixels, mask)


def pixel_box(channel):
    ys, xs = np.nonzero(channel > SHOWN_LEVEL)
    return [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def test_unturned_cutout_lands_where_placed():
    alpha = np.ones((20, 30), np.float32)
    pixels = np.full((20, 30, 3), 255, np.uint8)
    canvas = np.zeros((*CANVAS, 3), np.uint8)
    mc.paste(canvas, pixels, alpha, 10, 40)
    assert mc.box_of(mc.footprint(alpha, 10, 40, CANVAS)) == [10, 40, 40, 60]
    assert pixel_box(canvas[..., 0]) == [10, 40, 40, 60]


def test_quarter_turn_swaps_the_box_sides():
    pixels, alpha = mc.transform(np.full((20, 40, 3), 255, np.uint8), np.ones((20, 40), np.float32), 1.0, 90,
                                 False, False)
    x1, y1, x2, y2 = mc.box_of(mc.footprint(alpha, 0, 0, CANVAS))
    assert abs((x2 - x1) - 20) <= 1 and abs((y2 - y1) - 40) <= 1


def test_cutout_past_the_edge_is_clipped():
    alpha = np.ones((20, 30), np.float32)
    assert mc.box_of(mc.footprint(alpha, -10, CANVAS[0] - 5, CANVAS)) == [0, CANVAS[0] - 5, 20, CANVAS[0]]


@pytest.mark.parametrize("seed", range(20))
def test_each_label_box_matches_the_pixels_of_its_snake(seed):
    """Three snakes in three pure colours on black: each label box is the box of its colour's visible pixels,
    after scaling, turning, flipping, overlap and clipping."""
    base = np.zeros((*CANVAS, 3), np.uint8)
    cutouts = [coloured_cutout(c, phase=k) for k, c in enumerate(COLOURS)]
    image, boxes = mc.compose(base, None, cutouts, random.Random(seed))
    assert len(boxes) >= 1
    placed = [k for k in range(3) if (image[..., k] > SHOWN_LEVEL).sum() >= mc.MIN_SNAKE_PX]
    assert len(placed) == len(boxes)
    for k, box in zip(placed, boxes):
        assert np.abs(np.subtract(box, pixel_box(image[..., k]))).max() <= 1, (k, box)


def test_base_snake_box_shrinks_to_what_still_shows():
    base, base_mask = np.zeros((*CANVAS, 3), np.uint8), np.zeros(CANVAS, np.uint8)
    base_mask[20:100, 20:140] = 1
    base[base_mask == 1] = COLOURS[0]
    image, boxes = mc.compose(base, base_mask, [coloured_cutout(COLOURS[1])], random.Random(3))
    assert np.abs(np.subtract(boxes[0], pixel_box(image[..., 0]))).max() <= 1


def test_yolo_label_holds_the_same_box():
    """The label front_end writes for a composite's box decodes back to that box."""
    height, width = CANVAS
    box = [12.0, 30.0, 75.0, 101.0]
    _, cx, cy, w, h = map(float, front_end.box_lines([box], width, height)[0].split())
    decoded = [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height]
    assert np.allclose(decoded, box, atol=1e-3)


def test_boxes_the_app_would_merge_are_not_kept_apart():
    assert mc.kept_apart([[0, 0, 50, 50], [60, 0, 110, 50]])
    assert not mc.kept_apart([[0, 0, 100, 100], [10, 10, 40, 40]])  # one inside the other
    assert not mc.kept_apart([[0, 0, 100, 100], [5, 5, 105, 105]])  # nearly the same box


def metadata_rows():
    return pd.DataFrame({
        "path": ["train/a/1.jpg", "train/a/2.jpg", "train/a/3.jpg", "train/a/4.jpg", "val/a/5.jpg", "test/a/6.jpg"],
        "observer_id": ["free", "calib", "val_too", "free", "val_too", "test_only"],
        "split": ["train", "train", "train", "train", "val", "test"]})


def test_held_observers_are_calibration_and_every_non_training_photographer():
    held = mc.held_observers(metadata_rows(), pd.DataFrame({"observer_id": ["calib"]}))
    assert held == {"calib", "val_too", "test_only"}


def test_pool_takes_only_free_photographers_with_one_clean_mask():
    metadata = metadata_rows()
    stats = pd.DataFrame({"path": metadata["path"], "n_snake_boxes": [1, 1, 1, 2, 1, 1],
                          "flagged": [False] * 6, "mask_path": [p.replace(".jpg", ".png") for p in metadata["path"]],
                          "mask_area_fraction": [0.2] * 6})
    held = mc.held_observers(metadata, pd.DataFrame({"observer_id": ["calib"]}))
    pool = mc.snake_pool(metadata, stats, held, "masks_root", "photos_root")
    assert pool["path"].tolist() == ["train/a/1.jpg"]  # 2 calibration, 3 a validation photographer, 4 two snakes
    assert pool["mask_file"].tolist() == [str(Path("masks_root/masks/train/a/1.png"))]


def test_audit_finds_a_held_photographer_in_a_composite():
    """The negative control for the photographer check: a composite that took a calibration photo is caught."""
    pool = pd.DataFrame({"path": ["train/a/1.jpg", "train/a/2.jpg"], "observer_id": ["free", "calib"]})
    composites = pd.DataFrame({"pasted": [["train/a/1.jpg"], ["train/a/2.jpg"]], "base_is_snake": [False, False],
                               "base": ["bg.jpg", "bg.jpg"]})
    assert set(mc.snake_sources(composites, pool)["observer_id"]) & {"calib"}


def test_build_writes_composites_from_the_pool(tmp_path):
    rows = []
    for k in range(4):
        mask = snake_mask(CANVAS[0], CANVAS[1], thickness=9, phase=k)
        photo = np.full((*CANVAS, 3), 40, np.uint8)
        photo[mask == 1] = COLOURS[k % 3]
        Image.fromarray(photo).save(tmp_path / f"{k}.jpg")
        Image.fromarray(mask * 255).save(tmp_path / f"{k}.png")
        rows.append({"path": f"train/s/{k}.jpg", "observer_id": "free", "image_file": str(tmp_path / f"{k}.jpg"),
                     "mask_file": str(tmp_path / f"{k}.png")})
    Image.fromarray(np.full((*CANVAS, 3), 90, np.uint8)).save(tmp_path / "background.jpg")
    pool = pd.DataFrame(rows)
    composites = mc.build(pool, [str(tmp_path / "background.jpg")], 6, tmp_path / "out")
    assert len(composites) == 6
    assert composites["snake_boxes"].map(len).between(mc.MIN_SNAKES, 3).all()
    assert all(Path(f).exists() for f in composites["image_file"])
    assert set(mc.snake_sources(composites, pool)["path"]) <= set(pool["path"])
