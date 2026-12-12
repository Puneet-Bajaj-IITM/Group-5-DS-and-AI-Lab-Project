"""Reading the team's labeller files (results/m6/detector/labelling/read_labels.py) into detector training rows."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "results/m6/detector/labelling/read_labels.py"
sys.path.insert(0, str(SCRIPT.parent))
import read_labels as rl  # noqa: E402

W, H = 200, 100
SNAKE_A, SNAKE_B = [10, 10, 60, 50], [120, 30, 190, 90]


def write_labels(folder, pack, labels):
    path = folder / f"labels_{pack}.json"
    path.write_text(json.dumps({"pack": pack, "saved": "2026-12-03T20:00:00Z", "labels": labels}))
    return path


@pytest.fixture
def world(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    ids = ["101", "102", "103", "104"]
    for i in ids:
        Image.new("RGB", (W, H), (90, 90, 90)).save(images / f"{i}.jpg")
    pd.DataFrame({"photo_id": ids, "obs_id": ["9"] * 4, "license": ["cc-by"] * 4, "attribution": ["(c) x"] * 4,
                  "taxon": ["Naja naja"] * 4}).to_csv(tmp_path / "candidates.csv", index=False)
    (tmp_path / "prelabels.json").write_text(json.dumps({i: {"w": W, "h": H, "boxes": []} for i in ids}))
    return tmp_path


def run(world, files):
    out = world / "out"
    subprocess.run([sys.executable, str(SCRIPT), "--labels", *map(str, files), "--candidates",
                    str(world / "candidates.csv"), "--prelabels", str(world / "prelabels.json"), "--images",
                    str(world / "images"), "--out", str(out)], check=True, capture_output=True)
    return pd.read_csv(out / "labelled.csv", dtype={"photo_id": str}), json.loads((out / "summary.json").read_text())


def test_done_photos_become_rows_in_pixels_and_skips_do_not(world):
    files = [write_labels(world, "pack1", {"101": {"status": "done", "boxes": [SNAKE_A, SNAKE_B]},
                                           "102": {"status": "skip", "boxes": [SNAKE_A]},
                                           "103": {"status": "open", "boxes": [SNAKE_A, SNAKE_B]}})]
    rows, summary = run(world, files)
    assert rows["photo_id"].tolist() == ["101"]
    assert rows["path"].tolist() == ["inat/101.jpg"]
    assert sorted(json.loads(rows["snake_boxes"][0])) == sorted([SNAKE_A, SNAKE_B])
    assert summary["per_pack"]["pack1"] == {"labelled": 3, "done": 1, "used": 1}
    assert (world / "out/images/101.jpg").exists() and not (world / "out/images/102.jpg").exists()
    assert (world / "out/check_sheet.jpg").exists()
    assert pd.read_csv(world / "out/CREDITS.csv", dtype=str)["photo_id"].tolist() == ["101"]


def test_boxes_are_clipped_and_slivers_dropped():
    assert rl.clean_boxes([[-5, -5, 50, 40], [150, 50, 260, 130], [70, 10, 73, 60]], W, H) == \
        [[150.0, 50.0, 200.0, 100.0], [0.0, 0.0, 50.0, 40.0]]


def test_a_redrawn_box_over_a_kept_guess_counts_once():
    assert rl.clean_boxes([SNAKE_A, [11, 11, 61, 50], SNAKE_B], W, H) == [[float(v) for v in SNAKE_B],
                                                                          [float(v) for v in SNAKE_A]]


def test_two_touching_snakes_both_stay():
    # control for the duplicate rule: side-by-side snakes overlap a little and must not be merged
    assert len(rl.clean_boxes([[10, 10, 110, 90], [90, 10, 190, 90]], W, H)) == 2


def test_a_photo_left_with_one_box_is_dropped(world):
    files = [write_labels(world, "pack1", {"101": {"status": "done", "boxes": [SNAKE_A, [11, 11, 61, 50]]},
                                           "102": {"status": "done", "boxes": [SNAKE_A, SNAKE_B]}})]
    rows, summary = run(world, files)
    assert rows["photo_id"].tolist() == ["102"]
    assert summary["photos_dropped_under_2_boxes"] == ["101"]


def test_nested_boxes_are_listed_for_a_look():
    assert rl.nested([[0, 0, 100, 100], [10, 10, 30, 30]])
    assert not rl.nested([SNAKE_A, SNAKE_B])


def test_unknown_photo_stops_the_run(world):
    with pytest.raises(ValueError, match="not a candidate"):
        rl.read_files([write_labels(world, "pack1", {"999": {"status": "done", "boxes": [SNAKE_A]}})], {"101"})


def test_a_photo_in_two_files_stops_the_run(world):
    same = {"101": {"status": "done", "boxes": [SNAKE_A, SNAKE_B]}}
    with pytest.raises(ValueError, match="labelled in both pack1 and pack2"):
        rl.read_files([write_labels(world, "pack1", same), write_labels(world, "pack2", same)], {"101"})


def test_a_file_that_is_not_from_the_labeller_stops_the_run(world):
    wrong = world / "labels_pack1.json"
    wrong.write_text(json.dumps({"101": {"status": "done"}}))
    with pytest.raises(ValueError, match="not a labeller file"):
        rl.read_files([wrong], {"101"})
