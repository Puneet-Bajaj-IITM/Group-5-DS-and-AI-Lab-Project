"""The Hugging Face Space (deploy/space) without its UI: every preset gets a verdict, three presets match the
existing reference pipeline and decide.py, a non-snake photo gets "No snake found", and bad uploads get a friendly
error. Needs the four ONNX models in deploy/space/models (fetch_models.py); the parity tests also need the frozen
source folders next to the repo (m5-results, m4-final) and torch for decide.py."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
SPACE = REPO / "deploy/space"
WORK = REPO.parent
sys.path.insert(0, str(SPACE))
import app  # noqa: E402
import engine  # noqa: E402
import fetch_models  # noqa: E402
import sync  # noqa: E402

PROBABILITY_TOLERANCE = 1e-6
SNAKE_SCORE_TOLERANCE = 1e-4  # ONNX fp32 vs the kernel's PyTorch fp32 scores
SAVED_SCORES = WORK / "m5-results/g4/runs/distil_oi/scores_kernel/scores_val.csv"
PARITY = ("cobra.jpg", "rat_snake.jpg", "keelback_unknown.jpg")
# what each preset gave when it was picked (results/m6/space/picks.csv)
EXPECTED = {"cobra.jpg": "dangerous", "krait.jpg": "dangerous", "russells_viper.jpg": "dangerous",
            "saw_scaled_viper.jpg": "dangerous", "rat_snake.jpg": "not_listed", "keelback.jpg": "not_listed",
            "keelback_unknown.jpg": "unknown", "dog.jpg": engine.NO_SNAKE, "earthworm.jpg": engine.NO_SNAKE}
SNAKE_VERDICTS = {"dangerous", "not_listed", "unknown"}
SAFETY_WORDS = ("cannot replace medical care", "108")

pytestmark = pytest.mark.skipif(bool([n for n in fetch_models.MODEL_FILES if fetch_models.problem(n)]),
                                reason="ONNX models not placed: run deploy/space/fetch_models.py")
sources_on_disk = pytest.mark.skipif(not (WORK / "m5-results/test/g5").exists(),
                                     reason="frozen source folders not on this machine")


@pytest.fixture(scope="module")
def model():
    return engine.Engine()


@pytest.fixture(scope="module")
def presets():
    return {e["file"]: e for e in app.EXAMPLES}


@pytest.fixture(scope="module")
def reference():
    photos = [str(SPACE / "examples" / name) for name in PARITY]
    out = subprocess.run([sys.executable, str(REPO / "tests/space_reference.py"), "--work", str(WORK), *photos],
                         capture_output=True, text=True, check=True).stdout
    return {Path(r["photo"]).name: r for r in map(json.loads, out.splitlines())}


def test_models_are_the_frozen_ones():
    fetch_models.verify()


@sources_on_disk
def test_vendored_files_match_their_sources():
    assert sync.stale(WORK) == []


def test_vendored_code_needs_nothing_outside_the_space():
    # the Space runs from /app, so a path built from parents[2] fails there (IndexError at import)
    for path in (SPACE / "vendor").glob("*.py"):
        assert "parents[" not in path.read_text(), path.name


def test_presets_are_licensed_and_credited(presets):
    credits = (SPACE / "examples/CREDITS.md").read_text()
    assert set(presets) == set(EXPECTED)
    for name, e in presets.items():
        assert e["licence"] in ("cc0", "cc-by", "cc-by-sa", "cc-by-2.0") and e["attribution"] and e["source_url"]
        assert f"`{name}`" in credits and (SPACE / "examples" / name).exists()


def test_every_preset_gets_its_verdict(model, presets):
    for name, e in presets.items():
        result = model.analyse(SPACE / "examples" / name)
        assert result.verdict == EXPECTED[name], name
        if result.verdict in SNAKE_VERDICTS:
            assert len(result.top3) == app.TOP_K and result.box is not None, name
            assert result.top3[0][0] == e["species"] or result.verdict == "unknown", name
        markdown, top3, image = app.present(result)
        assert all(word in markdown for word in SAFETY_WORDS) and image is not None, name


@sources_on_disk
def test_matches_the_reference_pipeline(model, reference):
    for name in PARITY:
        mine, theirs = model.analyse(SPACE / "examples" / name), reference[name]
        assert theirs["gate_snake"], f"{name}: the reference's own gate must pass for a like-for-like crop"
        assert mine.verdict == theirs["verdict"] and mine.record["reason"] == theirs["reason"], name
        assert list(mine.record["crop_window"] or []) == list(theirs["crop_window"] or []), name
        assert [t[0] for t in mine.top3] == [t[0] for t in theirs["top3"]], name
        np.testing.assert_allclose([t[2] for t in mine.top3], [t[1] for t in theirs["top3"]],
                                   atol=PROBABILITY_TOLERANCE)
        assert mine.p_snake == pytest.approx(theirs["p_snake"], abs=PROBABILITY_TOLERANCE), name
        decided = theirs["decide_py"]
        assert decided["verdict"] == mine.verdict and decided["reason"] == mine.record["reason"], name
        assert [t[0] for t in decided["top3"]] == [t[0] for t in mine.top3], name


@sources_on_disk
def test_parity_check_can_fail(model, reference):
    """Negative control: one photo's answer against another photo's reference must not match."""
    mine, other = model.analyse(SPACE / "examples/cobra.jpg"), reference["rat_snake.jpg"]
    assert mine.verdict != other["verdict"] and mine.top3[0][0] != other["top3"][0][0]


@sources_on_disk
def test_snake_check_matches_the_saved_kernel_scores(model, presets):
    saved = pd.read_csv(SAVED_SCORES).set_index("path")["p_snake"]
    mine = {name: model.analyse(SPACE / "examples" / name).p_snake for name, e in presets.items() if e["species"]}
    gaps = {name: abs(p - saved[presets[name]["dataset_path"]]) for name, p in mine.items()}
    assert max(gaps.values()) < SNAKE_SCORE_TOLERANCE, gaps
    # negative control: against another photo's saved score the same check fails
    assert abs(mine["cobra.jpg"] - saved[presets["keelback_unknown.jpg"]["dataset_path"]]) > SNAKE_SCORE_TOLERANCE


def test_non_snake_photo_says_no_snake_found(model):
    result = model.analyse(SPACE / "examples/dog.jpg")
    markdown, top3, image = app.present(result)
    assert result.verdict == engine.NO_SNAKE and result.top3 == [] and result.box is None
    assert "No snake found" in markdown and top3 == {} and image is not None


@pytest.mark.parametrize("content", [None, b"", b"not a photo at all", "truncated"])
def test_bad_upload_gives_a_friendly_error(model, tmp_path, content):
    path = None
    if content is not None:
        path = tmp_path / "upload.jpg"
        cobra = (SPACE / "examples/cobra.jpg").read_bytes()
        path.write_bytes(cobra[:len(cobra) // 3] if content == "truncated" else content)
    result = model.analyse(path)
    markdown, top3, image = app.present(result)
    assert result.verdict == engine.ERROR and image is None and top3 == {}
    assert "Could not check this photo" in markdown and "108" in markdown


@pytest.mark.parametrize("size", [(1, 1), (3, 40)])
def test_tiny_photo_does_not_crash(model, tmp_path, size):
    from PIL import Image
    path = tmp_path / "tiny.png"
    Image.new("RGB", size, (120, 110, 90)).save(path)
    assert model.analyse(path).verdict in SNAKE_VERDICTS | {engine.NO_SNAKE}
