"""The Space's inference: the phone app's photo path on the frozen models, with no UI code.

snake check (P(snake) >= cut) -> U-Net mask crop (whole photo when none) -> classifier on the crop and its mirror
image with the training prior -> decision rules with the M6 thresholds. Everything but the snake check is the
vendored reference pipeline (reference_frozen.Pipeline); the detector only gives the box drawn on the photo.
"""
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
sys.path.insert(0, str(HERE / "vendor"))
import reference_frozen as ref  # noqa: E402

import fetch_models  # noqa: E402

THRESHOLDS_FILE = "m6_thresholds.json"
SPECIES_FILE = "species.json"
SNAKE_CHECK_FILE = "snake_check.onnx"
SNAKE_CHECK_SIZE = 256
SNAKE_CHECK_OUTPUT = "probs"
SNAKE_INDEX = 0
NO_SNAKE, ERROR = "no_snake", "error"
DISPLAY_MAX_SIDE = 1024
BOX_COLOUR = (255, 40, 40)
BOX_WIDTH_SHARE = 0.006
# ImportError: when ultralytics is loaded it patches Image.open, which then tries pi_heif on unreadable files
READ_ERRORS = (UnidentifiedImageError, OSError, ValueError, ImportError, Image.DecompressionBombError)
UNREADABLE = "We could not read that file as a photo. Please upload a JPG or PNG photo."
NO_FILE = "Please upload a photo or pick one of the examples first."


@dataclass
class Result:
    verdict: str  # dangerous, not_listed, unknown, no_snake or error
    message: str
    top3: list = field(default_factory=list)  # (scientific name, common name or None, probability, WHO category)
    genus_fallback: dict | None = None
    box: tuple | None = None  # (left, top, right, bottom) in photo pixels
    p_snake: float | None = None
    image: np.ndarray | None = None  # the photo as analysed, RGB uint8
    record: dict | None = None  # the reference pipeline's full record


def best_box(detected, snake_class, height, width, size):
    """The detector's most confident box in photo pixels (the app's bestBox), from its letterboxed output."""
    i = int(detected[0, 4 + snake_class].argmax())
    ratio = min(size / height, size / width)
    new_w, new_h = max(ref.py_round(width * ratio), 1), max(ref.py_round(height * ratio), 1)
    left, top = ref.py_round((size - new_w) / 2 - 0.1), ref.py_round((size - new_h) / 2 - 0.1)
    cx, cy, w, h = (float(v) for v in detected[0, :4, i])
    return (float(np.clip((cx - w / 2 - left) / ratio, 0, width)), float(np.clip((cy - h / 2 - top) / ratio, 0, height)),
            float(np.clip((cx + w / 2 - left) / ratio, 0, width)), float(np.clip((cy + h / 2 - top) / ratio, 0, height)))


class Engine(ref.Pipeline):
    """reference_frozen.Pipeline with the snake check as the gate and the M6 decision thresholds."""

    def __init__(self, models=MODELS):
        models = Path(models)
        fetch_models.verify(models)
        super().__init__(models)
        m6 = json.loads((models / THRESHOLDS_FILE).read_text())
        self.settings["decision"]["thresholds"] = m6["thresholds"]
        self.snake_cut = m6["snake_cut"]
        self.snake_check = ort.InferenceSession(str(models / SNAKE_CHECK_FILE), providers=["CPUExecutionProvider"])
        self.common = {s["species"]: s["common"] for s in json.loads((models / SPECIES_FILE).read_text())}

    def p_snake(self, rgb):
        """The snake check on an exposure-fixed photo, built as the classifier's input at 256 px."""
        s = self.settings
        image = ref.normalise(ref.letterbox(rgb, SNAKE_CHECK_SIZE, s["letterbox"]["pad_rgb"]), s["normalise"])
        name = self.snake_check.get_inputs()[0].name
        return float(self.snake_check.run([SNAKE_CHECK_OUTPUT], {name: image})[0][0, SNAKE_INDEX])

    def gate(self, rgb):
        """The app's gate: the snake check decides; the U-Net mask is made only for a snake, for the crop."""
        p_snake = self.p_snake(rgb)
        if p_snake < self.snake_cut:
            return {"rule": "snake_check", "snake": False, "p_snake": p_snake}, None
        gate, mask = super().gate(rgb)
        return {**gate, "rule": "snake_check", "snake": True, "p_snake": p_snake}, mask

    def box(self, rgb):
        s = self.settings
        size, height, width = s["input_size"], *rgb.shape[:2]
        detected = self.detector.run(None, {"images": ref.detector_input(rgb, size, s["detector"]["pad_value"])})[0]
        if math.isnan(ref.box_conf(detected, s["detector"]["snake_class"], s["front_end_box_floor"])):
            return None
        return best_box(detected, s["detector"]["snake_class"], height, width, size)

    def analyse(self, path):
        """One photo file to the Space's result; a missing or unreadable file gives an error result, not a raise."""
        if not path:
            return Result(ERROR, NO_FILE)
        try:
            rgb = ref.load_photo(path, self.settings["exposure_fix"])
        except READ_ERRORS:
            return Result(ERROR, UNREADABLE)
        record = self.answer_rgb(rgb)
        p_snake = record["gate"]["p_snake"]
        if not record["gate"]["snake"]:
            return Result(NO_SNAKE, record["message"], p_snake=p_snake, image=rgb, record=record)
        top3 = [(t["species"], self.common.get(t["species"]), t["probability"], t["who_category"])
                for t in record["top3"]]
        return Result(record["verdict"], record["message"], top3, record["genus_fallback"], self.box(rgb),
                      p_snake, rgb, record)


def drawn(result):
    """The analysed photo with the snake box, scaled down for the screen."""
    image = result.image.copy()
    if result.box is not None:
        left, top, right, bottom = (int(round(v)) for v in result.box)
        thickness = max(2, int(BOX_WIDTH_SHARE * max(image.shape[:2])))
        cv2.rectangle(image, (left, top), (right, bottom), BOX_COLOUR, thickness)
    scale = DISPLAY_MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image
