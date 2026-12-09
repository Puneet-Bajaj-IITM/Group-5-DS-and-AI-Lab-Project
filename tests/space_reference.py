"""The existing pipelines' answers for photos, for the Space's parity test (run as a separate process, so nothing
is shared with the Space's vendored copies).

Per photo, one JSON line: the frozen reference pipeline from its source folder (M4 gate, M5_KD tables, M6
thresholds), the M6 snake check class (results/m6/video_gate SnakeCheck), and serpentguard.decide.verdict on the
reference's own classifier outputs.

Usage: python tests/space_reference.py --work <ds-lab-feasibility folder> photo.jpg [photo.jpg ...]
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "results/m6/video_gate"))
from serpentguard import decide  # noqa: E402
from snake_check_video import SnakeCheck  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("photos", nargs="+")
    args = parser.parse_args()
    g5 = args.work / "m5-results/test/g5"
    spec = importlib.util.spec_from_file_location("reference_frozen", g5 / "reference_frozen.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    m6 = json.loads((REPO / "results/m6/thresholds/m6_thresholds.json").read_text())
    pipeline = ref.Pipeline(g5 / "models_frozen")
    pipeline.tables = ref.read_tables(g5 / "tables_frozen.json")
    pipeline.settings["decision"]["thresholds"] = m6["thresholds"]
    check = SnakeCheck(args.work / "m5-results/g4/runs/distil_oi/snake_check.onnx", ref, pipeline.settings)
    thresholds = decide.Thresholds(**m6["thresholds"])
    for photo in args.photos:
        rgb = ref.load_photo(photo, pipeline.settings["exposure_fix"])
        record = pipeline.answer_rgb(rgb)
        line = {"photo": photo, "p_snake": check.p_snake(rgb), "gate_snake": record["gate"]["snake"],
                "verdict": record["verdict"], "reason": record["reason"], "crop_window": record.get("crop_window"),
                "top3": [(t["species"], t["probability"]) for t in record["top3"]]}
        if record["gate"]["snake"]:
            window = record["crop_window"]
            crop = rgb if window is None else rgb[window[0]:window[1], window[2]:window[3]]
            outputs = pipeline.classify(crop)
            mine = decide.verdict(outputs, thresholds, np.asarray(pipeline.tables["prototypes"]))
            line["decide_py"] = {"verdict": mine.label, "reason": list(mine.reason),
                                 "top3": [list(t) for t in mine.top3]}
        print(json.dumps(line, default=float))


if __name__ == "__main__":
    main()
