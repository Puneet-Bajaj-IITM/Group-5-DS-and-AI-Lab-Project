"""The M6 decision thresholds into the app: assets/model/pipeline.json's decision.thresholds.

They are results/m6/thresholds/m6_thresholds.json's: the snake-check refit (results/m6/safety, 0.97 bound) with the unknown cut
chosen on 1 Dec 2026. The frozen M5 set stays beside them as decision.frozen_thresholds; no model changes. The M6 file
must have been made for the app's snake check cutoff and prior tau.

Usage, from the repo root: python app/tool/m6/set_thresholds.py
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP = HERE.parents[1]
REPO = APP.parent

M6 = REPO / "results/m6/thresholds/m6_thresholds.json"
PIPELINE = APP / "assets/model/pipeline.json"
SOURCE = ("M6: results/m6/thresholds/m6_thresholds.json (make_m6_thresholds.py), the snake-check refit at the 0.97 WHO recall bound "
          "(results/m6/safety) with the unknown cut at the 30% quantile of known calibration photos' best cosine")


def json_number(value):
    """As build_assets.py writes it: JSON has no infinity, Dart and Python both read the string "Infinity"."""
    return "Infinity" if math.isinf(value) else value


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main():
    m6 = json.loads(M6.read_text())
    settings = json.loads(PIPELINE.read_text())
    require(m6["snake_cut"] == settings["snake_check"]["cutoff"], "M6 was fitted for another snake check cutoff")
    require(m6["tau_prior"] == settings["classifier"]["prior_tau"], "M6 was fitted for another prior tau")
    old = settings["decision"]["thresholds"]
    settings["decision"]["thresholds"] = {k: json_number(float(v)) for k, v in m6["thresholds"].items()}
    settings["decision"]["source"] = SOURCE
    PIPELINE.write_text(json.dumps(settings, indent=1) + "\n")
    for name, value in settings["decision"]["thresholds"].items():
        if value != old[name]:
            print(f"{name}: {old[name]} -> {value}")


if __name__ == "__main__":
    main()
