"""The frozen M5 app pipeline on photos from indiansnakes.org (Indian Snakebite Initiative), a source it never saw.

Photos: the species pages of https://www.indiansnakes.org/ for the 184 classes the model knows, as listed in
photos.json (species index -> photo file names on https://api.indiansnakes.org/u/). The site's label is the page's
species. Each photo goes through tool/m5/reference_m5.py (the app's own Python reference: exposure fix, snake check,
detector + U-Net crop, M5_KD with mirror pass and prior, decision rules with the app's thresholds), and the lean path
(detector box crop instead of the U-Net mask, same classifier) is scored beside it.

Usage: python m5-results/indiansnakes/score_site.py   (needs photos/ filled by fetch_photos.sh)
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
sys.path.insert(0, str(WORK / "m5-app/app/tool/m5"))
import reference_m5 as m5  # noqa: E402

ref = m5.ref
PHOTOS = HERE / "photos"
CLASSES = WORK / "m5-app/data/classes.csv"


def main():
    classes = list(csv.DictReader(open(CLASSES)))
    listed = {i for i, r in enumerate(classes) if r["who_category"] in ("1", "2")}
    pipe = m5.AppPipeline()
    s = pipe.settings
    species = pipe.tables["species"]
    index_of = {n: i for i, n in enumerate(species)}
    wanted = json.loads((HERE / "photos.json").read_text())
    rows, skipped = [], []
    for k, files in wanted.items():
        truth = classes[int(k)]["species"]
        for f in files:
            path = PHOTOS / f
            if not path.exists():
                continue
            try:
                rgb = ref.load_photo(path, s["exposure_fix"])
            except Exception as e:  # an image the decoder cannot read is counted, not scored
                skipped.append({"file": f, "truth": truth, "error": type(e).__name__})
                continue
            r = pipe.answer_rgb(rgb)
            top = [t["species"] for t in r.get("top3", [])]
            rows.append({"file": f, "truth": truth, "who_listed": int(k) in listed,
                         "p_snake": r["snake_check"]["snake_probability"], "snake": r["snake_check"]["snake"],
                         "verdict": r["verdict"], "top1": top[0] if top else "", "top3": "|".join(top)})
    n = len(rows)
    snake = [r for r in rows if r["snake"]]
    listed_rows = [r for r in rows if r["who_listed"]]
    summary = {
        "photos": n, "species": len({r["truth"] for r in rows}),
        "snake_check_says_snake": len(snake) / n,
        "top1": sum(r["top1"] == r["truth"] for r in rows) / n,
        "top3": sum(r["truth"] in r["top3"].split("|") for r in rows) / n,
        "who_listed_photos": len(listed_rows),
        "who_listed_called_dangerous": sum(r["verdict"] == "dangerous" for r in listed_rows) / max(len(listed_rows), 1),
        "who_listed_warned": sum(r["verdict"] in ("dangerous", "unknown") and r["snake"] for r in listed_rows) / max(len(listed_rows), 1),
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "unreadable_photos": skipped,
    }
    with open(HERE / "site_predictions.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (HERE / "site_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
