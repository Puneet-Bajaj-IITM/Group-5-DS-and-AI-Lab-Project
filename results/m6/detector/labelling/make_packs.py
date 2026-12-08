"""Labelling packs for real multi-snake photos: one zip per team member, opened offline in any browser.

The photos are iNaturalist research-grade snake observations (CC BY, CC BY-NC or CC0, none in our dataset) whose
description mentions a group (mating, two snakes, hatchlings, ...); about 1 in 5 shows 2+ snakes. Each pack holds its
photos, CREDITS.csv and labeller.html with the photos and the detector's suggested boxes (n640v2, any box scoring
>= 0.2) built in. The labeller saves labels_<pack>.json; read_labels.py turns the returned files into detector labels.

Usage: python make_packs.py --candidates <candidates.csv> --images <folder> --prelabels <prelabels.json> --out <folder>
"""
import argparse
import json
import random
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PACKS, SEED = 4, 42
GUIDE = """SerpentGuard: box every snake in real photos (about an hour)

1. Unzip, then open labeller.html in Chrome or Firefox (double-click). It works offline.
2. For each photo:
   - 2 or more snakes you can tell apart: one box per snake, tight around all of the snake you can see,
     then press Enter. Green boxes are the model's guesses: keep the right ones, delete wrong ones
     (click the box, then Backspace), draw the missing ones (drag).
   - Only 1 snake, no snake, or a tangle where you cannot tell where one snake ends: press S.
   - A snake half hidden behind another still gets its own box around the part you can see.
   - Shed skins, dead prey and drawings are not snakes.
3. Your work saves itself in the browser. When done, press "Save labels file" and send labels_{name}.json.
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--prelabels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cands = pd.read_csv(args.candidates, dtype={"photo_id": str})
    pre = json.loads(args.prelabels.read_text())
    ids = sorted(i for i in cands["photo_id"] if i in pre and (args.images / f"{i}.jpg").exists())
    random.Random(SEED).shuffle(ids)
    template = (HERE / "labeller.html").read_text()
    for k in range(PACKS):
        name = f"pack{k + 1}"
        folder = args.out / name
        if folder.exists():
            shutil.rmtree(folder)
        (folder / "images").mkdir(parents=True)
        mine = ids[k::PACKS]
        items = []
        for i in mine:
            shutil.copy(args.images / f"{i}.jpg", folder / "images" / f"{i}.jpg")
            p = pre[i]
            items.append({"id": i, "file": f"images/{i}.jpg", "w": p["w"], "h": p["h"],
                          "pre": [b[1:] for b in p["boxes"]]})
        pack = json.dumps({"name": name, "items": items}, separators=(",", ":"))
        (folder / "labeller.html").write_text(template.replace("__PACK__", pack))
        (folder / "HOW_TO.txt").write_text(GUIDE.format(name=name))
        cands[cands["photo_id"].isin(mine)][["photo_id", "obs_id", "license", "attribution", "taxon"]].to_csv(
            folder / "CREDITS.csv", index=False)
        shutil.make_archive(str(args.out / name), "zip", folder)
        print(name, len(mine), "photos")


if __name__ == "__main__":
    main()
