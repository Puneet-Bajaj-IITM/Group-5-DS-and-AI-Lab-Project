"""Pick the Space's preset photos: validation split only, CC0 / CC BY / CC BY-SA only, iNaturalist or Open Images.

For each target species the CC-licensed validation photos are tried in photo-id order; the first the app answers
with the species' own verdict and the species as top 1 is kept. Every tried photo is written to picks.csv, so the
share the app gets right among the tried ones is on record (the presets are a demo, not a measure of accuracy).
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
WORK = REPO.parent
sys.path.insert(0, str(REPO / "deploy/space"))
import engine  # noqa: E402

SNAKE_LICENCES = ("cc0", "cc-by", "cc-by-sa")
NONSNAKE_LICENCES = ("cc0", "cc-by", "cc-by-2.0")
SNAKES = {"Naja naja": "dangerous", "Bungarus caeruleus": "dangerous", "Daboia russelii": "dangerous",
          "Echis carinatus": "dangerous", "Ptyas mucosa": "not_listed", "Fowlea piscator": "not_listed"}
NONSNAKES = ("rope_hose_belt", "earthworm")
TRIES = 15
OUT = Path(__file__).resolve().parent / "picks.csv"

e = engine.Engine()
meta = pd.read_csv(WORK / "kaggle/clean_build/out/metadata.csv", low_memory=False)
val = meta[(meta.split == "val") & meta.license.isin(SNAKE_LICENCES) & (meta.source == "inaturalist")]
assert val.path.str.startswith("val/").all()
rows = []
for species, expected in SNAKES.items():
    cands = val[val.species == species].sort_values("photo_id").head(TRIES)
    for r in cands.itertuples():
        res = e.analyse(WORK / "m5-g4-probe/photos/snakes" / r.path)
        top1 = res.top3[0][0] if res.top3 else None
        rows.append({"kind": "snake", "species": species, "path": r.path, "licence": r.license,
                     "verdict": res.verdict, "top1": top1, "p_snake": res.p_snake,
                     "right": res.verdict == expected and top1 == species})
neg = pd.read_csv(WORK / "kaggle/m4_runs/non_snake/out_full/manifest.csv")
neg = neg[(neg.split == "val") & neg.licence.isin(NONSNAKE_LICENCES)]
for category in NONSNAKES:
    for r in neg[neg.category == category].sort_values("file").head(TRIES).itertuples():
        res = e.analyse(WORK / "m5-g4-probe/photos/val_nonsnake" / r.file)
        rows.append({"kind": "nonsnake", "species": category, "path": r.file, "licence": r.licence,
                     "verdict": res.verdict, "top1": None, "p_snake": res.p_snake,
                     "right": res.verdict == engine.NO_SNAKE})
table = pd.DataFrame(rows)
table.to_csv(OUT, index=False)
print(table.groupby("species").right.agg(["sum", "count"]))
print(table[table.right].groupby("species").head(1).to_string())
