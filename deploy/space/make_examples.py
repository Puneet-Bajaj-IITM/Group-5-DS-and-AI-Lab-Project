"""Copy the Space's preset photos into examples/ with their credits (examples.json, CREDITS.md).

Validation-split photos only, licensed CC0, CC BY or CC BY-SA (never test or test_extra). The picks, and every
photo tried before them, are recorded in results/m6/space/picks.csv: the first CC-licensed validation photo per
species that the app answers as expected (for Russell's viper the first showing a whole, clearly visible live
snake), plus one keelback the app calls "Unknown", which is what it says for most keelback photos. Licences and
authors come from the dataset metadata. A photo over MAX_SIDE px is shrunk.

Usage: python deploy/space/make_examples.py [--work <ds-lab-feasibility folder>]
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "examples"
MAX_SIDE = 800
SNAKE_METADATA = "kaggle/clean_build/out/metadata.csv"
SNAKE_PHOTOS = "m5-g4-probe/photos/snakes"
NONSNAKE_MANIFEST = "kaggle/m4_runs/non_snake/out_full/manifest.csv"
NONSNAKE_PHOTOS = "m5-g4-probe/photos/val_nonsnake"
ALLOWED = {"cc0": ("CC0 1.0", "https://creativecommons.org/publicdomain/zero/1.0/"),
           "cc-by": ("CC BY", "https://creativecommons.org/licenses/by/4.0/"),
           "cc-by-sa": ("CC BY-SA", "https://creativecommons.org/licenses/by-sa/4.0/"),
           "cc-by-2.0": ("CC BY 2.0", "https://creativecommons.org/licenses/by/2.0/")}
INATURALIST_PHOTO = "https://www.inaturalist.org/photos/{}"

# (output name, title shown, metadata path)
SNAKES = [("cobra.jpg", "Spectacled cobra", "val/naja_naja/inaturalist_52744144.jpg"),
          ("krait.jpg", "Common krait", "val/bungarus_caeruleus/inaturalist_168987290.jpg"),
          ("russells_viper.jpg", "Russell's viper", "val/daboia_russelii/inaturalist_32528104.jpg"),
          ("saw_scaled_viper.jpg", "Saw-scaled viper", "val/echis_carinatus/inaturalist_29759031.jpg"),
          ("rat_snake.jpg", "Oriental rat snake", "val/ptyas_mucosa/inaturalist_11948353.jpg"),
          ("keelback.jpg", "Checkered keelback", "val/fowlea_piscator/inaturalist_52968987.jpg"),
          ("keelback_unknown.jpg", "Checkered keelback (answered Unknown)",
           "val/fowlea_piscator/inaturalist_5473886.jpg")]
NONSNAKES = [("dog.jpg", "Not a snake: a dog", "images/rope_hose_belt/openimages_02c65fc2dddbd85f.jpg"),
             ("earthworm.jpg", "Not a snake: an earthworm", "images/earthworm/inaturalist_119816171.jpg")]


def credits(work):
    """One record per preset: where it came from, who took it, and its licence."""
    meta = pd.read_csv(work / SNAKE_METADATA, low_memory=False).set_index("path")
    found = []
    for name, title, path in SNAKES:
        row = meta.loc[path]
        assert row.split == "val", f"{path} is not a validation photo"
        found.append({"file": name, "title": title, "species": row.species, "licence": row.license,
                      "attribution": row.attribution, "source_url": INATURALIST_PHOTO.format(row.photo_id),
                      "dataset_path": path, "photo": work / SNAKE_PHOTOS / path})
    manifest = pd.read_csv(work / NONSNAKE_MANIFEST).set_index("file")
    for name, title, path in NONSNAKES:
        row = manifest.loc[path]
        assert row.split == "val", f"{path} is not a validation photo"
        found.append({"file": name, "title": title, "species": None, "licence": row.licence,
                      "attribution": row.attribution, "source_url": row.url,
                      "dataset_path": path, "photo": work / NONSNAKE_PHOTOS / path})
    for record in found:
        assert record["licence"] in ALLOWED, f"{record['file']}: licence {record['licence']} is not allowed"
    return found


def place(source, target):
    """The photo as it is, or shrunk to MAX_SIDE when bigger."""
    with Image.open(source) as image:
        if max(image.size) <= MAX_SIDE:
            target.write_bytes(Path(source).read_bytes())
            return
        image.thumbnail((MAX_SIDE, MAX_SIDE))
        image.convert("RGB").save(target, quality=90)


def credits_markdown(records):
    lines = ["# Example photo credits", "",
             "Validation-split photos from the SerpentGuard dataset, used under their licences. None is from the "
             "test splits. Photos over 800 px are shrunk; nothing else is changed. "
             "For iNaturalist photos the licence version is the one shown on the source page.", "",
             "| File | Shows | Author (as credited at source) | Licence | Source |", "|---|---|---|---|---|"]
    for r in records:
        name, url = ALLOWED[r["licence"]]
        shows = r["title"] if r["species"] is None else f"{r['title']} (*{r['species']}*)"
        lines.append(f"| `{r['file']}` | {shows} | {r['attribution']} | [{name}]({url}) | {r['source_url']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, default=HERE.parents[2])
    args = parser.parse_args()
    records = credits(args.work)
    OUT.mkdir(exist_ok=True)
    for r in records:
        place(r.pop("photo"), OUT / r["file"])
    (OUT / "examples.json").write_text(json.dumps(records, indent=1) + "\n")
    (OUT / "CREDITS.md").write_text(credits_markdown(records))
    print(f"{len(records)} examples written to {OUT}")


if __name__ == "__main__":
    main()
