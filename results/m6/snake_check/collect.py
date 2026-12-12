"""Collect distil_oi_v3's new non-snake KINDS (training only) with M5's own collectors, given new lists.

iNaturalist kinds go through results/m5/g4/scripts/collect_negatives_v2.py and Open Images kinds through
collect_openimages.py, unchanged: taxon ids checked against their names, research grade, one photo per observation,
CC0 / BY / BY-SA / BY-NC / BY-NC-SA (open licences first), CC BY 2.0 for Open Images, no owner with a photo in
notebook 19's validation or test split, and more than 8 pHash bits from every notebook 19 photo, every earlier
negative set and each other. Only the lists and the paths are set here. One addition for Open Images: a photo with
any animal label (the Animal subtree or an animal word, checked, machine-made or boxed) is dropped as a snake-labelled
photo is, so the screens, patterns and scenes are empty of animals.

Every new kind is in the "other" class: M5's lookalike class is the elongate, snake-shaped animals only (caecilian,
earthworm, eel, legless lizard, worm lizard), and lizards other than legless ones were already "other".

Usage: python -I collect.py --work <work-dirs/ds-lab-feasibility> --source inat|openimages --out <folder>
                            [--earlier <manifest.csv> ...] [--sample]
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "results/m5/g4/scripts"))
from serpentguard import negatives  # noqa: E402
import collect_negatives_v2 as inat_collector  # noqa: E402
import collect_openimages as oi_collector  # noqa: E402

NB19 = "kaggle/m4_runs/non_snake/out_full/manifest.csv"
M5_SETS = ("m5-g4-probe/hard_negatives/manifest.csv", "m5-results/g4/data/negatives_v1/manifest.csv",
           "m5-results/g4/data/negatives_v2/manifest.csv", "m5-results/g4/data/openimages_v1/manifest.csv")
M5_OI_TABLES = "m5-results/g4/data/openimages_v1/tables"
SAMPLE_PER_KIND = 20
GROUP = "other"

# category: ((name, iNaturalist id, photos wanted), ...); about 500 a kind
INAT_KINDS = {
    "gastropod": (("Gastropoda", 47114, 300), ("Limacidae", 62471, 100), ("Arionidae", 47778, 100)),
    "chameleon": (("Chamaeleonidae", 32805, 500),),
    "lizard": (("Agamidae", 31096, 150), ("Gekkonidae", 33177, 120), ("Scincidae", 36982, 120),
               ("Varanidae", 39392, 110)),
}
# category: {Open Images label: photos wanted}; about 500 a kind
OI_KINDS = {
    "screen": {"Television": 150, "Computer monitor": 150, "Mobile phone": 100, "Tablet computer": 50, "Laptop": 50},
    "stripe_pattern": {"Pattern": 150, "Plaid": 70, "Tartan": 50, "Zebra crossing": 60, "Textile": 70,
                       "Curtain": 50, "Rug": 50},
    "water_scene": {"River": 90, "Stream": 60, "Creek": 40, "Pond": 60, "Lake": 60, "Sea": 60, "Ocean": 40,
                    "Waterfall": 40, "Watercourse": 50},
    "ground_scene": {"Leaf": 80, "Branch": 70, "Twig": 60, "Grass": 60, "Rock": 60, "Soil": 40, "Moss": 50,
                     "Bark": 40, "Pebble": 40},
}
OI_ANIMAL = "/m/0jbk"
ANIMAL_WORDS = re.compile(
    r"\b(?:animals?|wildlife|fauna|reptiles?|lizards?|amphibians?|frogs?|toads?|fish|birds?|insects?|invertebrates?"
    r"|mammals?|eels?|worms?|slugs?|snails?|molluscs?|crustaceans?|pets?|fur|feathers?|beaks?|tails?|snouts?"
    r"|whiskers)\b", re.I)


def scaled(wanted, kind_total, sample):
    """In a sample, each kind's quota shrinks to about SAMPLE_PER_KIND, shared across its taxa or labels."""
    return max(1, math.ceil(wanted * SAMPLE_PER_KIND / kind_total)) if sample else wanted


def animal_mids(classes, hierarchy):
    found = set(classes.loc[classes["DisplayName"].str.contains(ANIMAL_WORDS), "LabelName"])

    def walk(node, under):
        under = under or node["LabelName"] == OI_ANIMAL
        if under:
            found.add(node["LabelName"])
        for child in node.get("Subcategory", []):
            walk(child, under)

    walk(hierarchy, False)
    return found


def collect_inat(work, out, earlier, sample):
    inat_collector.NB19_MANIFEST = work / NB19
    inat_collector.EARLIER = earlier
    inat_collector.TAXA = tuple(
        (name, taxon_id, category, GROUP, scaled(n, sum(t[2] for t in taxa), sample))
        for category, taxa in INAT_KINDS.items() for name, taxon_id, n in taxa)
    inat_collector.main(argparse.Namespace(out=str(out)))


def collect_openimages(work, out, earlier, sample):
    oi_collector.NB19 = work / NB19
    oi_collector.EARLIER = earlier
    oi_collector.TARGETS = {category: {label: scaled(n, sum(labels.values()), sample) for label, n in labels.items()}
                            for category, labels in OI_KINDS.items()}
    snake_mids = negatives.snake_mids
    negatives.snake_mids = lambda classes, hierarchy: snake_mids(classes, hierarchy) | animal_mids(classes, hierarchy)
    tables = out / "tables"
    if not tables.exists():
        out.mkdir(parents=True, exist_ok=True)
        tables.symlink_to(work / M5_OI_TABLES)
    oi_collector.main(argparse.Namespace(out=str(out)))
    report_file = out / "report.json"
    report = json.loads(report_file.read_text())
    report["photos_with_a_snake_or_animal_label_excluded"] = report.pop("photos_with_a_snake_label_excluded")
    report["licences"] = pd.read_csv(out / "manifest.csv")["licence"].value_counts().to_dict()
    report_file.write_text(json.dumps(report, indent=1) + "\n")


def contact_sheets(out):
    """One sheet per category, to look at before the full collection."""
    manifest = pd.read_csv(out / "manifest.csv")
    for category, rows in manifest.groupby("category"):
        negatives.contact_sheet(rows.reset_index(drop=True), out, cols=5, thumb=200).save(
            out / f"sheet_{category}.jpg", quality=85)


def main(args):
    work, out = Path(args.work).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    earlier = tuple(work / p for p in M5_SETS) + tuple(Path(p).resolve() for p in args.earlier)
    collect = collect_inat if args.source == "inat" else collect_openimages
    collect(work, out, earlier, args.sample)
    if args.sample:
        contact_sheets(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", required=True)
    parser.add_argument("--source", choices=("inat", "openimages"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--earlier", action="append", default=[], help="another manifest to keep 8 bits away from")
    parser.add_argument("--sample", action="store_true", help=f"about {SAMPLE_PER_KIND} photos a kind, with sheets")
    main(parser.parse_args())
