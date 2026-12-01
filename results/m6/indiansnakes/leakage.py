"""Are any indiansnakes.org test photos already in our dataset? Same perceptual hash as the dataset build
(kaggle/clean_build/03_process_dataset.ipynb: 32x32 grey, LANCZOS, DCT, top-left 8x8 against its median).
Each site photo's nearest hash among all 121,566 dataset photos, by split; within 4 bits counts as a copy (M2's rule)."""
import csv, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
PHASH_SIZE, PHASH_KEEP, NEAR_COPY_BITS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash(path):
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L").resize((PHASH_SIZE, PHASH_SIZE), Image.LANCZOS), dtype=np.float32)
    low = dctn(gray, norm="ortho")[:PHASH_KEEP, :PHASH_KEEP].flatten()
    return int("".join("1" if b else "0" for b in low > np.median(low[1:])), 2)


meta = list(csv.DictReader(open(WORK / "kaggle/clean_build/out/metadata.csv")))
bank = np.array([int(r["phash"], 16) for r in meta], dtype=np.uint64)
splits = np.array([r["split"] for r in meta])
species = np.array([r["species"] for r in meta])
rows = list(csv.DictReader(open(HERE / "site_predictions.csv")))
out = []
for r in rows:
    h = np.uint64(phash(HERE / "photos" / r["file"]))
    d = POPCOUNT[(bank ^ h).view(np.uint8).reshape(-1, 8)].sum(axis=1)
    i = int(d.argmin())
    out.append({"file": r["file"], "truth": r["truth"], "nearest_bits": int(d[i]), "nearest_split": splits[i],
                "nearest_species": species[i], "nearest_path": meta[i]["path"]})
copies = [o for o in out if o["nearest_bits"] <= NEAR_COPY_BITS]
summary = {"photos": len(out), "copies_within_bits": NEAR_COPY_BITS, "copies": len(copies),
           "copies_by_split": {s: sum(o["nearest_split"] == s for o in copies) for s in sorted({o["nearest_split"] for o in copies})},
           "copies_same_species": sum(o["nearest_species"] == o["truth"] for o in copies),
           "distance_histogram_0_to_10": [sum(o["nearest_bits"] == b for o in out) for b in range(11)]}
with open(HERE / "leakage.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
(HERE / "leakage.json").write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
