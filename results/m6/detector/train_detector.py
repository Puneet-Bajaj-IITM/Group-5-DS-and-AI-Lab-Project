"""M6 detector: the M4 recipe plus multi-snake composites, at 640 px (320 px is the comparison), exported as the app's
detector.onnx was and scored on frozen validation photos with the multi-snake measurement. Runs on a Kaggle T4.

The M4 recipe is notebook 20's, unchanged: the experiment subset's 13,501 training photos with Grounding DINO boxes,
1,500 non-snake training photos as backgrounds (seed 42), front_end.DET and front_end.YOLO_ARGS. Added: COMPOSITES
photos from make_composites.py. Scored on validation only (score_detector.py); the negative control must fail.

Variant (DET_VARIANT, set by the kernel/make_kernels.py runner): start weights and input size, see VARIANTS.
The v2 variants (V2) change only the photos, after v1 left phantom boxes on cracks, pipes, bark and water and missed
most snakes in real multi-snake photos (score_real.py): V2_COMPOSITES composites in place of COMPOSITES, and every
`negatives_v3` and `openimages_v3` photo (the M6 snake-check junk kinds: water and ground scenes, patterns, screens,
lizards, slugs) added as backgrounds, from DET_G4V3. Their non-snakes are also pasted on as composite backgrounds.
The v3 variant (V3) is n640v2 plus one change, after v2 showed synthetic pairs do not carry over to real groups:
the team's hand-boxed real multi-snake photos (labelling/read_labels.py, from DET_REAL), each repeated REAL_REPEATS
times so about 300 photos weigh in among some 23,000.
Smoke (DET_SMOKE=1): the whole script on a laptop CPU, on local copies laid out as the Kaggle inputs (the DATASETS
environment variables), with a few photos, one epoch and start weights from DET_START, writing to DET_OUT.
"""
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.update(NO_ALBUMENTATIONS_UPDATE="1", YOLO_VERBOSE="False")

import onnx  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE))
import make_composites as mc  # noqa: E402
import score_detector  # noqa: E402
from serpentguard import data, front_end  # noqa: E402
from ultralytics import YOLO  # noqa: E402

VARIANTS = {"n640": ("yolo26n.pt", 640), "n320": ("yolo26n.pt", 320), "s640": ("yolo26s.pt", 640),
            "n640v2": ("yolo26n.pt", 640), "s640v2": ("yolo26s.pt", 640), "n640v3": ("yolo26n.pt", 640)}
V2 = {"n640v2", "s640v2", "n640v3"}
V3 = {"n640v3"}
REAL_REPEATS = 4
V2_COMPOSITES = 8000
V2_ORIGINS = ("negatives_v3", "openimages_v3")
DATASETS = {"DET_DATA": "puneetbajajiitm/serpentguard-indian-snakes-clean",
            "DET_MASKS": "puneetbajajiitm/serpentguard-sam-masks",
            "DET_SUBSET": "puneetbajajiitm/serpentguard-m3-subset",
            "DET_G4": "puneetbajajiitm/sg-m5-g4-train",   # its 18,769 non-snake training and 600 validation non-snakes
            "DET_G4V3": "puneetbajajiitm/sg-m6-g4-train",  # the same plus the M6 snake-check junk kinds (V2 only)
            "DET_REAL": "puneetbajajiitm/sg-m6-real-multi"}  # read_labels.py output: labelled.csv and images/ (V3 only)
COMPOSITES = 4000          # about a fifth of the training photos; README says why
NEGATIVES = 1500           # M4's non-snake backgrounds: 10% of its 15,001 training photos
CALIBRATION_PHOTOS = 7999  # results/m5/g4/README.md
SUBSET_FINGERPRINT = "40196d19a68e"  # notebook 20's check that this is the experiment subset
SEED = 42
OPSET, DETECTOR_ROWS = 17, 5  # the app's export: m4-final/for-jayesh/export_onnx.py, export_detector
SHEET_COMPOSITES = 12
SMOKE = dict(photos=16, composites=8, negatives=4, scored=6, epochs=1, batch=4)
KAGGLE_OUT = Path("/kaggle/working")
ID_COLUMNS = ["path", "image_file", "snake_boxes"]


def config():
    """Where this run reads and writes, and its sizes: a Kaggle run, or a laptop smoke run (DET_SMOKE)."""
    smoke = bool(os.environ.get("DET_SMOKE"))
    variant = os.environ["DET_VARIANT"]
    start, size = VARIANTS[variant]
    if smoke:
        roots = {name: Path(os.environ[name]) for name in DATASETS}
        return SimpleNamespace(smoke=True, variant=variant, start=os.environ["DET_START"], size=size,
                               v2=variant in V2, v3=variant in V3, composites=SMOKE["composites"], negatives=SMOKE["negatives"],
                               out=Path(os.environ["DET_OUT"]), **roots)
    import kagglehub
    roots = {name: Path(kagglehub.dataset_download(handle)) for name, handle in DATASETS.items()}
    return SimpleNamespace(smoke=False, variant=variant, start=start, size=size, v2=variant in V2, v3=variant in V3,
                           composites=V2_COMPOSITES if variant in V2 else COMPOSITES,
                           negatives=NEGATIVES, out=KAGGLE_OUT, **roots)


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def inputs(run):
    """Notebook 20's detector photos and backgrounds, the photos to cut snakes from, and the held photographers."""
    metadata = pd.read_csv(run.DET_DATA / "metadata.csv", dtype=data.ID_TYPES, low_memory=False)
    subset = pd.read_csv(next(run.DET_SUBSET.rglob("subset.csv")), dtype=data.ID_TYPES)
    mask_stats = pd.read_csv(next(run.DET_MASKS.rglob("mask_stats.csv")))
    train = metadata[metadata["split"].eq("train")]
    calibration = data.calibration_set(train, subset)
    if not run.smoke:
        fingerprint = hashlib.sha256("\n".join(sorted(subset["path"])).encode()).hexdigest()
        assert fingerprint.startswith(SUBSET_FINGERPRINT), "this is not the experiment subset"
        assert len(calibration) == CALIBRATION_PHOTOS, f"{len(calibration)} calibration photos"
    photos = run.DET_DATA / "data"
    boxes = mask_stats[["path", "snake_boxes"]].assign(
        snake_boxes=lambda f: f["snake_boxes"].map(lambda t: json.loads(t) if isinstance(t, str) and t.strip() else []))
    detector = train[train["path"].isin(subset["path"])][["path"]].merge(boxes, on="path", validate="one_to_one")
    detector = detector[detector["snake_boxes"].map(len) > 0].assign(
        image_file=lambda f: [str(photos / p) for p in f["path"]]).reset_index(drop=True)
    nonsnake = pd.read_csv(run.DET_G4 / "nonsnake_train.csv").assign(
        image_file=lambda f: [str(run.DET_G4 / p) for p in f["path"]])
    held = mc.held_observers(metadata, calibration)
    pool = mc.snake_pool(metadata, mask_stats, held, run.DET_MASKS, photos)
    if run.smoke:
        present = lambda f: f[[Path(p).exists() for p in f["image_file"]]].reset_index(drop=True)
        detector = present(detector).head(SMOKE["photos"])
        pool = pool[[Path(a).exists() and Path(b).exists() for a, b in zip(pool["image_file"], pool["mask_file"])]]
    negatives = nonsnake[nonsnake["origin"].eq("nb19")].sample(run.negatives, random_state=SEED)
    if run.v2:
        junk = pd.read_csv(run.DET_G4V3 / "nonsnake_train.csv")
        junk = junk[junk["origin"].isin(V2_ORIGINS)].assign(image_file=lambda f: [str(run.DET_G4V3 / p) for p in f["path"]])
        if run.smoke:
            junk = junk[[Path(p).exists() for p in junk["image_file"]]].head(SMOKE["negatives"])
        negatives = pd.concat([negatives, junk], ignore_index=True)
        nonsnake = pd.concat([nonsnake, junk], ignore_index=True)
    if run.v3:
        detector = pd.concat([detector, real_rows(run)], ignore_index=True)
    return (metadata, calibration, held, detector, negatives[["path", "image_file"]],
            nonsnake["image_file"].tolist(), pool.reset_index(drop=True))


def real_rows(run):
    """The hand-boxed real multi-snake photos, REAL_REPEATS times each under distinct paths (the trainer names files by
    path), with their pixel boxes."""
    real = pd.read_csv(run.DET_REAL / "labelled.csv", dtype={"photo_id": str})
    real = real.assign(image_file=[str(run.DET_REAL / "images" / f"{i}.jpg") for i in real["photo_id"]],
                       snake_boxes=real["snake_boxes"].map(json.loads))
    if run.smoke:
        real = real[[Path(p).exists() for p in real["image_file"]]]
    return pd.concat([real.assign(path=real["path"].str.replace(".jpg", f"__r{k}.jpg", regex=False))
                      for k in range(REAL_REPEATS)], ignore_index=True)[ID_COLUMNS]


def check_sources(composites, pool, metadata, calibration, held):
    """No snake in a composite is a calibration photo or by a held photographer; the snakes are training photos."""
    used = mc.snake_sources(composites, pool)
    split = metadata.set_index("path").loc[used["path"], "split"]
    assert split.eq("train").all() and not set(used["path"]) & set(calibration["path"]), "a held-out photo was used"
    assert not set(used["observer_id"]) & held, "a held-out photographer was used"
    return len(used)


def export_onnx(weights, size):
    """As the app's detector.onnx: opset 17, fp32, fixed input, no NMS in the graph, output (1, 5, anchors)."""
    path = Path(YOLO(str(weights)).export(format="onnx", imgsz=size, opset=OPSET, half=False, simplify=False,
                                          dynamic=False, verbose=False))
    shape = [d.dim_value for d in onnx.load(str(path)).graph.output[0].type.tensor_type.shape.dim]
    assert shape[:2] == [1, DETECTOR_ROWS], f"the detector's output is {shape}, not (1, {DETECTOR_ROWS}, anchors)"
    return path, shape


def draw_sheet(composites, root, target):
    """A few composites as the trainer reads them, with the boxes from their label files."""
    picks = random.Random(SEED).sample(range(len(composites)), min(SHEET_COMPOSITES, len(composites)))
    stems = [Path(composites["path"][i]).with_suffix("").as_posix().replace("/", "__") for i in picks]
    mc.label_sheet(root / "images/train", root / "labels/train", stems, target)


def main():
    started, run = time.perf_counter(), config()
    if run.smoke:
        front_end.TMP = run.out / "tmp"
    front_end.TMP.mkdir(parents=True, exist_ok=True)
    os.chdir(front_end.TMP)  # Ultralytics downloads its starting weights into the working folder
    metadata, calibration, held, detector, negatives, backgrounds, pool = inputs(run)
    log(f"{run.variant}: {len(detector):,} detector photos, {len(negatives):,} non-snake backgrounds, "
        f"{len(pool):,} snake photos to cut from, {len(backgrounds):,} non-snake photos to paste on")
    composites = mc.build(pool, backgrounds, run.composites, front_end.TMP / mc.FOLDER)
    sources = check_sources(composites, pool, metadata, calibration, held)
    composites.to_csv(run.out / "composites.csv", index=False)
    log(f"{len(composites):,} composites from {sources:,} snake photos, snakes per composite:",
        composites["snake_boxes"].map(len).value_counts().sort_index().to_dict())
    name, folder = f"m6-{run.variant}", run.out / "detector"
    settings = dict(front_end.DET, size=run.size, **({k: SMOKE[k] for k in ("epochs", "batch")} if run.smoke else {}))
    frame = pd.concat([detector[ID_COLUMNS], composites[ID_COLUMNS]], ignore_index=True)
    front_end.train_yolo(name, run.start, frame, folder, settings, True, "detector.pt", negatives=negatives)
    draw_sheet(composites, front_end.TMP / "yolo_sets" / name, run.out / "composites_sheet.jpg")
    onnx_file, shape = export_onnx(folder / "detector.pt", run.size)
    shutil.copy(onnx_file, run.out / "detector.onnx")
    log(f"exported {shape}; scoring on validation photos")
    result = score_detector.score(run.out / "detector.onnx", run.DET_DATA / "data", run.DET_G4 / "nonsnake_val",
                                  SMOKE["scored"] if run.smoke else None)
    (run.out / "score.json").write_text(json.dumps(result, indent=1, default=str) + "\n")
    trained = json.loads((folder / "run.json").read_text())
    summary = {"variant": run.variant, "start": str(run.start), "size": run.size, "smoke": run.smoke,
               "composites": len(composites), "train_photos": trained["train_photos"],
               "train_seconds": trained["seconds"], "total_seconds": time.perf_counter() - started,
               "onnx_output": shape, "new": result["summary"],
               "m4": json.loads((HERE / "m4_baseline.json").read_text())["summary"]}
    (run.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
