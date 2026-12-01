"""Place the four ONNX models in deploy/space/models and check each against its frozen size and SHA-256.

The models are not in git (73 MB). They come either from the frozen M5 folders on a team laptop (`--work`) or
from a URL folder holding the same file names (`--url`, e.g. a Hugging Face model repo's resolve/main/ link).
The app calls `verify()` at start-up and refuses to run on a file whose hash differs.

Usage: python deploy/space/fetch_models.py --work <ds-lab-feasibility folder>
       python deploy/space/fetch_models.py --url https://huggingface.co/<org>/<repo>/resolve/main
"""
import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

MODELS = Path(__file__).resolve().parent / "models"
CHUNK = 1 << 20

# name -> (bytes, SHA-256, source in the work folder). Hashes: results/m5/test/FREEZE.md section 2 (detector,
# segmenter, snake check) and app/assets/model/pipeline.json model_sha256 (classifier, M5_KD).
MODEL_FILES = {
    "classifier.onnx": (20826597, "fddf692861af4187cec1d1372d355a70fc4e497c2ea78203bcf60a5be6aa01d6",
                        "m5-results/test/g5/models_frozen/classifier.onnx"),
    "detector.onnx": (9680263, "1d2da244575a39c23ebab6ee2f4f04b1c672794031a56fab9d49dc5176f4f9ba",
                      "m5-results/test/g5/models_frozen/detector.onnx"),
    "segmenter.onnx": (26498348, "da5d59baca34eda5993d837673449b99ccd178c98bbd6755a6b20bbea6f99269",
                       "m5-results/test/g5/models_frozen/segmenter.onnx"),
    "snake_check.onnx": (16024818, "8d11ea7c265fa397ced36fb2d4908bd41bad8ebf1f50efe054ad23aad626da74",
                         "m5-results/g4/runs/distil_oi/snake_check.onnx"),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def problem(name, models=MODELS):
    """What is wrong with one model file, or None when it is the frozen one."""
    size, digest, _ = MODEL_FILES[name]
    path = models / name
    if not path.exists():
        return f"{name}: missing"
    if path.stat().st_size != size or sha256(path) != digest:
        return f"{name}: not the frozen file (expected {size} bytes, SHA-256 {digest[:12]}...)"
    return None


def verify(models=MODELS):
    if found := [p for name in MODEL_FILES if (p := problem(name, models))]:
        raise RuntimeError("model files are not ready; run fetch_models.py. " + "; ".join(found))


def fetch(work=None, url=None):
    MODELS.mkdir(exist_ok=True)
    for name, (_, _, source) in MODEL_FILES.items():
        if problem(name) is None:
            continue
        if work:
            shutil.copy2(Path(work) / source, MODELS / name)
        else:
            urllib.request.urlretrieve(f"{url.rstrip('/')}/{name}", MODELS / name)
        print("placed", name)
    verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--work", type=Path, help="the ds-lab-feasibility folder holding m5-results")
    source.add_argument("--url", help="a URL folder holding the four .onnx files")
    args = parser.parse_args()
    try:
        fetch(args.work, args.url)
    except RuntimeError as error:
        sys.exit(str(error))
    for name, (size, digest, _) in MODEL_FILES.items():
        print(f"{name:18s} {size:>11,d} bytes  {digest}  ok")


if __name__ == "__main__":
    main()
