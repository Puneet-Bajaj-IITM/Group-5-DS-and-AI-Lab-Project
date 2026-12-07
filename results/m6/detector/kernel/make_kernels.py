"""One Kaggle kernel folder per detector variant (train_detector.VARIANTS), all private, GPU T4, on Jayesh's account.

Each folder holds kernel-metadata.json and a runner script carrying the committed repo files train_detector.py needs
(git archive of HEAD, so the kernel runs exactly what is committed); the runner unpacks them, installs the M4 kernel's
package versions and runs train_detector.py for its variant. The folders are written outside the repo.

Usage: python make_kernels.py --out <folder>
"""
import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
from train_detector import DATASETS, VARIANTS  # noqa: E402

OWNER = "jayeshbansal497"
BUNDLE = ["src", "data/classes.csv", "data/m3", "app/assets/model/pipeline.json",
          "results/m4-final/for-jayesh/reference_pipeline.py", "results/m6/multi_snake/extra_boxes.py",
          "results/m6/multi_snake/split_pass.py", "results/m6/detector/make_composites.py",
          "results/m6/detector/score_detector.py", "results/m6/detector/train_detector.py",
          "results/m6/detector/val_sets.json", "results/m6/detector/m4_baseline.json"]
PACKAGES = ["ultralytics==8.4.202", "segmentation-models-pytorch==0.6.0", "albumentations==2.0.8", "timm==1.0.31",
            "scikit-learn==1.9.1", "onnx==1.23.2", "onnxruntime==1.31.1"]  # the M4 kernel's, and the laptop's onnx
RUNNER = '''import base64, io, os, subprocess, sys, zipfile
from pathlib import Path

COMMIT, VARIANT = "{commit}", "{variant}"
BUNDLE_B64 = "{bundle}"

repo = Path("/kaggle/working/repo")
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE_B64))).extractall(repo)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{packages}], check=True)
print("repo commit", COMMIT, "variant", VARIANT, flush=True)
subprocess.run([sys.executable, str(repo / "results/m6/detector/train_detector.py")], check=True,
               env=dict(os.environ, DET_VARIANT=VARIANT))
'''


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True).stdout


def main(args):
    if git("status", "--porcelain", "--", *BUNDLE).strip():
        raise SystemExit("commit the bundled files first: the kernel runs what HEAD holds")
    commit = git("rev-parse", "--short", "HEAD").decode().strip()
    bundle = base64.b64encode(git("archive", "--format=zip", "HEAD", *BUNDLE)).decode()
    for variant in args.variants or VARIANTS:
        slug = f"sg-m6-detector-{variant}"
        folder = args.out / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{slug}.py").write_text(RUNNER.format(commit=commit, variant=variant, bundle=bundle,
                                                         packages=PACKAGES))
        meta = {"id": f"{OWNER}/{slug}", "title": slug, "code_file": f"{slug}.py", "language": "python",
                "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
                "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": list(DATASETS.values()),
                "competition_sources": [], "kernel_sources": [], "model_sources": []}
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(folder, f"commit {commit}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="*", choices=sorted(VARIANTS), help="default: all")
    main(parser.parse_args())
