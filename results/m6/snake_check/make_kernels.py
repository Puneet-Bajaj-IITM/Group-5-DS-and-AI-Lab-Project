"""Kernel folders for distil_oi_v3 and its shuffled-label control: M5's template and metadata, M6's dataset.

Usage: python make_kernels.py --out <folder>   (one sub-folder per variant, each ready for `kaggle kernels push -p`)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "m5/g4/scripts/kernel"))
from make_kernels import OWNER, write_kernel  # noqa: E402

OUR_DATASET = f"{OWNER}/sg-m6-g4-train"
VARIANTS = ("distil_oi_v3", "distil_oi_v3_shuffled")


def main(args):
    for variant in VARIANTS:
        write_kernel(variant, f"sg-m6-g4-{variant}", OUR_DATASET, Path(args.out) / variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    main(parser.parse_args())
