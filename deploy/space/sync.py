"""Copy the reference code and settings the Space runs into deploy/space, from their one source of truth.

The Space repository holds only deploy/space, so the frozen reference pipeline (which lives in the work folder,
outside git) and the M6 decision settings are vendored here. Run this after any source changes; `--check` only
compares and exits 1 on a difference (tests/test_space.py runs it when the sources are on disk).

Usage: python deploy/space/sync.py [--work <ds-lab-feasibility folder>] [--check]
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_WORK = REPO.parent

# destination (relative to deploy/space) -> source, relative to the repo ("repo") or the work folder ("work")
VENDORED = {
    "vendor/reference_pipeline.py": ("work", "m4-final/for-jayesh/reference_pipeline.py"),
    "vendor/reference_frozen.py": ("work", "m5-results/test/g5/reference_frozen.py"),
    "vendor/log_counts.npy": ("work", "m5-results/test/g5/log_counts.npy"),
    "models/pipeline.json": ("work", "m5-results/test/g5/models_frozen/pipeline.json"),
    # tables_frozen.json carries M5_KD's prototypes; models_frozen/tables.json still holds the M4 ones
    "models/tables.json": ("work", "m5-results/test/g5/tables_frozen.json"),
    "models/m6_thresholds.json": ("repo", "results/m6/thresholds/m6_thresholds.json"),
    "models/species.json": ("repo", "app/assets/species.json"),
}

# The frozen file finds reference_pipeline through the work folder's layout; in the Space it sits beside it, and the
# Space's shallow /app path has no parents[2], so the line is dropped from the copy.
PATCHES = {
    "vendor/reference_frozen.py": ('sys.path.insert(0, str(HERE.parents[2] / "m4-final/for-jayesh"))\n', ""),
}


def sources(work):
    roots = {"repo": REPO, "work": Path(work)}
    return {HERE / dest: roots[root] / rel for dest, (root, rel) in VENDORED.items()}


def expected(dest, src):
    """The bytes the vendored file should hold: the source, with its patch applied."""
    data = src.read_bytes()
    if patch := PATCHES.get(str(dest.relative_to(HERE))):
        old, new = (part.encode() for part in patch)
        if old not in data:
            sys.exit(f"patch for {dest.relative_to(HERE)} no longer matches its source")
        data = data.replace(old, new)
    return data


def stale(work):
    """Vendored files that are missing or differ from their (patched) source."""
    return [dest for dest, src in sources(work).items() if not dest.exists() or dest.read_bytes() != expected(dest, src)]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    missing = [src for src in sources(args.work).values() if not src.exists()]
    if missing:
        sys.exit(f"sources not found: {[str(m) for m in missing]}")
    changed = stale(args.work)
    if args.check:
        print("\n".join(str(d.relative_to(HERE)) for d in changed) or "vendored files match their sources")
        sys.exit(1 if changed else 0)
    for dest in changed:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(expected(dest, sources(args.work)[dest]))
        print("copied", dest.relative_to(HERE))


if __name__ == "__main__":
    main()
