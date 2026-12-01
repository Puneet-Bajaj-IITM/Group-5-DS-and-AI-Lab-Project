"""Dev-clip video check of a snake-check model, as the app runs it: P(snake) >= cut and 3 snake frames in a row.

Counts, at each processing latency, the dev no-snake clips that start a sighting and the dev snake clips that do.
The clips, the frame schedule and the p_snake cache are results/m6/video_rule/tune_video_rule.py's own (the cache
is keyed on the ONNX file, so a new model is scored afresh). No test clip is read. For distil_oi this must give
134 / 118 / 110 / 91 of 603 no-snake clips at 0.1 / 0.25 / 0.4 / 0.8 s (results/m6/video_rule/results/chosen.json).

Usage: python video_dev.py --m5-data <work-dirs/m5-results> --work <work-dirs> --cache DIR
                                 --onnx <snake_check.onnx> --cut <P(snake) cut> --name <model> --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "video_rule"))
import tune_video_rule as tvr  # noqa: E402  (puts the repo's src and video_gate on the path)


def started(series, cut, latency):
    """Per kind, how many clips start a sighting."""
    counts = {"snake": 0, "no_snake": 0}
    for kind, p, fps in series.values():
        kept, times = tvr.video.schedule(len(p), fps, latency)
        counts[kind] += tvr.first_sighting(p[kept] >= cut, times) is not None
    return counts


def main(args):
    args.cache.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.m5_data / "g5/code"))
    import clip_outputs as co
    frozen = args.m5_data / "test/g5"
    ref = co.load_reference(frozen / "reference_frozen.py")
    settings = json.loads((frozen / "models_frozen/pipeline.json").read_text())
    check = tvr.scv.SnakeCheck(args.onnx, ref, settings)
    series = {name: (kind, *tvr.p_snake_of(name, source, check, ref, settings, co, args.cache))
              for name, kind, source in tvr.dev_clips(args.work)}
    totals = {k: sum(v[0] == k for v in series.values()) for k in ("snake", "no_snake")}
    by_latency = {str(latency): started(series, args.cut, latency) for latency in tvr.LATENCIES}
    result = {"model": args.name, "onnx_tag": check.tag, "cut": args.cut, "snake_run": tvr.SNAKE_RUN,
              "clips": totals, "started_by_latency_s": by_latency}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--m5-data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--cut", type=float, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
