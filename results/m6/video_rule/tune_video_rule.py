"""Tune the video snake rule (video.video_snake_frames) on dev clips only.

A video frame counts as a snake frame when it passes the snake check's cut AND the mean P(snake) over the last
`window_seconds` of processed frames reaches `mean_cut`; a sighting then needs `snake_run` (3) such frames in a row,
as the app does. Only the snake check is read here (no classifier), so the question is just: does a sighting start?

Dev clips (no test clip is read):
  snake     synthetic clips (video.synthesize_clip) of validation snake photos, plus the 4 real dev clips
  no snake  synthetic clips of the 600 validation non-snake photos, plus M5's 3 tuning negatives
            (chameleon, eagle, river), which M5 already tuned on

Rule, fixed before any result was read: among settings that start a sighting on at least 99% of the dev snake
clips that start one with the rule off, at every latency, and whose median start is at most 1 s later than with
the rule off, pick the one that starts on the fewest dev no-snake clips; ties go to the lower mean_cut, then the
shorter window.

Usage: python tune_video_rule.py --m5-data <work-dirs/m5-results> --work <work-dirs> --cache DIR
"""
import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M6 = HERE.parent
sys.path.insert(0, str(M6.parents[1] / "src"))
sys.path.insert(0, str(M6 / "video_gate"))
from serpentguard import video  # noqa: E402
import snake_check_video as scv  # noqa: E402

SEED, N_SNAKE_PHOTOS, CLIP_SECONDS = 42, 400, 6
LATENCIES = (0.1, 0.25, 0.4, 0.8)
SNAKE_RUN = 3
GRID = {"window_seconds": (0.5, 1.0, 2.0), "mean_cut": (0.3, 0.4, 0.5, 0.6, 0.7)}
KEEP_SHARE, MAX_DELAY_S = 0.99, 1.0
TUNING_NEGATIVES = ("negative_chameleon_1915.mp4", "negative_eagle_goa.ogv", "negative_river_wyoming.webm")
OUT = HERE / "results"


def dev_clips(work):
    """(name, kind, how to read) of every dev clip."""
    rng = np.random.default_rng(SEED)
    snakes = sorted((work / "m5-g4-probe/photos/snakes/val").rglob("*.jpg"))
    rows = [(f"synthetic_snake/{p.parent.name}/{p.name}", "snake", ("photo", p))
            for p in rng.choice(snakes, N_SNAKE_PHOTOS, replace=False)]
    rows += [(f"synthetic_nonsnake/{p.parent.name}/{p.name}", "no_snake", ("photo", p))
             for p in sorted((work / "m5-g4-probe/photos/val_nonsnake").rglob("*.jpg"))]
    old = pd.read_csv(work / "m5-g5/results/m4/video/clips.csv")
    rows += [(c, "snake", ("file", work / "m4-video-clips" / c)) for c in old.loc[old["split"] == "dev", "clip"]]
    rows += [(c, "no_snake", ("file", work / "m4-video-clips" / c)) for c in TUNING_NEGATIVES]
    return rows


def frames_of(source, co):
    kind, path = source
    if kind == "file":
        return co.read_video(path)
    seed = SEED + int(hashlib.sha256(str(path.name).encode()).hexdigest(), 16) % 10_000
    clip = video.synthesize_clip(video.load_raw_rgb(path), seconds=CLIP_SECONDS, seed=seed)
    return clip.frames, float(clip.params["fps"])


def p_snake_of(name, source, check, ref, settings, co, cache):
    target = cache / (hashlib.sha256(f"{name}|{check.tag}|{CLIP_SECONDS}|{SEED}".encode()).hexdigest()[:20] + ".npz")
    if target.exists():
        saved = np.load(target)
        return saved["p_snake"], float(saved["fps"])
    frames, fps = frames_of(source, co)
    p = check.p_snake_batch([ref.fix_exposure(f, settings["exposure_fix"]) for f in frames])
    np.savez(target, p_snake=p, fps=fps)
    return p, fps


def first_sighting(admitted, times):
    run = 0
    for ok, t in zip(admitted, times):
        run = run + 1 if ok else 0
        if run >= SNAKE_RUN:
            return float(t)
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5-data", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.m5_data / "g5/code"))
    import clip_outputs as co
    frozen = args.m5_data / "test/g5"
    ref = co.load_reference(frozen / "reference_frozen.py")
    settings = json.loads((frozen / "models_frozen/pipeline.json").read_text())
    check = scv.SnakeCheck(args.m5_data / "g4/runs/distil_oi/snake_check.onnx", ref, settings)

    clips = dev_clips(args.work)
    series = {}
    for i, (name, kind, source) in enumerate(clips):
        series[name] = (kind, *p_snake_of(name, source, check, ref, settings, co, args.cache))
        if i % 100 == 0:
            print(f"{i}/{len(clips)} {name}", flush=True)

    rows = []
    settings_grid = [{"window_seconds": None, "mean_cut": None}] + [
        dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    for setting, latency in itertools.product(settings_grid, LATENCIES):
        for name, (kind, p, fps) in series.items():
            kept, times = video.schedule(len(p), fps, latency)
            ps = p[kept]
            admitted = (ps >= scv.SNAKE_CUT if setting["mean_cut"] is None else video.video_snake_frames(
                ps, times, scv.SNAKE_CUT, setting["mean_cut"], setting["window_seconds"]))
            rows.append({**setting, "latency_s": latency, "clip": name, "kind": kind,
                         "sighting_s": first_sighting(admitted, times)})
    table = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "dev_sightings.csv", index=False)

    off = table[table.mean_cut.isna()]
    off_started = off[(off.kind == "snake") & off.sighting_s.notna()].set_index(["latency_s", "clip"])
    summary = []
    for (window, cut), t in table[table.mean_cut.notna()].groupby(["window_seconds", "mean_cut"]):
        row = {"window_seconds": window, "mean_cut": cut, "ok": True}
        for latency, tl in t.groupby("latency_s"):
            snake = tl[tl.kind == "snake"].set_index("clip")
            base = off_started.loc[latency]
            kept = snake.loc[base.index].sighting_s.notna().mean()
            delay = (snake.loc[base.index].sighting_s.median() - base.sighting_s.median())
            neg = tl[tl.kind == "no_snake"].sighting_s.notna().sum()
            row |= {f"snake_kept@{latency}": kept, f"delay_s@{latency}": delay, f"no_snake_started@{latency}": int(neg)}
            row["ok"] &= bool(kept >= KEEP_SHARE and delay <= MAX_DELAY_S)
        row["no_snake_started_total"] = sum(v for k, v in row.items() if k.startswith("no_snake_started@"))
        summary.append(row)
    summary = pd.DataFrame(summary)
    base_neg = {f"off no_snake_started@{l}": int(off[(off.kind == "no_snake") & (off.latency_s == l)].sighting_s.notna().sum())
                for l in LATENCIES}
    ok = summary[summary.ok].sort_values(["no_snake_started_total", "mean_cut", "window_seconds"])
    chosen = None if ok.empty else ok.iloc[0].to_dict()
    summary.to_csv(OUT / "dev_grid.csv", index=False)
    counts = {k: int(sum(1 for v in series.values() if v[0] == k)) for k in ("snake", "no_snake")}
    (OUT / "chosen.json").write_text(json.dumps({"clips": counts, "rule_off": base_neg, "chosen": chosen,
                                                 "selection": __doc__.split("Rule, fixed")[1].split("Usage")[0].strip()},
                                                indent=1, default=float) + "\n")
    print(json.dumps({"clips": counts, "rule_off": base_neg}, indent=1))
    print(summary.round(3).to_string(index=False))
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
