"""The video path as the app runs it: the snake check decides each frame, and a sighting needs 3 snake frames in a row.

The frozen G5 run (results/m5/test/g5) gated video with the M4 detector + U-Net, and every no-snake clip locked on
"Dangerous". The app gates with the snake check instead (`usesSnakeCheck`: the box no longer decides) and, since M6,
starts a sighting only after `snakeRun` = 3 snake frames in a row (app/lib/inference/video_lock.dart). This scores
the same 36 clips (8 no-snake, 28 real snake) with the frozen classifier and thresholds under three arms:

  frozen   M4 gate, switch 3 s, run 1      must reproduce results/m5/test/g5/results/*.csv (instrument)
  check    snake check, switch 2 s, run 1  the app's gate alone
  app      snake check, switch 2 s, run 3  the app today

Every frame is read as clip_outputs.py read it; the snake check sees the exposure-fixed frame letterboxed as the
app builds a photo for it (results/m5/g4/scripts/app_inputs.py; P(snake) >= the frozen cut). A frame the snake check passes but the M4 gate did not has no
saved classifier output, so it is classified here: the U-Net mask's crop when there is one, else the whole frame,
as the app does. Per-clip work is cached on the clip file, the snake check file and the frozen outputs file.

Usage: python snake_check_video.py --m5-data <work-dirs/m5-results> --old-clips <m4-video-clips> --cache DIR
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "src"))
from serpentguard import video  # noqa: E402  (this repo's lock, with snake_run, before the M5 helpers load theirs)

SNAKE_CUT = 0.20484977503483762
SNAKE_CHECK_SIZE = 256
LATENCIES = (0.1, 0.25, 0.4, 0.8)
ARMS = {"frozen": ("gate", {"switch_seconds": 3.0, "snake_run": 1}),
        "check": ("snake_check", {"switch_seconds": 2.0, "snake_run": 1}),
        "app": ("snake_check", {"switch_seconds": 2.0, "snake_run": 3})}
INSTRUMENT_COLUMNS = ("frames", "snake_frames", "ever_dangerous", "locked_frames", "changes_after_first_answer")
OUTPUT_KEYS = ("embedding", "species_logits", "who_logits", "genus_logits", "family_logits")
OUT = HERE / "results"


def digest(path, n=12):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


class SnakeCheck:
    def __init__(self, onnx_file, ref, settings):
        self.session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name
        self.tag = digest(onnx_file)
        self.ref, self.settings = ref, settings

    def p_snake(self, rgb):
        """`rgb` is already exposure-fixed."""
        return float(self.p_snake_batch([rgb])[0])

    def p_snake_batch(self, rgbs, batch=32):
        pad, norm = self.settings["letterbox"]["pad_rgb"], self.settings["normalise"]
        out = []
        for i in range(0, len(rgbs), batch):
            x = np.concatenate([self.ref.normalise(self.ref.letterbox(rgb, SNAKE_CHECK_SIZE, pad), norm)
                                for rgb in rgbs[i:i + batch]]).astype(np.float32)
            out.append(self.session.run(["probs"], {self.name: x})[0][:, 0])  # the model outputs softmax already
        return np.concatenate(out)


def clip_frames(row, path, saved_file, check, ref, pipeline, co, cache):
    key = f"{row['clip']}__{digest(path)}__{digest(saved_file)}__{check.tag}.npz"
    target = cache / key
    if target.exists():
        return dict(np.load(target))
    frames, _ = co.read_video(path)
    saved = dict(np.load(saved_file))
    assert len(frames) == len(saved["passed"]), f"{row['clip']}: {len(frames)} frames, {len(saved['passed'])} saved"
    p_snake = np.zeros(len(frames))
    added = np.zeros(len(frames), bool)
    for i, frame in enumerate(frames):
        rgb = ref.fix_exposure(frame, pipeline.settings["exposure_fix"])
        p_snake[i] = check.p_snake(rgb)
        if p_snake[i] >= SNAKE_CUT and not saved["passed"][i]:
            _, mask = pipeline.gate(rgb)
            height, width = rgb.shape[:2]
            window = None if mask is None else ref.crop_window(
                ref.clean_mask(mask, pipeline.settings["mask_cleanup"]), height, width,
                pipeline.settings["crop"]["padding"])
            crop = rgb if window is None else rgb[window[0]:window[1], window[2]:window[3]]
            result = pipeline.classify(crop)
            for k in OUTPUT_KEYS:
                saved[k][i] = np.asarray(result[k], dtype=np.float32)
            added[i] = True
    out = {"fps": saved["fps"], "passed": saved["passed"], "p_snake": p_snake, "added": added,
           **{k: saved[k] for k in OUTPUT_KEYS}}
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(target)
    return out


def as_frames(saved, gate, clips, le):
    t = clips.thresholds
    temps = {"probs": t.temperature, "who": t.temperature_who}
    parts = {name: (le.softmax(saved[key], temps.get(name, 1.0)) if name != "embedding"
                    else saved[key].astype(np.float64)) for name, key in le.PART_KEYS.items()}
    passed = saved["passed"].astype(bool) if gate == "gate" else saved["p_snake"] >= SNAKE_CUT
    return {"fps": float(saved["fps"]), "passed": passed, "parts": parts}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5-data", type=Path, required=True)
    parser.add_argument("--old-clips", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None, help="clip names, for a smoke run")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    g5, frozen = args.m5_data / "g5", args.m5_data / "test/g5"
    sys.path.insert(0, str(g5 / "code"))
    import clip_outputs as co
    import lock_eval as le
    assert le.video is video, "the lock must be this repo's"
    ref = co.load_reference(frozen / "reference_frozen.py")
    pipeline = ref.Pipeline(str(frozen / "models_frozen"), threads=1)
    onnx_file = args.m5_data / "g4/runs/distil_oi/snake_check.onnx"
    check = SnakeCheck(onnx_file, ref, pipeline.settings)
    clips = le.Clips(frozen / "outputs", frozen / "pipeline_frozen.json", frozen / "tables_frozen.json")
    settings = json.loads((g5 / "results/chosen_settings.json").read_text())["settings"]
    rows = clips.clips(("old_test", "new_test", "old_negative", "new_negative"))
    if args.only:
        rows = [r for r in rows if r["clip"] in args.only]
    sources = {"old": args.old_clips, "new": g5 / "new_clips"}
    results, frame_counts = [], []
    for row in rows:
        path = sources["old" if row["set"].startswith("old") else "new"] / row["clip"]
        saved = clip_frames(row, path, clips.outputs / row["outputs"], check, ref, pipeline, co, args.cache)
        frame_counts.append({"clip": row["clip"], "set": row["set"], "frames": len(saved["passed"]),
                             "gate": int(saved["passed"].sum()), "snake_check": int((saved["p_snake"] >= SNAKE_CUT).sum()),
                             "classified_here": int(saved["added"].sum())})
        print(frame_counts[-1], flush=True)
        for arm, (gate, overrides) in ARMS.items():
            frames = as_frames(saved, gate, clips, le)
            for latency in LATENCIES:
                r = le.run_clip(clips, row, latency, settings | overrides, items_times=le.sequence(frames, latency))
                results.append({"arm": arm, **r})
    OUT.mkdir(exist_ok=True)
    table = pd.DataFrame(results)
    table.to_csv(OUT / "clips.csv", index=False)
    pd.DataFrame(frame_counts).to_csv(OUT / "frames.csv", index=False)

    instrument = {}
    mine = table[table.arm == "frozen"].set_index(["clip", "latency_s"])
    for name in ("negatives", "new_test_scores", "old_test_second_look"):
        theirs = pd.read_csv(frozen / f"results/{name}.csv").set_index(["clip", "latency_s"])
        both = theirs.index.intersection(mine.index)
        instrument[name] = {"rows": len(both), "mismatches": int(sum(
            (mine.loc[both, c].astype(str) != theirs.loc[both, c].astype(str)).sum() for c in INSTRUMENT_COLUMNS))}
    summary = {"instrument_frozen_reproduced": instrument, "arms": {}}
    for arm in ARMS:
        a = table[table.arm == arm]
        neg, pos = a[a.species.isna()], a[a.species.notna()]
        summary["arms"][arm] = {
            "no_snake_clip_runs": len(neg), "no_snake_ever_dangerous": int(neg.ever_dangerous.sum()),
            "no_snake_ever_locked": int((neg.locked_frames > 0).sum()),
            "snake_clip_runs": len(pos), "snake_answered": int(pos.answered.sum()),
            "snake_g5_over_1_change": int((pos.changes_after_first_answer > 1).sum()),
            "snake_final_right": int(pos.final_right.fillna(False).astype(bool).sum()),
            "snake_median_first_answer_s": float(pos.first_answer_s.median())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
