# M6 detector: find every snake when a photo holds two or more

**Negative result.** We asked whether retraining the detector with synthetic multi-snake photos, at 640 px and 320 px, would find both snakes when a photo holds two. It finds more pairs but adds phantom second boxes, so M4 stays. Run on 1 Dec 2026 (`n320`, `n640`; summaries in `summary_n320.json` and `summary_n640.json`).

- The retrained detectors find both snakes in 128 and 139 of 300 validation pairs. M4 finds both snakes in 90 of 300 with the app's halves pass (PR #44).
- They also add second boxes on 17 and 18 of 1,000 one-snake photos and on 9 and 5 of 600 non-snakes. That failed the mark set before the run.
- A second-box score cut fitted on half of the sets leaves fewer pairs than M4 on the other half (`second_box_cut.json`).

The M4 detector (YOLO26n, 320 px) merges two snakes side by side into one low-scoring box. This retrain adds synthetic multi-snake photos to the M4 recipe and trains at 640 px, with 320 px as the comparison.

## Recipe

| | M4 (`results/m4/gate/m4_detector_run.json`) | M6 |
|---|---|---|
| Model, start weights | YOLO26n from `yolo26n.pt` | the same (`n640`, `n320`); YOLO26s as an optional `s640` |
| Input size | 320 px | 640 px (`n640`), 320 px (`n320`) |
| Snake photos | 13,501 experiment-subset training photos with Grounding DINO boxes | the same 13,501 |
| Non-snake backgrounds | 1,500 of notebook 19's 1,799 training photos (seed 42) | the same 1,500 (checked: same draw) |
| Composites | none | 4,000 from `make_composites.py` |
| Photos in all | 15,001 | 19,001 |
| Settings | `front_end.DET` (20 epochs, batch 32, seed 42), `front_end.YOLO_ARGS` (mosaic off) | unchanged |

Only the photos and the input size change, so any difference in the scores comes from those two.

**Composites** (`make_composites.py`). Each composite holds 2-3 snakes. Half are 1-2 cutouts pasted onto a training photo of one snake, and half are 2-3 cutouts pasted onto a non-snake training photo. A cutout is a snake cut out with its SAM mask (the masks the U-Net was trained on; unflagged, one snake, at least 3% of the photo). We scale it to 20-55% of the photo's long side (never enlarged more than 1.5x), turn it up to 45 degrees either way and flip it as the recipe flips.

In composites built on a snake photo, half of the cutouts are centred inside the snake already there, so snakes touch and cross. This is the case the 320 px detector merges. A cutout may hide at most 30% of another snake. No two boxes may overlap so much that the app's box rule (NMS 0.5, containment 0.6) would drop one, because the app could never show both. Each snake's label is the box of the part of its mask that still shows. The cut edge is feathered (as `data.swap_scenery` does), so a pasted edge is a weaker cue.

**Why 4,000.** Real photos with 2+ snakes are only 565 of the 13,501 (4%). With 4,000 composites they become 26% of the snake photos, and single-snake photos still stay the large majority. We need that, because one-snake recall and phantom boxes must not get worse. The composites add 27% to training time. If the first run moves the pair count, runs with 2,000 and 8,000 would show whether more helps.

**Who may be pasted.** Snakes come only from the training split. They never come from a calibration photographer (the 7,999 photos M5 keeps out of training, `data.calibration_set`) or from anyone with a photo outside the training split (validation, test, test_extra, unknown_pool). The kernel checks every composite's sources against this rule.

## What is scored (validation only)

`score_detector.py` scores a `detector.onnx` with `results/m6/multi_snake/split_pass.py`, the measurement behind the PR #44 numbers. It uses the frozen sets in `val_sets.json` (paths and SHA-1 of every photo, checked before scoring):

- **300 two-snake pairs**: two validation photos joined side by side (150) or stacked (150). A snake counts as found when a box has IoU >= 0.3 with that photo's own box. The pairs and their true boxes are the ones the M5 run drew with the M4 detector, so the numbers compare.
- **1,000 one-snake validation photos** (seed 42): photos with 2+ boxes (phantom snakes) and with none (missed).
- **600 validation non-snakes**: photos with 2+ boxes and with any box.
- Each under the base box rule and the app's rule with the halves pass.
- **Negative control**: each pair's boxes matched against the next pair's true boxes. It must find both snakes in at most 5% of pairs, or the run stops. A pass would mean the instrument credits boxes that are not there.

Rescoring the M4 detector with this code reproduces every count in the M5 record (`m4_baseline.json`):

| M4, 320 px | base rule | app rule (halves pass) |
|---|---|---|
| Pairs with both snakes found | 42 of 300 | 90 of 300 |
| One-snake photos with 2+ boxes | 1 of 1,000 | 1 of 1,000 |
| One-snake photos with no box | 77 of 1,000 | 77 of 1,000 |
| Non-snakes with 2+ boxes | 0 of 600 | 0 of 600 |
| Control: pairs "found" against the wrong boxes | 0 of 300 | 0 of 300 |

The export is M4's (`m4-final/for-jayesh/export_onnx.py`): opset 17, fp32, fixed input, output (1, 5, anchors), no NMS in the graph. Exporting the M4 weights with `train_detector.export_onnx` reproduces the outputs of the app's `detector.onnx` exactly (largest difference 0.0 over 20 validation photos).

## Running it

```
python results/m6/detector/kernel/make_kernels.py --out <folder outside the repo>
kaggle kernels push -p <folder>/sg-m6-detector-n640     # and sg-m6-detector-n320; s640 only if wanted
```

The kernels run on Vikas's account (`vikas25s`), private, on a T4, with internet on (for packages and start weights). They need read access to `puneetbajajiitm/serpentguard-indian-snakes-clean`, `serpentguard-sam-masks` and `serpentguard-m3-subset`, and to `vikas25s/sg-m5-g4-train` (the non-snake photos). Outputs: `summary.json` (M6 against M4), `score.json`, `detector.pt`, `detector.onnx`, `composites.csv` and `composites_sheet.jpg`.

## Cost

GPU time is estimated from the M4 run (1,148 s for 15,001 photos x 20 epochs at 320 px on a T4):

| Variant | Training | With composites, export, scoring | |
|---|---|---|---|
| `n320` | 1,148 s x 19,001 / 15,001 = about 24 min | about 35 min | the comparison |
| `n640` | 4x the pixels: 3-4x the 320 px time, 73-97 min | about 1.5-2 h | the candidate |
| `s640` | about 3x the compute of YOLO26n (as YOLO11s is to YOLO11n; not checked for YOLO26): 4-5.5 h | about 5-6 h | optional |

`n640` and `n320` together: about 2-2.5 GPU hours. The 640 px range is an estimate. The 320 px run may have been limited by the 4 CPUs feeding the GPU, so 640 px may cost less than 4x. Nothing was timed on a GPU here.

**On the phone**, the live box takes 50 ms at 320 px today. A 640 px detector has 4x the pixels, and its phone time is **unmeasured**. Up to about 4x (200 ms) per run is possible, and the halves pass runs the detector three times when the top box is unsure. If 640 px found pairs on its own, the halves pass could go. The app reads one `input_size` (320) for every model, so a 640 px detector would also need its own input size in `pipeline.json` and the Dart code.

**Next move.** Keep the M4 detector and the halves pass. To rerun, use the two commands above.

## v2: junk backgrounds and 8,000 composites (pushed 1 Dec 2026, mark fixed before any result)

**Why.** On real multi-snake photos v1 still mostly gives one box. We scored every detector on 55 Open Images photos
with 2 to 5 human-boxed snakes (140 snakes) and 500 one-snake Open Images photos, matching boxes to snakes one to one
(`score_real.py`, photo IDs in `real_multi_ids.txt`; the photos stay outside git). M4 boxes every snake in 1 of the
55 photos (46 of 140 snakes), n640 in 6 (58 snakes). Keeping every box the detector outputs, with no NMS or
containment rule, still gives at most 54 (M4) and 74 (n640) of 140, so the app's box rule is not what loses them. Two
checks on extra boxes (snake check on the crop, U-Net mask cover) did not remove v1's phantoms without removing real
second snakes (`verify_boxes.py`).

**What changes.** Only the photos (`train_detector.py`, V2): every `negatives_v3` and `openimages_v3` photo from the
M6 snake check (water and ground scenes, patterns, screens, lizards, slugs) added as backgrounds, and 8,000 composites
in place of 4,000. Two variants: `n640v2` (YOLO26n) and `s640v2` (YOLO26s), both at 640 px.

**Pass mark.** All of these, with the app's box rule:
- real photos (`score_real.py`): more snakes boxed than n640's 58 of 140;
- real one-snake photos with 2+ boxes: at most 5 of 500;
- validation one-snake photos with 2+ boxes: at most 3 of 1,000; validation non-snakes with 2+ boxes: at most 1 of 600;
- both negative controls at or under 5%.
The detector that passes with the most real snakes boxed goes to the app. The real photos are only scored, never fitted.

**Result (1 Dec 2026): both fail; M4 stays.** Validation with the app's rule: pairs with both snakes found n640v2 172
and s640v2 142 of 300 (v1 n640 139), one-snake photos with 2+ boxes 22 and 23 of 1,000 (mark 3), non-snakes with 2+
boxes 2 and 2 of 600 (mark 1). Real photos (`score_real.json`): snakes boxed 57 and 55 of 140 (mark: more than 58),
every snake boxed in 6 and 4 of 55 photos, one-snake photos with 2+ boxes 12 and 8 of 500 (mark 5). Controls 0.
The junk backgrounds did not remove the extra boxes, and more composites raised the stitched pairs without moving
real multi-snake photos at all: what synthetic pairs teach does not carry over to real groups of snakes. Training
took 74 min (n640v2) and 120 min (s640v2) on a T4 (`summary_n640v2.json`, `summary_s640v2.json`).

## v3: hand-boxed real multi-snake photos (recipe and mark fixed 1 Dec 2026, before any label came back)

**Why.** v2 says the gap is in the training photos: we have almost no real photo with several snakes boxed one by
one (Grounding DINO's two-box photos are a snake plus its own head), and pasted pairs do not stand in for them. So
we box real ones. The four of us label about 1,600 CC-licensed iNaturalist photos whose description mentions a group
(mating, two snakes, hatchlings); about 1 in 5 shows two or more. Packs, labeller and guide: `labelling/`.

**What changes.** One thing against `n640v2` (`train_detector.py`, V3): the photos marked done, read by
`labelling/read_labels.py` (clipped, slivers and repeat boxes dropped, at least 2 boxes each), each repeated 4 times
(REAL_REPEATS), so about 300 photos weigh about 1,200 among some 23,000. Variant `n640v3`, YOLO26n at 640 px, from the
Kaggle dataset `jayeshbansal497/sg-m6-real-multi` (`labelled.csv`, `images/`, `CREDITS.csv`). Before training we look at
`check_sheet.jpg` (16 photos with their boxes, every nested one first) and fix any wrong label by hand.

**Labels in (8 Dec).** Only packs 3 and 4 came back: 801 photos looked at, 82 marked done, 81 usable (176 snakes).
Of the 13 nested photos, 2 gave one coiled viper a second box on its own tail (428246234, 600300091); we dropped them,
leaving 79 photos and 172 snakes, about 316 photo-views, a quarter of what was planned. Vikas's Kaggle token stopped
working, and on Jayesh's account the run sat in the queue for over 40 minutes, so the run and its datasets moved
to Puneet's account; the non-snake copies match v2's inputs (18,769 +
3,186 = 21,955 non-snakes, as v2's log shows).

**Pass mark.** The same as v2, so the three versions compare directly:
- real photos (`score_real.py`): more snakes boxed than n640's 58 of 140;
- real one-snake photos with 2+ boxes: at most 5 of 500;
- validation one-snake photos with 2+ boxes: at most 3 of 1,000; validation non-snakes with 2+ boxes: at most 1 of 600;
- both negative controls at or under 5%.

The 55 real test photos are Open Images; none of the training photos come from there. They were already used to
judge v1 and v2, so they are no longer untouched, but nothing was fitted to them and v3 gets one run, not a sweep.
Passing the mark is not enough for the app: the 640 px detector must also fit the phone's time budget, which is
measured on a phone separately (above, "On the phone").

**Cost.** One T4 run on Puneet's Kaggle, about 75 min (n640v2 took 74 min; 1,200 more photo-views add about 5%). No
paid model calls.

**Laptop smoke (1 Dec).** `n640v3` with 11 photos boxed by the old model as stand-in labels: 60 detector photos
(16 + 11 x 4), label files match their pixel boxes, export (1, 5, 8400). Not a result.

**Result (8 Dec 2026): v3 fails; M4 stays.** Real photos (`score_real.json`): snakes boxed 61 of 140 (mark: more
than 58, met), every snake boxed in 8 of 55 photos, one-snake photos with 2+ boxes 14 of 500 (mark 5). Validation with
the app's rule: one-snake photos with 2+ boxes 19 of 1,000 (mark 3), non-snakes with 2+ boxes 3 of 600 (mark 1), pairs
with both snakes found 173 of 300 (n640v2 172). Controls 0. Rescoring M4, n640, n640v2 and s640v2 in the same run gave
their 1 Dec numbers exactly. Seed-to-seed spread is unmeasured, so +3 real snakes is a direction, not a proven gain;
the phantoms are v1's and v2's. Training 77 min, 96 min in all, on Puneet's T4 (`summary_n640v3.json`).
