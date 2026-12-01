# M6 detector: find every snake when a photo holds two or more

Run on 1 Dec 2026 (n320, n640); M4 stays. The retrained detectors find both snakes in 128 and 139 of 300 pairs (M4 90) but add second boxes on 17 and 18 of 1,000 one-snake photos and 9 and 5 of 600 non-snakes, failing the mark set before the run; a second-box score cut fitted on half the sets leaves fewer pairs than M4 on the other half (`second_box_cut.json`). Run summaries: `summary_n320.json`, `summary_n640.json`. The M4 detector (YOLO26n, 320 px) merges two snakes side by side into one low-scoring box.
With the app's halves pass (PR #44) both snakes are found in 90 of 300 validation pairs. This retrain adds
synthetic multi-snake photos to the M4 recipe and trains at 640 px, with 320 px as the comparison.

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

Only the photos and the input size change, so a difference in the scores comes from them.

**Composites** (`make_composites.py`). Each holds 2-3 snakes: 1-2 cutouts pasted onto a training photo of one snake,
or 2-3 onto a non-snake training photo (half each). A cutout is a snake cut out with its SAM mask (the masks the
U-Net was trained on; unflagged, one snake, at least 3% of the photo), scaled to 20-55% of the photo's long side
(never enlarged more than 1.5x), turned up to 45 degrees either way and flipped as the recipe flips. Half are
centred inside a snake already there, so snakes touch and cross: the case the 320 px detector merges. A cutout may
hide at most 30% of another snake, and no two boxes may overlap so much that the app's box rule (NMS 0.5,
containment 0.6) would drop one, since the app could never show both. Each snake's label is the box of the part of its
mask that still shows. The cut edge is feathered (as `data.swap_scenery` does) so a pasted edge is a weaker cue.

**Why 4,000.** Real photos with 2+ snakes are 565 of the 13,501 (4%). 4,000 composites make them 26% of the snake
photos while single-snake photos stay the large majority, because one-snake recall and phantom boxes must not get
worse. It adds 27% to training time. If the first run moves the pair count, 2,000 and 8,000 tell whether more helps.

**Who may be pasted.** Snakes come only from the training split, and never from a calibration photographer (the
7,999 photos M5 keeps out of training, `data.calibration_set`) or from anyone with a photo outside the training
split (validation, test, test_extra, unknown_pool). The kernel checks every composite's sources against that rule.

## What is scored (validation only)

`score_detector.py` scores a `detector.onnx` with `results/m6/multi_snake/split_pass.py`, the measurement behind the
PR #44 numbers, on frozen sets in `val_sets.json` (paths and SHA-1 of every photo, checked before scoring):

- **300 two-snake pairs**: two validation photos joined side by side (150) or stacked (150); a snake counts as found
  when a box has IoU >= 0.3 with that photo's own box. The pairs and their true boxes are the ones the M5 run drew
  with the M4 detector, so the numbers compare.
- **1,000 one-snake validation photos** (seed 42): photos with 2+ boxes (phantom snakes) and with none (missed).
- **600 validation non-snakes**: photos with 2+ boxes and with any box.
- Each under the base box rule and the app's rule with the halves pass.
- **Negative control**: each pair's boxes matched against the next pair's true boxes. It must find both snakes in
  at most 5% of pairs, or the run stops: a pass would mean the instrument credits boxes that are not there.

Rescoring the M4 detector with this code reproduces every count of the M5 record (`m4_baseline.json`):

| M4, 320 px | base rule | app rule (halves pass) |
|---|---|---|
| Pairs with both snakes found | 42 of 300 | 90 of 300 |
| One-snake photos with 2+ boxes | 1 of 1,000 | 1 of 1,000 |
| One-snake photos with no box | 77 of 1,000 | 77 of 1,000 |
| Non-snakes with 2+ boxes | 0 of 600 | 0 of 600 |
| Control: pairs "found" against the wrong boxes | 0 of 300 | 0 of 300 |

The export is M4's (`m4-final/for-jayesh/export_onnx.py`): opset 17, fp32, fixed input, output (1, 5, anchors),
no NMS in the graph. Exporting the M4 weights with `train_detector.export_onnx` gives the app's `detector.onnx`
outputs exactly (largest difference 0.0 over 20 validation photos).

## Running it

```
python results/m6/detector/kernel/make_kernels.py --out <folder outside the repo>
kaggle kernels push -p <folder>/sg-m6-detector-n640     # and sg-m6-detector-n320; s640 only if wanted
```

The kernels run on Vikas's account (`vikas25s`), private, T4, internet on (packages and start weights). They need
read access to `puneetbajajiitm/serpentguard-indian-snakes-clean`, `serpentguard-sam-masks` and
`serpentguard-m3-subset`, and to `vikas25s/sg-m5-g4-train` (the non-snake photos). Outputs: `summary.json` (M6
against M4), `score.json`, `detector.pt`, `detector.onnx`, `composites.csv` and `composites_sheet.jpg`.

## Cost

GPU time, from the M4 run (1,148 s for 15,001 photos x 20 epochs at 320 px on a T4):

| Variant | Training | With composites, export, scoring | |
|---|---|---|---|
| `n320` | 1,148 s x 19,001 / 15,001 = about 24 min | about 35 min | the comparison |
| `n640` | 4x the pixels: 3-4x the 320 px time, 73-97 min | about 1.5-2 h | the candidate |
| `s640` | about 3x the compute of YOLO26n (as YOLO11s is to YOLO11n; not checked for YOLO26): 4-5.5 h | about 5-6 h | optional |

`n640` and `n320` together: about 2-2.5 GPU hours. The 640 px range is an estimate (the 320 px run may have been
limited by the 4 CPUs feeding the GPU, so 640 px may cost less than 4x); nothing was timed on a GPU here.

**On the phone**, the live box takes 50 ms at 320 px today. A 640 px detector has 4x the pixels and is
**unmeasured**; up to about 4x (200 ms) per run is possible, and the halves pass runs the detector three times when
the top box is unsure. If 640 px finds pairs on its own, the halves pass could go. The app reads one `input_size`
(320) for every model, so a 640 px detector also needs its own input size in `pipeline.json` and the Dart code.
