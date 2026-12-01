---
title: SerpentGuard
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Is this snake dangerous? Photo check for Indian snakes.
---

# SerpentGuard: Hugging Face Space

This is the Milestone 6 web demo. It runs the phone app's photo path on the frozen M5 models, with the M6 decision thresholds, on the free CPU tier. The steps are the snake check, the U-Net crop, the classifier on the crop and on its mirror image with the training prior, and the decision rules. The page has a "How to use" tab (`how_to_use.md`) and a "Try it" tab with nine preset photos and an upload box.

| File | What it is |
|---|---|
| `app.py` | the page (Gradio); words the verdict as the phone app does |
| `engine.py` | inference, no UI; subclasses the vendored reference pipeline |
| `vendor/` | `reference_pipeline.py`, `reference_frozen.py`, `log_counts.npy`, copied by `sync.py` |
| `models/` | `pipeline.json`, `tables.json` (M5_KD prototypes), `m6_thresholds.json`, `species.json` (copied by `sync.py`) and the four ONNX files (`fetch_models.py`, not in git) |
| `examples/` | the preset photos, `examples.json` and `CREDITS.md` (made by `make_examples.py`) |
| `sync.py` | copies the vendored files from their sources; `--check` compares only |
| `fetch_models.py` | places the ONNX files and checks size and SHA-256 |

## The models

The models are not in git. The app checks every file at start-up and refuses to run on a wrong one.

| File | Bytes | SHA-256 | Source |
|---|---:|---|---|
| `classifier.onnx` | 20,826,597 | `fddf692861af4187cec1d1372d355a70fc4e497c2ea78203bcf60a5be6aa01d6` | M5_KD, `m5-results/test/g5/models_frozen` |
| `detector.onnx` | 9,680,263 | `1d2da244575a39c23ebab6ee2f4f04b1c672794031a56fab9d49dc5176f4f9ba` | M4 YOLO, same folder (FREEZE.md section 2) |
| `segmenter.onnx` | 26,498,348 | `da5d59baca34eda5993d837673449b99ccd178c98bbd6755a6b20bbea6f99269` | M4 U-Net, same folder (FREEZE.md section 2) |
| `snake_check.onnx` | 16,024,818 | `8d11ea7c265fa397ced36fb2d4908bd41bad8ebf1f50efe054ad23aad626da74` | distil_oi fp32, `m5-results/g4/runs/distil_oi` (FREEZE.md section 2) |

## Run it locally

```bash
python deploy/space/fetch_models.py --work <folder holding m5-results>   # or --url <folder URL>
pip install gradio==6.32.0 -r deploy/space/requirements.txt
python deploy/space/app.py                                               # http://127.0.0.1:7860
python -m pytest tests/test_space.py                                     # the checks, without the UI
```

## Deploy

1. Create a Gradio Space (CPU basic) under the team's Hugging Face account.
2. Clone it, copy the contents of `deploy/space/` into it, and add the four ONNX files to its `models/` folder. Hugging Face stores large files itself, so the files stay out of GitHub only.
3. Push. The front matter pins Gradio 6.32.0, the version we ran and tested the app with locally.
4. Open the Space, try every preset and one upload, and check the verdicts against `tests/test_space.py`.

To keep the models in a separate Hugging Face model repo instead, upload the four files there and set the Space variable `SERPENTGUARD_MODELS_URL` to `https://huggingface.co/<owner>/<repo>/resolve/main`. The app then fetches and checks them at start-up.

After any change to the reference code, the thresholds or the species list, run `python deploy/space/sync.py` and commit the copies. Never edit the files in `vendor/` or `models/` by hand.
