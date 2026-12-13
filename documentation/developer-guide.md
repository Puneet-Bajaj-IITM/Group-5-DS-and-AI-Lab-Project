# SerpentGuard developer guide

This guide is for someone who wants to rebuild, test or change SerpentGuard. Commands run from the repo root unless a
step says otherwise. For what the app does, read [user-guide.md](user-guide.md). For the results, read
[../results/README.md](../results/README.md).

## 1. What is in the repo

| Folder or file | What it holds |
|---|---|
| `app/` | The Flutter phone app, its tests (`test/`, `integration_test/`) and its build tools (`tool/`) |
| `deploy/space/` | The Hugging Face Space (Gradio web demo) |
| `src/serpentguard/` | The Python package the notebooks, scripts and tests share (data, front end, training, decision rules, video lock, voting API) |
| `notebooks/` | The notebook chain, 01 to 29, from raw download to M5 fine-tuning; see `notebooks/README.md` |
| `results/` | Result files and the scripts that made them: `m3/`, `m4/`, `m4-final/`, `m5/`, `m6/`; start at `results/README.md` |
| `scripts/` | CPU scripts for measurements and checks; see `scripts/README.md` |
| `tests/` | The Python tests (pytest) |
| `data/` | Class table and processing reports. Images are on Kaggle, never in git |
| `documentation/` | Milestone reports and slides, one folder per milestone, plus this guide and the user guide |
| `assets/` | Logo images and videos used in the reports and slides |
| `requirements-m3.txt`, `requirements-retrieval.txt`, `requirements-voting.txt` | Pinned Python packages |

## 2. Setup

### Python

The laptop notebooks and `scripts/` ran on Python 3.12 with `requirements-m3.txt` (it keeps its Milestone 3 name;
it pins torch, timm, ultralytics, onnx, onnxruntime and pytest).

```bash
uv venv --python 3.12
uv pip install -r requirements-m3.txt
uv pip install -r requirements-voting.txt      # only for the community voting backend and its tests
uv pip install -r requirements-retrieval.txt   # only for the retrieval experiments
```

The Space has its own `deploy/space/requirements.txt` (section 6).

### Flutter app

`app/pubspec.yaml` asks for Dart `^3.13.2`. `app/pubspec.lock` records `flutter: ">=3.47.0"`. Android builds need
Android SDK platform 37 (`platforms;android-37.0`), because `permission_handler` requires it (`app/README.md`).

### Kaggle (training only)

Training ran on Kaggle (T4 GPUs). The photos, masks, weights and run outputs are **private** Kaggle datasets, mostly
owned by `puneetbajajiitm`; some M5 and M6 kernels ran on `vikas25s`. Ask the team to add your Kaggle username.
Each notebook's first cell, and each kernel's README, says which datasets to attach. The Kaggle runs use the Kaggle
image's packages and record them in each run's `versions.json`.

### The work folder outside git

Weights and ONNX files are not in git (`*.pt` and `*.onnx` are ignored). Several build scripts read them from the
folder that holds the repo (the "work folder"): `m4-final/for-jayesh/models/` (M4 detector and segmenter),
`m5-results/` (frozen M5 outputs) and `results/m5/g3/out_kd/`, `results/m5/g4/runs/` inside the repo. Without these
folders the model build scripts stop at their hash checks.

## 3. Models

The app and the Space run the frozen M5 pipeline with the M6 decision thresholds. Every ONNX file is pinned by
SHA-256 (`app/assets/model/pipeline.json` `model_sha256`; `results/m5/test/FREEZE.md` section 2). The app refuses
a file whose hash differs.

| Model | What it is | Trained by | ONNX exported by | In the app (`app/assets/models/`) | In the Space (`deploy/space/models/`) |
|---|---|---|---|---|---|
| Classifier | M5_KD: MobileViT-S fine-tuned on the M4 front end's crops with distillation, 184 species plus genus, family and WHO heads | `notebooks/28_m5_finetune.ipynb` with `VARIANT = "kd"` (notebook written by `results/m5/g3/kaggle/build_nb28.py`; setting chosen in notebook 29) | `results/m5/g3/g3_app_new.py` (`--run out_kd/M5_KD --name KD`) writes `results/m5/g3/app_models_KD/classifier.onnx` | `classifier.onnx`, fp32, 20,826,597 bytes | `classifier.onnx` |
| Detector | M4 YOLO26n, 320 px; used for the crop and the boxes | `notebooks/20_no_snake_gate.ipynb` (Kaggle output `puneetbajajiitm/sg-m4-gate`, see `results/m4/artifacts.md`) | not checked: the export lives in the M4 bundle `m4-final/for-jayesh/models/`, outside git | `detector.onnx`, 9,680,263 bytes | `detector.onnx` |
| Segmenter | M4 U-Net; its mask gives the crop | `notebooks/20_no_snake_gate.ipynb` (same Kaggle output) | not checked, as for the detector | `segmenter.onnx`, 26,498,348 bytes | `segmenter.onnx` |
| Snake check | `distil_oi`: EfficientNet-B0, three classes (snake, lookalike, other), distilled from BioCLIP | `results/m5/g4/scripts/kernel/make_kernels.py` and `train_g4.py` (Kaggle kernels) | `results/m5/g4/scripts/export_onnx.py --run <run folder>` writes `snake_check.onnx` (fp32) and `snake_check_fp16.onnx` | `snake_check_fp16.onnx`, 8,064,356 bytes | `snake_check.onnx` (fp32), 16,024,818 bytes |
| AniDex encoders | BioCLIP 2 and a general CLIP image encoder, zero-shot, int8; not part of the snake verdict | not trained | `python tool/anidex/build_anidex.py`, from `app/` (see `app/assets/anidex/README.md`) | `app/assets/anidex/anidex_encoder.onnx`, `anidex_breed_encoder.onnx` | not used |

M6 retrained the detector (`results/m6/detector/`) and the snake check (`results/m6/snake_check/`). Neither was
kept, so the M4 detector and `distil_oi` stay. Their READMEs give the kernels and the reasons.

### Putting the models into the app

```bash
python app/tool/m5/build_assets.py      # copies the four ONNX files, writes SHA256SUMS, pipeline.json and tables.json
python app/tool/m6/set_thresholds.py    # then writes the M6 thresholds into pipeline.json
```

Order matters. `build_assets.py` checks every source against its `FREEZE.md` hash and rewrites
`assets/model/pipeline.json` with the M5 strict thresholds (`app/tool/m5/refit_strict.json`). `set_thresholds.py`
then replaces `decision.thresholds` with `results/m6/thresholds/m6_thresholds.json`. It refuses if that file was
fitted for another snake-check cutoff or prior tau. The committed `pipeline.json` already holds the M6 thresholds,
so a fresh clone only needs the ONNX files copied in.

Without the ONNX files the app still builds and runs, but every result is marked as a demo.

### Chat model and knowledge pack

Gemma 4 E2B (`gemma-4-E2B-it.litertlm`) is not in git or the APK. It is 2,588,147,712 bytes, about 2.6 GB, with
SHA-256 `181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c`. Download it from the chat screen,
or copy an existing file to a connected phone:

```bash
adb push gemma-4-E2B-it.litertlm /sdcard/Android/data/in.serpentguard.serpentguard/files/models/gemma-4-E2B-it.litertlm
```

The download URL is set in `app/lib/chat/model_manager.dart`. The in-app download can resume and is checked by
SHA-256. Without the model, chat returns quoted source extracts. `flutter_gemma` 0.13.6 runs the model using
LiteRT-LM, on the GPU with a remembered CPU fallback. The model loads and warms up when chat opens. Unused plugin
libraries are excluded through `packaging.jniLibs.excludes` in `app/android/app/build.gradle.kts`.

- Safety check is saved in SharedPreferences as `chat.safety_check` and is off by default. Off, answers stream without
  checking; on, the completed answer is checked for citations, unsafe advice, doses and support from sources, then
  repaired or replaced with extracts before display (`app/lib/chat/chat_engine.dart`, `app/lib/chat/pipeline.dart`).
- The optional online photo check is saved as `check.online` and is off by default. `app/lib/services/online_check.dart`
  uploads the photo to the project's Hugging Face Space and has a 10-second timeout; failure uses the on-device result.
- `app/lib/chat/markdown_lite.dart` parses the small Markdown subset used to render answers, including headings, lists,
  emphasis, code and source markers. `app/lib/models/last_capture.dart` stores the latest snake result and supplies its
  identification as chat context; a no-snake result is not a capture.
- The app no longer calls `src/serpentguard/chat_api.py`; it remains available for laptop use. `scripts/eval_rag.py`
  evaluates the Python chat pipeline directly.

The app bundles `app/assets/chat/knowledge.json` (2.17 MB, 1,098 passages from guidelines and species pages).
The Dart search ports the BM25 keyword search in `src/serpentguard/rag/`. To rebuild from a clean clone, install
`requirements-rag.txt` and Poppler's `pdftotext` on PATH. The build fetches source documents over the network and
writes the git-ignored `data/rag/build/`; the default embedder also downloads its model if needed. From the repo root:

```bash
python -m pip install -r requirements-rag.txt
PYTHONPATH=src python scripts/build_rag_index.py --fetch
python scripts/export_chat_pack.py
python scripts/make_chat_goldens.py
python scripts/export_chat_pack.py --check
python scripts/make_chat_goldens.py --check
```

The export and golden scripts read `data/rag/build/chunks.jsonl`, `data/rag/build/index_meta.json` and the reviewed
files in `data/rag/`. The `--check` commands compare the committed files with fresh output. `requirements-chat.txt`
contains the Python chat API dependencies; the full index build needs `requirements-rag.txt`.

### Rebuilding the thresholds

| Step | Script | Input |
|---|---|---|
| M5 frozen refit | `results/m5/g3/refit_new.py` | calibration outputs |
| M5 strict refit (0.97 bound, app only) | `app/tool/m5/refit_strict.py` | `refit_new.json` |
| M6 refit behind the snake check | `results/m6/safety/refit_snake_check.py --m5-data <m5-results>` | `g3/out_kd`, `g4/runs` |
| M6 unknown-cut sweep | `results/m6/unknown/unknown_sweep.py --m5-data <m5-results>` | calibration and validation outputs |
| M6 thresholds file | `results/m6/thresholds/make_m6_thresholds.py --m5-data <m5-results>` | the two above |
| Into the app | `app/tool/m6/set_thresholds.py` | `m6_thresholds.json` |

None of these read a test photo. Don't rescore the locked test; it was scored once (`results/m5/test/FREEZE.md`).

### Other app assets

| Asset | Rebuild with |
|---|---|
| `app/assets/species.json` | `python3 tool/build_species_asset.py`, from `app/`, after any change to the class list or danger table |
| `app/assets/contact_directory.json` | `app/tool/build_contact_directory.py` (arguments not checked) |
| `app/assets/anidex/` | `python tool/anidex/build_anidex.py`, from `app/` |

## 4. Building the app

The photo pixel code in `app/android/app/src/main/cpp/sg_pixels.c` is built with CMake and the Android NDK.
Install both through Android Studio's SDK Manager; the CMake minimum is 3.18 (`app/android/app/src/main/cpp/CMakeLists.txt`). The build uses the NDK version selected by Flutter,
`ndkVersion = flutter.ndkVersion` in `app/android/app/build.gradle.kts`. Dart calls the native code through
`app/lib/inference/native_pixels.dart` and remains the fallback.

```bash
cd app
flutter pub get
flutter test
flutter run                 # with an Android phone or emulator connected
flutter build apk           # release APK
```

`flutter build apk` was not run for this guide (not checked). Release builds shrink code with R8.
`app/android/app/proguard-rules.pro` keeps the whole `ai.onnxruntime` package; without it the release APK crashes the
first time a model runs. Keep that file when you change the Android build. `app/android/app/build.gradle.kts` loads it.

Bluetooth alerts need two real Android phones. On one phone, use Alerts → Simulate an alert from another phone.

## 5. Parity between the app and the Python reference

There is no single `check_parity` script. Parity is checked in layers. The Python reference is
`app/tool/m5/reference_m5.py`, built on `results/m4-final/for-jayesh/reference_pipeline.py`.

| Check | What it compares | How to run |
|---|---|---|
| Golden decisions | 200 validation rows of M5_KD's saved outputs through the Dart decision rules against Python | `flutter test test/golden_decisions_test.dart` (part of `flutter test`) |
| Golden photo inputs | the app's image steps on the golden photos | `flutter test test/golden_photo_inputs_test.dart` |
| Pixel checks against cv2 | each image step against OpenCV | `python tool/make_cv_fixtures.py <model bundle> <golden photo folder> <out folder>`, then `SG_CV_FIXTURES=<out folder> flutter test test/image_ops_test.dart` (skipped without the variable) |
| Video lock | the Dart lock against Python per-frame outputs of dev clips | `flutter test test/video_lock_parity_test.dart` |
| Whole path on a device | 5 demo photos and 10 validation non-snakes, end to end | `python3 tool/golden_defines.py > build/golden_defines.json`, then `flutter test integration_test/golden_photos_test.dart -d <device> --dart-define-from-file=build/golden_defines.json` |
| Live-camera lanes | the two live lanes against `flutter_onnxruntime`, with timings | `flutter test integration_test/live_lanes_test.dart -d <device>` |
| Snake check ONNX | PyTorch on Kaggle against the fp16 ONNX through the app's input path | `python -I results/m5/g4/scripts/parity.py --run <runs/variant>` |
| Space against reference | the Space engine against the reference pipeline and `decide.py` | `python -m pytest tests/test_space.py` (section 6) |

The golden files are in `app/test/golden/`. Regenerate them with
`python app/tool/m5/make_golden_m5.py --photos <folder with <photo_id>.jpg>` only when the pipeline changes on purpose.

## 6. The web demo (`deploy/space/`)

A Gradio app that runs the phone app's photo path (snake check, U-Net crop, classifier with mirror and prior,
decision rules) on CPU. Gradio is pinned at 6.32.0 in the README front matter; the other packages are in
`deploy/space/requirements.txt`.

### Run locally

```bash
python deploy/space/fetch_models.py --work <folder holding m5-results>   # or --url <folder URL>
uv pip install gradio==6.32.0 -r deploy/space/requirements.txt
python deploy/space/app.py                                               # http://127.0.0.1:7860
python -m pytest tests/test_space.py
```

`fetch_models.py` places the four ONNX files in `deploy/space/models/` and checks size and SHA-256. The app checks
them again at start-up and refuses a wrong file.

### Vendored files

`deploy/space/vendor/` and the JSON files in `deploy/space/models/` are copies. Never edit them by hand. After a
change to the reference code, the thresholds or the species list:

```bash
python deploy/space/sync.py            # copies from the sources (default work folder: the repo's parent)
python deploy/space/sync.py --check    # compares only; exits 1 on a difference
```

### Deploy

From `deploy/space/README.md`:

1. Create a Gradio Space (CPU basic) under the team's Hugging Face account.
2. Clone it, copy the contents of `deploy/space/` into it, and add the four ONNX files to its `models/` folder.
3. Push.
4. Open the Space, try every preset and one upload, and check the verdicts against `tests/test_space.py`.

To keep the models in a separate Hugging Face model repo, set the Space variable `SERPENTGUARD_MODELS_URL` to
`https://huggingface.co/<owner>/<repo>/resolve/main`; the app fetches and checks them at start-up.

The live Space is `huggingface.co/spaces/Puneet-Bajaj-IITM/SerpentGuard`. The M6 report says it runs on the ZeroGPU
free tier and fetches its models from the repository's `m6-space-models` release. That release was not checked here.

## 7. Running the tests

### Python

```bash
PYTHONPATH=src python -m pytest tests
```

| Test file | Covers |
|---|---|
| `tests/test_space.py` | the Space engine; needs the ONNX files, and its parity tests need `m5-results` and `m4-final` next to the repo |
| `tests/test_video_lock.py` | the video lock |
| `tests/test_composites.py` | the M6 detector's synthetic multi-snake photos |
| `tests/test_distillation.py` | distillation loss and config |
| `tests/test_retrieval.py` | rank fusion and the localized first-aid card packs |
| `tests/test_read_labels.py` | reading the labellers' files into detector training rows |
| `tests/test_expert_audit.py` | `scripts/prepare_expert_audit.py` |
| `tests/test_voting_training.py` | the voting API and its training export; needs `requirements-voting.txt` |

Run pytest with `python -m pytest` from the repo root, so `tests/test_expert_audit.py` can import `scripts`.

`results/m5/test/kernel/test_kernel.py` belongs to the frozen test kernel; it is kept byte for byte and is not part
of the normal run. Which tests skip without the work folder was not checked.

### Flutter

```bash
cd app
flutter test                                                     # unit and widget tests, golden decisions
SERPENTGUARD_PYTHON="$PWD/../.venv/bin/python" flutter test      # also runs the real voting backend test
flutter test integration_test/<file>.dart -d <device>            # on a phone or emulator
```

The voting backend test is skipped unless `SERPENTGUARD_PYTHON` points at a Python with `requirements-voting.txt`.

Chat tests include `test/chat_golden_test.dart`, which compares the Dart port with the Python outputs in
`test/fixtures/chat_golden.json`, and the other `test/chat*_test.dart` files. On 13 December 2026, `flutter test`
had 254 passed and 3 skipped, and `flutter analyze` was clean. `app/tool/chat/phone_chat_timing.py` reads the
`SG_CHAT_TIMING` log line for each answer and records phone timings. From the repo root, run
`python app/tool/chat/phone_chat_timing.py --serial <device>` with the app on a connected Android phone; the script
accepts `--questions`, `--out`, `--label` and `--timeout` as well.

For the native photo checks, from `app/` on a connected Android device:

```bash
flutter test integration_test/native_exact_test.dart -d <device>
flutter test integration_test/photo_timing_test.dart -d <device>
```

The first compares native bytes with Dart on random images and app photos, at 1, 3 and 4 threads. Its header gives
the extra steps for golden photos. The second records whole-path time and peak memory; its header notes that
integration tests use a debug test build. To run the before and after benchmark from `app/` in PowerShell:

```powershell
powershell -File tool/m6/run_phone_benchmarks.ps1 -Device <device>
```

Use a charged, cool phone with battery saver off. The script downloads and pushes golden photos, runs the timing and
latency tests, and writes results under `results/m6/latency/`. Add `-NoSpace` to skip the Space or `-Rounds N` to
change the number of runs. It also pushes the Space preset photos to the phone.

### Milestone checks without a GPU

```bash
python results/m5/check_numbers.py                                       # M5 report numbers against their sources
cd results/m5/test && grep -v '^#' FREEZE_scripts.sha256 | shasum -a 256 -c   # test scoring code is the frozen code
```
