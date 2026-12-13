# M6 latency: on-device Dart, on-device native C, Hugging Face Space

Template. Run the command below on a charged phone, then paste the numbers from `summary.md` into the
tables here. Nothing in this file is a result until it is filled in.

## Phone state (fill in)

| item | value |
|---|---|
| phone, Android version, ABI | |
| battery level, charging, battery saver (must be off) | |
| temperature / cooled before the run | |
| network (Wi-Fi) | |
| app build (git commit, debug or profile) | |
| date | |

`phone_state.txt` in this folder is written by the runner (battery level and battery saver flag).

## How to run (one command)

From `app/` in PowerShell:

```
powershell -File tool/m6/run_phone_benchmarks.ps1 -Device SERIAL
```

Options: `-NoSpace` skips the Hugging Face Space, `-Rounds N` sets the runs per photo and path (default 10;
the stage-timing test uses N + 1 and drops the first as warm-up).

The runner downloads the golden photos on the computer (SHA-1 checked), pushes them and the Space's 9 preset
photos (`deploy/space/examples`) to the phone, runs `integration_test/photo_timing_test.dart` and
`integration_test/latency_benchmark_test.dart`, and writes into this folder:

| file | content |
|---|---|
| `stage_timings.csv` | per-stage time per round, native C against Dart, same run |
| `latency_runs.csv` | every on-device and Space call (set, photo, path, round, ms) |
| `agreement.csv` | verdict and top-1 species per photo and path |
| `summary.md` | the tables below, ready to paste |
| `timing_raw.log`, `benchmark_raw.log` | raw test output |

The golden photos are validation-split or Creative Commons photos; the test split is never used. The Space is
called once per photo plus 10 warm repeats on the first photo: keep reruns few (per-visitor quota).

## 1. Pixel work, native C against Dart (per stage, median and p90 of the rounds)

Sizes 1600x2133, 720x1280 and 128x128. Paste the first table of `summary.md`.

| size | stage | Dart median ms | Dart p90 | native median ms | native p90 | speed-up |
|---|---|---|---|---|---|---|
| | | | | | | |

## 2. Latency per photo set

On-device time is `pipeline.run` after decoding; Space time is upload + check + result. "Cold" is the first
Space call of the run, "warm" the repeats.

| photo set | path | n | median ms | p90 ms | min | max |
|---|---|---|---|---|---|---|
| golden | device_dart | | | | | |
| golden | device_native | | | | | |
| space_preset | device_dart | | | | | |
| space_preset | device_native | | | | | |
| golden + space_preset | space_cold | | | | | |
| first photo | space_warm (x10) | | | | | |

## 3. Agreement

| pair | photos | same verdict | same top-1 species |
|---|---|---|---|
| device_dart vs device_native | | | |
| device_native vs space | | | |

The two on-device paths must agree on every photo (the native code is byte-identical to the Dart code by
design). A difference to the Space is expected to come only from the Space's own settings and image handling.

## Caveats (keep, edit as needed)

- Only numbers from a charged, cool phone with battery saver off belong in the report.
- Emulator numbers (x86_64) are for orientation only.
- The Space time includes network and its server queue; it is not comparable to the on-device compute time.
- Exactness of the native path is checked separately by `integration_test/native_exact_test.dart`.
