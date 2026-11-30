#!/bin/zsh
# One finished M6 kernel -> its validation result and the dev-video check, with M5's own scripts.
# Usage: after_run.sh <variant> <work-dirs/ds-lab-feasibility>
#  1. fetch the kernel output (skipped when model.pt is already in the run folder)
#  2. export fp32 + fp16 ONNX, checked against PyTorch on 40 photos (M5 export_onnx.py)
#  3. score the first 500 calibration + 500 validation snakes with the fp16 ONNX through the app's input path
#  4. G4 on validation from the kernel's scores: cut on calibration snakes, 600 non-snakes, 17,151 snakes (evaluate.py)
#  5. parity: kernel PyTorch against laptop fp16 ONNX on those 1,000 snakes
#  6. dev video clips: no-snake and snake clips that start a sighting at each latency (video_dev.py)
set -euo pipefail
VARIANT=$1
WORK=${2:A}
HERE=${0:A:h}
M5=$WORK/m5-results/g4/scripts   # M5's working copies, whose paths resolve from the work folder
PY=$WORK/m3-final/.venv/bin/python
RUN=$WORK/m6-results/snake_check/runs/$VARIANT
mkdir -p $RUN
if [[ ! -f $RUN/model.pt ]]; then
  (cd $WORK && m6-results/kg_vikas.sh kernels output vikas25s/sg-m6-g4-${VARIANT//_/-} -p $RUN --force \
    --file-pattern '^(model.pt|scores_torch.csv|train_config.json)$') > $RUN/fetch.log 2>&1
fi
PHOTOS=($(head -21 $WORK/m6-results/snake_check/data/kaggle_dataset/snakes_score.csv | tail -20 | cut -d, -f2 \
  | sed "s|^|$WORK/m5-g4-probe/photos/snakes/|"))
PHOTOS+=($(ls $WORK/m5-g4-probe/photos/val_nonsnake/images/*/*.jpg | awk 'NR % 30 == 1'))
$PY -I $M5/export_onnx.py --run $RUN --photos $PHOTOS > $RUN/export.log 2>&1
$PY -I $M5/score_onnx.py --model $RUN/snake_check_fp16.onnx --out $RUN/scores_local --sets calib val --limit 500 \
  > $RUN/score.log 2>&1
$PY -I $M5/kernel_scores.py --run $RUN
$PY -I $M5/evaluate.py --scores $RUN/scores_kernel --out $RUN/g4_eval.json --name $VARIANT 2>&1 | tee $RUN/evaluate.log
$PY -I $M5/parity.py --run $RUN | tee $RUN/parity.log
CUT=$($PY -I -c "import json, sys; print(json.load(open(sys.argv[1]))['rules'][0]['cutoff'])" $RUN/g4_eval.json)
$PY $HERE/video_dev.py --m5-data $WORK/m5-results --work $WORK --cache $WORK/m6-results/video_rule/cache \
  --onnx $RUN/snake_check.onnx --cut $CUT --name $VARIANT --out $RUN/video_dev.json | tee $RUN/video_dev.log
