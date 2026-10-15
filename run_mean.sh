#!/usr/bin/env bash
# The mean-embedding model: train on a labelled experiment, then score new slides.
#
#     ./run_mean.sh train   /path/to/project TRAINING_EXPERIMENT
#     ./run_mean.sh predict /path/to/project NEW_EXPERIMENT TRAINING_EXPERIMENT
#
# Needs a Hugging Face token with access to UNI2-h, CONCH, KEEP and MUSK, in HF_TOKEN.
# Every step is resumable, so re-running after a crash continues where it stopped.
# WORKERS (default 4) sets the slides tiled in parallel and the loader processes of m2 and m3.
set -euo pipefail
MODE=${1:?usage: ./run_mean.sh train|predict PROJECT EXPERIMENT [TRAINING_EXPERIMENT]}
ROOT=${2:?project folder}; EXP=${3:?experiment}
HERE=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}; W=${WORKERS:-4}
EXTRA=""; [ "$MODE" = predict ] && EXTRA="--all-slides"

echo "=== step 1, tiles";          "$PY" "$HERE/pipeline/step1_tile.py"   --root "$ROOT" -e "$EXP" --workers "$W" $EXTRA
echo "=== step m2, UNI2 0.50 um";  "$PY" "$HERE/pipeline/mean2_embed.py"  --root "$ROOT" -e "$EXP" --workers "$W"
echo "=== step m3, tissue labels"; "$PY" "$HERE/pipeline/mean3_label.py"  --root "$ROOT" -e "$EXP" --workers "$W"
if [ "$MODE" = train ]; then
  echo "=== step m4, train";       "$PY" "$HERE/pipeline/mean4_train.py"  --root "$ROOT" -e "$EXP"
  echo "done: $ROOT/results/$EXP/mean_training_report.txt"
else
  TR=${4:?the training experiment whose model scores the new slides}
  echo "=== step m5, predict";     "$PY" "$HERE/pipeline/mean5_predict.py" --root "$ROOT" -e "$EXP" --trained-on "$TR"
  echo "done: one <slide>.txt per slide in $ROOT/results/$EXP/"
fi
