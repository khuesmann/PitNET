#!/usr/bin/env bash
# The whole pipeline on one project folder.
#
#     ./run_all.sh /path/to/project [experiment]
#
# The project folder must already contain wsi/<experiment>/ or tiles/<experiment>/, and a
# spreadsheet in labels/ (see README.md). With no experiment named, every experiment in the
# project is run. Every step is resumable, so re-running after a crash continues where it stopped.
set -euo pipefail

ROOT=${1:?usage: ./run_all.sh /path/to/project [experiment]}
EXP=${2:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}

echo "project: $ROOT   experiment: $EXP"
for step in step1_tile step2_embed step3_label step4_train step5_scores step6_report step7_maps; do
  echo; echo "=== $step ==="
  "$PY" "$HERE/pipeline/$step.py" --root "$ROOT" --experiment "$EXP"
done

echo
echo "done. the numbers are in $ROOT/results/<experiment>/report.txt, the maps next to them"
