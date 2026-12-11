#!/usr/bin/env bash
# OUT must be new. PYTHON uses the existing perception/OctoMap environment.
set -eu
: "${OUT:?}" "${PRED:?}" "${PORTABLE:?}" "${RECEIPT:?}" "${SCENE:?}" "${OBJ50:?}"
python_bin=${PYTHON:-python}
mkdir "$OUT"
for method in raw numpy stereo; do
  for resolution in .03 .02; do
    "$python_bin" -m scripts.perception.sem45_consume --pred "$PRED" --portable "$PORTABLE" \
      --receipt "$RECEIPT" --scene_xml "$SCENE" --backend "$method" --resolution-m "$resolution" \
      --output "$OUT/$method$resolution"
  done
done
capture="$PORTABLE/captures/worker_c/observations/worker_c_c1"
"$python_bin" -m scripts.perception.sem45_rays "$capture" "$OUT/rays.json" --key 5 5 26
"$python_bin" -m scripts.perception.evaluate_sem45_r1 "$OUT" "$PORTABLE" "$OUT/scores.json"
"$python_bin" -m scripts.perception.evaluate_sem45 --pred "$PRED" --portable "$PORTABLE" \
  --replay "$OUT/stereo.03" --output "$OUT/requests.json"
PYTHONPATH="$OBJ50" "$python_bin" scripts/perception/sem45_obj50_compare.py \
  "$capture" "$OUT/stereo.03" "$OUT/obj50.json"
