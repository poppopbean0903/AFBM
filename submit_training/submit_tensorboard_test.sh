#!/bin/bash
# ModelArts TensorBoard smoke test: no real training, only write TB events.
#
# Usage:
#   bash submit_tensorboard_test.sh
#   DRY_RUN=1 bash submit_tensorboard_test.sh
#   NO_POLL=1 bash submit_tensorboard_test.sh
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$PWD"
AFBM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=obs_paths.sh
source "${SCRIPT_DIR}/obs_paths.sh"

DRY_RUN="${DRY_RUN:-0}"
NO_POLL="${NO_POLL:-0}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
[ "$DRY_RUN" = "1" ] && UPLOAD_CODE=false
BASE_CONFIG="${BASE_CONFIG:-modelarts_config_train_dist.json}"
JOB_NAME="${JOB_NAME:-}"
TB_SUMMARY_PATH="${TB_SUMMARY_PATH:-}"
DESCRIPTION="${DESCRIPTION:-AFBM tensorboard smoke test cxw}"

upload_test_script() {
  local local_py="${AFBM_DIR}/Scripts/test_tensorboard_report.py"
  local obs_py="${OBS_DIR}Scripts/test_tensorboard_report.py"
  [ -f "$local_py" ] || { echo "missing $local_py"; exit 1; }
  echo "Upload: $local_py -> $obs_py"
  python3 "$MOX_UPLOAD_PY" --local_path "$local_py" --obs_path "$obs_py" --force
}

[ "$UPLOAD_CODE" = "true" ] && upload_test_script

PY_ARGS=(python3 "${SCRIPT_DIR}/modelarts_submit_tb_test.py" --config "$BASE_CONFIG")
[ -n "$JOB_NAME" ] && PY_ARGS+=(--job-name "$JOB_NAME")
[ -n "$TB_SUMMARY_PATH" ] && PY_ARGS+=(--tb-summary-path "$TB_SUMMARY_PATH")
PY_ARGS+=(--description "$DESCRIPTION")
[ "$DRY_RUN" = "1" ] && PY_ARGS+=(--dry-run)
[ "$NO_POLL" = "1" ] && PY_ARGS+=(--no-poll)

SUBMIT_LOG=$(mktemp /tmp/ma_tb_submit_XXXXXX.log)
echo "Submit: ${PY_ARGS[*]}"
if "${PY_ARGS[@]}" 2>&1 | tee "$SUBMIT_LOG"; then
  SUBMIT_RC=0
else
  SUBMIT_RC=$?
fi

if [ "$SUBMIT_RC" -eq 0 ] && [ "$DRY_RUN" != "1" ]; then
  python3 "${SCRIPT_DIR}/record_ma_job.py" --append \
    --job-type train --status submitted \
    --ma-job-name "${JOB_NAME:-TB-Smoke}" --run-tag "tensorboard_smoke" \
    --arch smoke --algorithm TB_TEST \
    --train-datasets "" --eval-benches "" --aspect "" \
    --obs-output-path "${OBS_OUTPUT_BASE%/}/tensorboard/" \
    --submit-script "submit_training/submit_tensorboard_test.sh" \
    --parse-submit-output "$SUBMIT_LOG" \
    --notes "${DESCRIPTION}" \
    || echo "[warn] record_ma_job failed"
fi
rm -f "$SUBMIT_LOG"
exit "$SUBMIT_RC"
