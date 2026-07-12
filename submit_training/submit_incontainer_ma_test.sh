#!/bin/bash
# Submit a parent MA job that tests in-container child job submission.
#
# Usage:
#   bash submit_incontainer_ma_test.sh
#   DRY_RUN=1 bash submit_incontainer_ma_test.sh
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$PWD"
AFBM_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=obs_paths.sh
source "${SCRIPT_DIR}/obs_paths.sh"

DRY_RUN="${DRY_RUN:-0}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
[ "$DRY_RUN" = "1" ] && UPLOAD_CODE=false
BASE_CONFIG="${BASE_CONFIG:-modelarts_config_train_dist.json}"
JOB_NAME="${JOB_NAME:-InContainer-Submit-Test}"
DESCRIPTION="${DESCRIPTION:-test submit child MA job from training container}"

upload_test_files() {
  for rel in Scripts/test_ma_submit_from_container.py submit_training/modelarts_config_train_dist.json; do
    local local_f="${AFBM_DIR}/${rel}"
    local obs_f="${OBS_DIR}${rel}"
    [ -f "$local_f" ] || { echo "missing $local_f"; exit 1; }
    echo "Upload: $local_f -> $obs_f"
    python3 "$MOX_UPLOAD_PY" --local_path "$local_f" --obs_path "$obs_f" --force
  done
}

[ "$UPLOAD_CODE" = "true" ] && upload_test_files

USER_COMMAND="cd /home/ma-user/work/cxw/AFBM && python3 Scripts/test_ma_submit_from_container.py"
echo "Command: $USER_COMMAND"

if [ "$DRY_RUN" = "1" ]; then
  echo "DRY_RUN: skip submit"
  exit 0
fi

SUBMIT_LOG=$(mktemp /tmp/ma_incontainer_submit_XXXXXX.log)
if python3 modelarts_assign_tasks.py \
  --config "$BASE_CONFIG" \
  --user_command "$USER_COMMAND" \
  --job_name "$JOB_NAME" \
  --description "$DESCRIPTION" 2>&1 | tee "$SUBMIT_LOG"; then
  SUBMIT_RC=0
else
  SUBMIT_RC=$?
fi

if [ "$SUBMIT_RC" -eq 0 ]; then
  python3 "${SCRIPT_DIR}/record_ma_job.py" --append \
    --job-type train --status submitted \
    --ma-job-name "$JOB_NAME" --run-tag "incontainer_submit_test" \
    --arch smoke --algorithm INCONTAINER_SUBMIT_TEST \
    --train-datasets "" --eval-benches "" --aspect "" \
    --submit-script "submit_training/submit_incontainer_ma_test.sh" \
    --parse-submit-output "$SUBMIT_LOG" \
    --notes "$DESCRIPTION" \
    || true
fi
rm -f "$SUBMIT_LOG"
exit "$SUBMIT_RC"
