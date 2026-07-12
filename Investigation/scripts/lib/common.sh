#!/usr/bin/env bash
# Shared Investigation env for scripts/*.sh entrypoints.
set -euo pipefail

INV_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INV_ROOT="$(cd "${INV_LIB_DIR}/../../.." && pwd)"
cd "$INV_ROOT"

# shellcheck source=../../eval/setup_env.sh
source "${INV_ROOT}/Investigation/eval/setup_env.sh"
setup_investigation_env
# shellcheck source=../../model_presets.sh
source "${INV_ROOT}/Investigation/model_presets.sh"

export RESULTS_ROOT="${RESULTS_ROOT:-Investigation/results}"
export MAX_SAMPLES="${MAX_SAMPLES:-500}"
export CALIB_SAMPLES="${CALIB_SAMPLES:-500}"
export MAX_LENGTH="${MAX_LENGTH:-512}"
export TOP_K="${TOP_K:-6}"
export BASE_SEED="${BASE_SEED:-1234}"
export N_BOOT="${N_BOOT:-300}"
export GEOM_SUBDIR="${GEOM_SUBDIR:-exp_geom}"
export TASK5_PROTOTYPE="${TASK5_PROTOTYPE:-parameter_flow}"
export LOG_DIR="${LOG_DIR:-Investigation/logs}"

mkdir -p "$LOG_DIR"

inv_geom_dir() {
  local model_name="$1"
  printf '%s/%s/%s\n' "$RESULTS_ROOT" "$model_name" "${GEOM_DIR:-${GEOM_SUBDIR}}"
}
