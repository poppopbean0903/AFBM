#!/bin/bash
# G1–G6 eval groups (source this file). Default: all groups.

EVAL_GROUP_IDS="G1 G2 G3 G4 G5 G6"

benches_for_group() {
  case "$(echo "$1" | tr '[:lower:]' '[:upper:]')" in
    G1) echo "mmlu_pro gsm8k" ;;
    G2) echo "humaneval mbpp" ;;
    G3) echo "bbh glue mmlu" ;;
    G4) echo "gpqa math500" ;;
    G5) echo "livebench" ;;
    G6) echo "live_code_bench" ;;
    *) echo ""; return 1 ;;
  esac
}

group_label() {
  case "$(echo "$1" | tr '[:lower:]' '[:upper:]')" in
    G1) echo "General-long" ;;
    G2) echo "Code-core" ;;
    G3) echo "Reasoning-base" ;;
    G4) echo "Inference-extra" ;;
    G5) echo "LiveBench" ;;
    G6) echo "LiveCodeBench" ;;
    *) echo "$1" ;;
  esac
}

# Prints lines: GROUP|bench1 bench2 ...
# ENV: EVAL_GROUPS (default all), BENCHES (explicit -> one adhoc line)
resolve_eval_targets() {
  local g benches
  if [ -n "${BENCHES:-}" ]; then
    echo "ADHOC|${BENCHES}"
    return
  fi
  for g in ${EVAL_GROUPS:-$EVAL_GROUP_IDS}; do
    benches=$(benches_for_group "$g") || { echo "!!! unknown group: $g" >&2; return 1; }
    echo "${g}|${benches}"
  done
}

group_job_suffix() {
  local g="$1" benches
  if [ "$g" = "ADHOC" ]; then
    echo "adhoc_$(echo "$2" | tr ' ' '_')"
    return
  fi
  benches=$(benches_for_group "$g")
  echo "$(echo "$g" | tr '[:upper:]' '[:lower:]')_$(echo "$benches" | tr ' ' '_')"
}
