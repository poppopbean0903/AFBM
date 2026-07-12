#!/usr/bin/env bash
# Shared model aliases for Investigation shell entrypoints.

INV_MODEL_ROOT="${INV_MODEL_ROOT:-/home/ma-user/work/cxw/model_ckpt}"

inv_model_path_for_spec() {
  local spec="$1"
  local key
  key="$(printf '%s' "$spec" | tr '[:upper:]' '[:lower:]')"
  case "$key" in
    deepseek-v2-lite|v2lite|deepseekv2lite)
      printf '%s/DeepSeek-V2-Lite\n' "$INV_MODEL_ROOT"
      ;;
    deepseek-moe-16b|ds-moe-16b|dsmoe16b)
      printf '%s/DeepSeek-MoE-16B\n' "$INV_MODEL_ROOT"
      ;;
    moonlight-16b-a3b|moonlight|moonlight16b)
      printf '%s/Moonlight-16B-A3B\n' "$INV_MODEL_ROOT"
      ;;
    /*|./*|../*)
      printf '%s\n' "$spec"
      ;;
    *)
      printf '%s/%s\n' "$INV_MODEL_ROOT" "$spec"
      ;;
  esac
}

inv_model_name_for_path() {
  local path="${1%/}"
  basename "$path"
}

inv_expand_model_specs() {
  local specs="${1:-DeepSeek-V2-Lite}"
  local key
  key="$(printf '%s' "$specs" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
  case "$key" in
    16b|both16b|all16b)
      printf 'DeepSeek-MoE-16B|%s/DeepSeek-MoE-16B\n' "$INV_MODEL_ROOT"
      printf 'Moonlight-16B-A3B|%s/Moonlight-16B-A3B\n' "$INV_MODEL_ROOT"
      return 0
      ;;
    all3|v2lite16b|all)
      printf 'DeepSeek-V2-Lite|%s/DeepSeek-V2-Lite\n' "$INV_MODEL_ROOT"
      printf 'DeepSeek-MoE-16B|%s/DeepSeek-MoE-16B\n' "$INV_MODEL_ROOT"
      printf 'Moonlight-16B-A3B|%s/Moonlight-16B-A3B\n' "$INV_MODEL_ROOT"
      return 0
      ;;
  esac

  local old_ifs="$IFS"
  local item path name
  IFS=','
  for item in $specs; do
    item="${item#"${item%%[![:space:]]*}"}"
    item="${item%"${item##*[![:space:]]}"}"
    [ -n "$item" ] || continue
    path="$(inv_model_path_for_spec "$item")"
    name="$(inv_model_name_for_path "$path")"
    printf '%s|%s\n' "$name" "$path"
  done
  IFS="$old_ifs"
}
