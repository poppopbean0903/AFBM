#!/usr/bin/env bash
# Download OBS eval_results -> cache, then build Table-1 CSV/Markdown.


# cd AFBM/Process_Results
# bash run.sh                          # 下载 + 汇总
# python3 collect_obs_table.py --skip-download   # 仅用本地 cache
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"
python3 collect_obs_table.py "$@"
