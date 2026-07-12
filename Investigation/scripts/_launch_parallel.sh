#!/usr/bin/env bash
cd /home/ma-user/work/cxw/AFBM
export FREE_NPUS=3,6,7
export BUSY_NPUS=4
export SKIP_TASK6_CF=true
# Keep platform visibility for phys->logical remap inside parallel script
exec bash Investigation/scripts/run_missing_experiments_parallel.sh
