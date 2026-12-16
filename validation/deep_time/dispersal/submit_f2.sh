#!/bin/bash
# F2: the scan (9 points, one at a time while the R = 50 caches run, so at most 4 of our jobs at
# once; when the caches end: scontrol update JobId=<array id> ArrayTaskThrottle=3) and the R = 30
# calibration (today's kernel, seed 2: stage C at R = 30 with a 10+ band and counts). The R = 50
# calibration is submitted after its two caches: CACHE_JOBS=<id>:<id>.
# usage: PIN=<pinned worktree> [CACHE_JOBS=a:b] bash submit_f2.sh
set -euo pipefail
D=${PIN:?}/validation/deep_time/dispersal
O=/n/scratch/users/n/nur479/dispersal_refit
sbatch -J dr_f2 -c 4 --mem 48G -t 4:00:00 --array=1-9%1 --export=ALL,PIN=$PIN $D/f2_array.sbatch
sbatch -J dr_calib_R30 -c 4 --mem 48G -t 2:00:00 $D/run.sbatch calib_point.py \
  --runin 30 --t-switch 3 --long-e 0.08 --scale-e 25.4 --seed 2 --chroms 21,22 \
  --threads 4 --tile-processes 4 --out $O/calib
if [ -n "${CACHE_JOBS:-}" ]; then
  sbatch -J dr_calib_R50 -c 4 --mem 48G -t 3:00:00 --dependency=afterok:$CACHE_JOBS \
    $D/run.sbatch calib_point.py --runin 50 --t-switch 3 --long-e 0.08 --scale-e 25.4 --seed 2 \
    --chroms 21,22 --threads 4 --tile-processes 4 --out $O/calib
fi
