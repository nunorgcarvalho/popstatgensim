#!/bin/bash
# F1 (pilot): one fast-path point at full size, today's kernel throughout (long_e = 0.08), R = 30;
# its exact place ratios should be close to stage C's exact run-in ratios (1.31 / 1.52 by center at
# 4-6 / 6-10 cM). Also the two R = 50 founder caches (chr21, chr22), about 6-8 h each on one core,
# which the R = 50 calibration needs; they are stage C's --cache-only step.
# usage: PIN=<pinned worktree> bash submit_f1.sh
set -euo pipefail
D=${PIN:?}/validation/deep_time/dispersal
O=/n/scratch/users/n/nur479/dispersal_refit
mkdir -p $O/logs $O/f2 $O/calib
sbatch -J dr_f1_pilot -c 2 --mem 48G -t 3:00:00 $D/run.sbatch fit_point.py \
  --runin 30 --t-switch 3 --long-e 0.08 --scale-e 25.4 --seed 1 --n-cohort 20000 --out $O/f2
for c in 21 22; do
  sbatch -J dr_cache_R50_c$c -c 1 --mem 16G -t 9:00:00 $D/run.sbatch calib_point.py \
    --runin 50 --chroms 21,22 --cache-only $c --out $O/calib
done
