#!/bin/bash
#SBATCH -p short
#SBATCH --nice=10000
#SBATCH -o /n/scratch/users/n/nur479/dispersal_refit/logs/%x_%A_%a.out
# F2: one line of f2_points.txt per array task (1-based, comments skipped).
# usage: PIN=<pinned worktree> sbatch -J dr_f2 -c 4 --mem 48G -t 4:00:00 --array=1-9%1 f2_array.sbatch
set -euo pipefail
D=${PIN:?}/validation/deep_time/dispersal
read R T L S SEED < <(grep -v '^#' $D/f2_points.txt | sed -n "${SLURM_ARRAY_TASK_ID}p")
exec bash $D/run.sbatch fit_point.py --runin $R --t-switch $T --long-e $L --scale-e $S --seed $SEED \
  --n-cohort 20000 --out /n/scratch/users/n/nur479/dispersal_refit/f2
