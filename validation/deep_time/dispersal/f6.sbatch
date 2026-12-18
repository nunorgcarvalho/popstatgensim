#!/bin/bash
#SBATCH -p short
#SBATCH --nice=10000
#SBATCH -o /n/scratch/users/n/nur479/dispersal_refit/logs/%x_%j.out
# F6: structure by ancestor depth on the run-in population with a dispersal history (f6_depth.py),
# geography run as in task-20261215-062658 (n 20000, 50 generations, seed 101, array sites).
# usage: PIN=<pinned worktree> sbatch -J dr_f6_<name> -c 1 --mem 96G -t 4:00:00 f6.sbatch <long_e> <outdir>
set -euo pipefail
source ~/alkes_nuno/.venv_py13/bin/activate
export OPENBLAS_CORETYPE=Haswell
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH=${PIN:?}/src
SBD=/n/scratch/users/n/nur479/dispersal_refit/f6/structure_by_depth_5678360.py
[ -s $SBD ] || git -C $PIN show 5678360:validation/deep_time/structure_by_depth.py > $SBD
/usr/bin/time -v python $PIN/validation/deep_time/dispersal/f6_depth.py --sbd $SBD --long-e $1 -- \
  run --n-cohort 20000 --generations 50 --out $2
