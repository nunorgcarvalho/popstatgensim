#!/bin/bash
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH --nice=10000
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage2/logs/%x_%j.out
# Deep-time stage 2, step D: pedigree-only run-in on the F4 curve with a census-shaped or flat
# tail; family structure, Ne/N and cohort relative counts.
# usage: PIN=<pinned popstatgensim worktree> sbatch -J name stage_d.sbatch <stage_d.py args...>
set -euo pipefail
source ~/alkes_nuno/.venv_py13/bin/activate
export OPENBLAS_CORETYPE=Haswell   # same OpenBLAS kernels on every node type: reproducible pedigrees
export OMP_NUM_THREADS=2 PYTHONPATH=${PIN:?}/src
/usr/bin/time -v python $PIN/validation/deep_time/stage2/stage_d.py \
  --out /n/scratch/users/n/nur479/deep_time_stage2/D "$@"
