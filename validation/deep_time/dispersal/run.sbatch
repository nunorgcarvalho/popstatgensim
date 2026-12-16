#!/bin/bash
#SBATCH -p short
#SBATCH --nice=10000
#SBATCH -o /n/scratch/users/n/nur479/dispersal_refit/logs/%x_%j.out
# Dispersal refit (D-0176, D-0178): one job of fit_point.py or calib_point.py from a pinned worktree.
# usage: PIN=<pinned worktree> sbatch -J name -c C --mem M -t T run.sbatch <fit_point.py|calib_point.py> <args...>
set -euo pipefail
source ~/alkes_nuno/.venv_py13/bin/activate
export OPENBLAS_CORETYPE=Haswell   # same OpenBLAS kernels on every node type: reproducible pedigrees
module load java/jdk-23.0.1 2>/dev/null || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH=${PIN:?}/src
# founder caches: stage C's (the R = 30 founders and tiles are reused; R = 50 adds its own files)
export POPSTATGENSIM_TS_CACHE=/n/scratch/users/n/nur479/deep_time_stage2/C/ts_cache
export POPSTATGENSIM_TILE_CACHE=/n/scratch/users/n/nur479/deep_time_stage2/C/tiles
script=$1; shift
/usr/bin/time -v python $PIN/validation/deep_time/dispersal/$script "$@"
