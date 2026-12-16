#!/bin/bash
#SBATCH -p short
#SBATCH --nice=10000
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage2/logs/%x_%j.out
# Deep-time stage 2, step C. Founders cached per chromosome (--cache-only CHROM), then the forward
# run with hap-IBD. Cores, memory and time are given at submission.
# usage: PIN=<pinned popstatgensim worktree> sbatch -J name -c C --mem M -t T stage_c.sbatch <stage_c.py args...>
set -euo pipefail
source ~/alkes_nuno/.venv_py13/bin/activate
export OPENBLAS_CORETYPE=Haswell   # same OpenBLAS kernels on every node type: reproducible pedigrees
module load java/jdk-23.0.1 2>/dev/null || true
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} NUMBA_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH=${PIN:?}/src POPSTATGENSIM_TS_CACHE=/n/scratch/users/n/nur479/deep_time_stage2/C/ts_cache
export POPSTATGENSIM_TILE_CACHE=/n/scratch/users/n/nur479/deep_time_stage2/C/tiles; mkdir -p $POPSTATGENSIM_TILE_CACHE
mkdir -p $POPSTATGENSIM_TS_CACHE
/usr/bin/time -v python $PIN/validation/deep_time/stage2/stage_c.py \
  --out /n/scratch/users/n/nur479/deep_time_stage2/C "$@"
