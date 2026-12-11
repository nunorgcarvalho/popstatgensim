#!/bin/bash
#SBATCH -p short
#SBATCH -c 1
#SBATCH -t 4:00:00
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage1b/logs/%x_%j.out
source ~/alkes_nuno/.venv_py13/bin/activate
export OMP_NUM_THREADS=1 PYTHONPATH=/n/groups/price/nuno/worktrees/pin-stage1b-bafef1c/src
/usr/bin/time -v python /n/groups/price/nuno/worktrees/worker-popstatgensim-20261211-054724/validation/deep_time/stage1b/ne_pedigree.py "$@" --out /n/scratch/users/n/nur479/deep_time_stage1b/ne 2>&1 | grep -v "birth years"
