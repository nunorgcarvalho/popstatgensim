#!/bin/bash
#SBATCH -p short
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 8:00:00
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage1b/logs/%x_%j.out
set -euo pipefail
source ~/alkes_nuno/.venv_py13/bin/activate
export OMP_NUM_THREADS=1 PYTHONPATH=/n/groups/price/nuno/worktrees/pin-stage1b-bafef1c/src
S=/n/groups/price/nuno/worktrees/worker-popstatgensim-20261211-054724/validation/deep_time/stage1b
D=/n/scratch/users/n/nur479/deep_time_stage1b/dtwf
TAG=$(/usr/bin/time -v -o $D/time_$SLURM_JOB_ID.txt python $S/simulate.py --out $D "$@" 2>/dev/null | python -c "import json,sys; print(json.loads(sys.stdin.read())['tag'])")
grep -E "Maximum resident|Elapsed" $D/time_$SLURM_JOB_ID.txt
python $S/dtwf_stats.py $D/$TAG.trees
rm -f $D/$TAG.trees
