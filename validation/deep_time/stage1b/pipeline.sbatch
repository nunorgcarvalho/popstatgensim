#!/bin/bash
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH -t 6:00:00
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage1b/logs/%x_%j.out
# usage: sbatch -J name pipeline.sbatch <chrom> <simulate.py args...>
set -euo pipefail
source ~/alkes_nuno/.venv_py13/bin/activate
module load java/jdk-23.0.1 2>/dev/null || true
export OMP_NUM_THREADS=4 PYTHONPATH=/n/groups/price/nuno/worktrees/pin-stage1b-bafef1c/src
S=/n/groups/price/nuno/worktrees/worker-popstatgensim-20261211-054724/validation/deep_time/stage1b
D=/n/scratch/users/n/nur479/deep_time_stage1b/sims
CH=$1; shift
TAG=$(python $S/simulate.py --chrom $CH --out $D "$@" 2>/dev/null | python -c "import json,sys; print(json.loads(sys.stdin.read())['tag'])")
T=$D/$TAG.trees
python $S/analyze.py sfs $T > /dev/null
python $S/analyze.py ld $T > /dev/null
if [ "$CH" = "12" ]; then
  python $S/analyze.py ibd $T --n-ibd 3000 --n-true 400 --min-cm 2 --java-gb 30 --threads 4 > /dev/null
  python $S/analyze.py ibd $T --n-ibd 3000 --n-true 0 --min-cm 4 --java-gb 30 --threads 4 > /dev/null
fi
rm -f $T
echo done $TAG
