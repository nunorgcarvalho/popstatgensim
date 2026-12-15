#!/bin/bash
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 3:00:00
#SBATCH --nice=10000
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage2/logs/%x_%j.out
# Deep-time stage 2, step B: one candidate curve, one seed. chr22: spectrum and LD (5,000 people
# today); chr12: hap-IBD at 2 and 4 cM (3,000 people) and true IBD (400).
# usage: PIN=<pinned popstatgensim worktree> sbatch -J name pipeline.sbatch <seed> <simulate.py args...>
set -euo pipefail
source ~/alkes_nuno/.venv_py13/bin/activate
export OPENBLAS_CORETYPE=Haswell   # same OpenBLAS kernels on every node type: reproducible pedigrees
module load java/jdk-23.0.1 2>/dev/null || true
export OMP_NUM_THREADS=2 PYTHONPATH=${PIN:?}/src
S=$PIN/validation/deep_time
D=/n/scratch/users/n/nur479/deep_time_stage2/B
SEED=$1; shift
for CH in 22 12; do
  TAG=$(python $S/stage2/simulate.py --chrom $CH --n 5000 --seed $SEED --out $D "$@" 2>/dev/null \
        | python -c "import json,sys; print(json.loads(sys.stdin.read())['tag'])")
  T=$D/$TAG.trees
  if [ "$CH" = "22" ]; then
    python $S/stage1b/analyze.py sfs $T > /dev/null
    python $S/stage1b/analyze.py ld $T > /dev/null
  else
    python $S/stage1b/analyze.py ibd $T --n-ibd 3000 --n-true 400 --min-cm 2 --java-gb 24 --threads 2 > /dev/null
    python $S/stage1b/analyze.py ibd $T --n-ibd 3000 --n-true 0 --min-cm 4 --java-gb 24 --threads 2 > /dev/null
  fi
  rm -f $T
  echo done $TAG
done
