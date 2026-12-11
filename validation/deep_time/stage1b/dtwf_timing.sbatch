#!/bin/bash
#SBATCH -p short
#SBATCH -c 1
#SBATCH --mem=8G
#SBATCH -t 6:00:00
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage1b/logs/%x_%j.out
# Same-node timing of DTWF windows (chr22, 183,824 founders at the hand-off, UK-fitted history).
source ~/alkes_nuno/.venv_py13/bin/activate
export OMP_NUM_THREADS=1 PYTHONPATH=/n/groups/price/nuno/worktrees/pin-stage1b-bafef1c/src
S=/n/groups/price/nuno/worktrees/worker-popstatgensim-20261211-054724/validation/deep_time/stage1b
D=/n/scratch/users/n/nur479/deep_time_stage1b/dtwf_timing
mkdir -p $D; hostname
for w in 200 25 100 155; do
  python $S/simulate.py --out $D --cand ukstep --n-run 150736 --n-handoff 150736 --n1 115000 --t1 60 --chrom 22 --n 183824 --at-handoff --dtwf $w 2>/dev/null | python -c "import json,sys; r=json.loads(sys.stdin.read()); print(r['dtwf'], round(r['ancestry_s']), r['sites'])"
  rm -f $D/*.trees
done
