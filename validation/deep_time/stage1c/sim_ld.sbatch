#!/bin/bash
#SBATCH -p short
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 2:00:00
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage1c/logs/%x_%j.out
# Stage 1b's UK-fitted history (chr22, 5,000 people today; stage1b/simulate.py), then the same LD
# recipe at N = 5,000 and 499 people. PIN: a detached popstatgensim worktree (abe0cbe);
# SCRIPTS: a copy of this directory with stage1b/simulate.py and stage1b/histories.py beside it.
source ~/alkes_nuno/.venv_py13/bin/activate
export OMP_NUM_THREADS=1 PYTHONPATH=${PIN:?}/src
S=/n/scratch/users/n/nur479/deep_time_stage1c
seed=$1
python ${SCRIPTS:?}/simulate.py --cand ukstep --n-run 600000 --R 50 --n1 115000 --t1 60 --chrom 22 \
    --n 5000 --seed $seed --out $S/sims
T=$S/sims/ukstep_nrun600000_R50_n1115000_t160_chr22_n5000_s$seed.trees
for N in 5000 499; do
  python ${SCRIPTS:?}/seq_ld.py ts $T 22 $N $S/ld/sim_uk_s${seed}_n$N.json
done
