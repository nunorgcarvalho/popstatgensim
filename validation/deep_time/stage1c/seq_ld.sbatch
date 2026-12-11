#!/bin/bash
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 3:00:00
#SBATCH -o /n/scratch/users/n/nur479/deep_time_stage1c/logs/%x_%j.out
# GoNL LD on chromosome $1. PIN: a detached popstatgensim worktree (stage 1c used abe0cbe);
# SCRIPTS: a copy of this directory.
source ~/alkes_nuno/.venv_py13/bin/activate
export OMP_NUM_THREADS=2 PYTHONPATH=${PIN:?}/src
S=/n/scratch/users/n/nur479/deep_time_stage1c
python ${SCRIPTS:?}/seq_ld.py "$1" $S/ld/gonl_chr$1.json
