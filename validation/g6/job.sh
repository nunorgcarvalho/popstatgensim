#!/bin/bash
# sbatch job.sh <tag> <workload> <mode> <driver args...>; env THREADS. Tiny cold-cache warmup, then the measured run.
set -uo pipefail
TAG=$1; WL=$2; MODE=$3; shift 3
ROOT=/n/scratch/users/n/nur479/g6; mkdir -p $ROOT/out
source ~/alkes_nuno/.venv_py13/bin/activate
TH=${THREADS:-1}
export OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH MKL_NUM_THREADS=$TH NUMBA_NUM_THREADS=$TH
export NUMBA_CACHE_DIR=$ROOT/numba_cache/${TAG}_${SLURM_JOB_ID}; rm -rf $NUMBA_CACHE_DIR; mkdir -p $NUMBA_CACHE_DIR
D=/n/groups/price/nuno/worktrees/worker-popstatgensim-20261208-170604/validation/g6/g6_workload.py
echo "host=$(hostname) job=$SLURM_JOB_ID threads=$TH cpu=$(lscpu | awk -F: '/Model name/{gsub(/^ +/,"",$2);print $2}')"
case $WL in ukb) TINY="ukb $MODE --n 500 $VERSIONARG";; fwd) TINY="fwd $MODE --n 2000 --sites 5000 --causal 200 --generations 3 --ibd-n 500";; esac
python $D $TINY > $ROOT/out/$TAG.warm.jsonl 2> $ROOT/out/$TAG.warm.err; echo "warmup exit=$?"; tail -3 $ROOT/out/$TAG.warm.err
/usr/bin/time -v python $D $WL $MODE "$@" > $ROOT/out/$TAG.jsonl 2> $ROOT/out/$TAG.time.err
echo "exit=$?"; grep -v '"config"' $ROOT/out/$TAG.jsonl; grep -E "Elapsed|Maximum resident" $ROOT/out/$TAG.time.err
