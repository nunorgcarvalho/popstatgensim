#!/bin/bash
# Run every validation script at full size as one Slurm job array (one task per script).
#
#   bash validation/run_slurm.sh [OUTDIR [SCRIPT ...]]
#
# With script names (e.g. greml_bias prscs) only those run.
#
# Freezes the current commit's src/ and validation/ into OUTDIR/src_<commit> (so later edits to
# the checkout do not change a running job), then submits the array; results go to
# OUTDIR/results/<script>.{md,json} and logs to OUTDIR/logs/. Collect with
# `python validation/collect.py OUTDIR/results`.
set -euo pipefail
OUT=${1:-/n/scratch/users/n/nur479/psg_beta_validation}
REPO=$(git -C "$(dirname "$0")/.." rev-parse --show-toplevel)
COMMIT=$(git -C "$REPO" rev-parse --short HEAD)
SRC="$OUT/src_$COMMIT"
mkdir -p "$SRC" "$OUT/results" "$OUT/logs" "$OUT/numba_cache"
git -C "$REPO" archive HEAD src validation | tar -x -C "$SRC"
SCRIPTS=(am_equilibrium relative_covariances spouse_covariance greml_bias ldsc prscs vertical_transmission)
if [ $# -gt 1 ]; then SCRIPTS=("${@:2}"); fi
N=$((${#SCRIPTS[@]} - 1))
sbatch --parsable --array=0-$N --partition=short --cpus-per-task=4 --mem=32G --time=01:00:00 \
  --job-name=psg_valid --output="$OUT/logs/%A_%a.out" <<SBATCH
#!/bin/bash
set -eo pipefail
SCRIPTS=(${SCRIPTS[*]})
S=\${SCRIPTS[\$SLURM_ARRAY_TASK_ID]}
module load gcc/14.2.0
source ~/alkes_nuno/.venv_py13/bin/activate
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
export NUMBA_CACHE_DIR="$OUT/numba_cache" PYTHONPATH="$SRC/src"
cd "$SRC"
echo "script \$S commit $COMMIT node \$(hostname) start \$(date +%T)"
/usr/bin/time -v python validation/\$S.py --size full --threads 4 --out "$OUT/results" 2> "$OUT/logs/\$S.time" || echo "exit status \$?"
echo "end \$(date +%T)"
SBATCH
