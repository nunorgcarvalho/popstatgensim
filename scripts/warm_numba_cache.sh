#!/bin/bash
# Warm the numba cache of a popstatgensim checkout on every CPU model of a Slurm partition,
# once after a merge (see warm_numba_cache.py). The cluster's nodes carry no CPU-model feature,
# so this submits one short job per node group (node names up to their last number, e.g.
# compute-a-16), each pinned to a node of that group that is up; groups that share a CPU model
# are warmed twice, which costs one cached run.
#
# Usage: scripts/warm_numba_cache.sh [checkout] [partition]
#   checkout   a popstatgensim checkout (default: the one holding this script)
#   partition  default short
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkout="$(cd "${1:-$here}" && pwd)"
part="${2:-short}"
[ -f "$checkout/src/popstatgensim/__init__.py" ] || { echo "not a popstatgensim checkout: $checkout" >&2; exit 1; }
logdir="${WARM_LOG_DIR:-${TMPDIR:-/tmp}/psgs_warm_numba}"
mkdir -p "$logdir"
venv="${PSG_VENV:-$HOME/alkes_nuno/.venv_py13}"
# one node per group, preferring idle or partly used nodes
sinfo -N -h -p "$part" -t idle,mix -o "%N" | sort -u | awk '{g=$1; sub(/-[0-9]+$/,"",g); if (!(g in s)) {s[g]=$1; print $1}}' |
while read -r node; do
  sbatch -p "$part" -w "$node" -c 1 --mem=4G -t 0:30:00 -J warm_numba -o "$logdir/warm_%j.out" \
    --wrap "source '$venv/bin/activate'; unset NUMBA_CACHE_DIR; echo node=\$(hostname) cpu=\$(lscpu | awk -F: '/Model name/{gsub(/^ +/,\"\",\$2);print \$2}'); POPSTATGENSIM_TS_CACHE=off python '$checkout/scripts/warm_numba_cache.py'"
done
echo "logs: $logdir"
