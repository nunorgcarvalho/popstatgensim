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
set -uo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkout="$(cd "${1:-$here}" && pwd)"
part="${2:-short}"
[ -f "$checkout/src/popstatgensim/__init__.py" ] || { echo "not a popstatgensim checkout: $checkout" >&2; exit 1; }
logdir="${WARM_LOG_DIR:-${TMPDIR:-/tmp}/psgs_warm_numba}"
mkdir -p "$logdir"
venv="${PSG_VENV:-$HOME/alkes_nuno/.venv_py13}"
# one node per group, preferring idle or partly used nodes. Nodes with the highmem feature
# refuse a node request with an explicit --mem below about 64G ("Invalid node name specified")
# but take the default memory per core, so there the job asks for 2 cores and no --mem. A node
# that fails to submit is reported and skipped, and the other groups still go.
failed=0
while read -r node feats; do
  res=(-c 1 --mem=4G)
  case ",$feats," in *,highmem,*) res=(-c 2) ;; esac
  if ! sbatch -p "$part" -w "$node" "${res[@]}" -t 0:30:00 -J warm_numba \
      -o "$logdir/warm_%j.out" \
      --wrap "source '$venv/bin/activate'; unset NUMBA_CACHE_DIR; echo node=\$(hostname) cpu=\$(lscpu | awk -F: '/Model name/{gsub(/^ +/,\"\",\$2);print \$2}'); POPSTATGENSIM_TS_CACHE=off python '$checkout/scripts/warm_numba_cache.py'"; then
    echo "skipped $node (submission failed)" >&2
    failed=$((failed + 1))
  fi
done < <(sinfo -N -h -p "$part" -t idle,mix -o "%N %f" | sort -u |
         awk '{g=$1; sub(/-[0-9]+$/,"",g); if (!(g in s)) {s[g]=$1; print $1, $2}}')
[ "$failed" -eq 0 ] || echo "$failed node group(s) skipped" >&2
echo "logs: $logdir"
