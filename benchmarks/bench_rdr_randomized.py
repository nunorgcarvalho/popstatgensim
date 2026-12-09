"""Randomized against exact RDR Haseman-Elston: accuracy, time and memory.

Two modes, one JSON line per result on stdout:

* ``accuracy``: one simulated dataset; the exact HE fit (sandwich standard errors, the default)
  and the randomized fit at each probe count over several probe seeds, on the same operators.
  The differences (randomized minus exact), in units of the exact standard error, give the
  bias (their mean) and the Monte Carlo noise (their spread over seeds).
* ``cost``: one route (``exact`` or ``randomized``) on one dataset: wall time of building the
  matrices or operators and of the fit, and the peak resident memory above the level before
  the step (sampled every 20 ms).

``--parents true`` uses true parents (offspring of the last generation); ``--parents imputed``
the parental sums imputed by Falconer's fam_impute (``impute_parental("falconer:best")``) on a
cohort of the last two generations with half of the earlier one genotyped.

    python benchmarks/bench_rdr_randomized.py accuracy --n 5000 --sites 20000 --seed 1
    python benchmarks/bench_rdr_randomized.py cost --route randomized --n 10000 --probes 50
"""

from __future__ import annotations

import argparse
import json
import threading
import time

import numpy as np

KEYS = ("var[o]", "var[p]", "var[op]", "var_e", "v_direct", "v_nondirect")


def _rss() -> int:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * 4096


class Peak:
    """Peak RSS above the level at entry, sampled in a thread."""

    def __enter__(self):
        self.base = _rss()
        self.peak = self.base
        self._stop = False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        self.t0 = time.time()
        return self

    def _run(self):
        while not self._stop:
            self.peak = max(self.peak, _rss())
            time.sleep(0.02)

    def __exit__(self, *a):
        self.seconds = time.time() - self.t0
        self._stop = True
        self._t.join()
        self.peak = max(self.peak, _rss())
        self.gb = (self.peak - self.base) / 1e9
        self.kept_gb = (_rss() - self.base) / 1e9       # still held after the step


def emit(**kw):
    print(json.dumps(kw), flush=True)


def dataset(a):
    import popstatgensim as psg

    arch = psg.Architecture()
    arch.trait("z", psg.Additive(var=0.4, n_causal=a.causal),
               psg.ParentalGenetic(var=0.2, n_causal=a.causal), psg.Noise(var=0.4))
    pop = psg.Population(genome=psg.GenomeMap.human_like(a.sites),
                         founders=psg.founders.Independent(n=a.n), traits=arch,
                         mating=psg.Mating(offspring=psg.Offspring.poisson()), seed=a.seed)
    if a.parents == "true":
        pop.run(2)
        return pop.cohort(generation=pop.generation), None
    pop.run(4)
    c = pop.cohort(generations=[-2, -1])
    rng = np.random.default_rng(a.seed)
    g = np.asarray(pop.individuals.generation)[c.idx]
    c = c.where((g == g.max()) | (rng.random(c.n) < 0.5))
    t0 = time.time()
    r = c.impute_parental("falconer:best")
    emit(step="impute", seconds=time.time() - t0)
    return c, r


def accuracy(a):
    from popstatgensim.estimators import rdr

    c, r = dataset(a)
    used, mats = c.rdr_grms(imputed=r, n_threads=a.threads)
    y = used.phenotype("z")
    ex = rdr(y, mats, method="he", n_threads=a.threads)
    del mats
    emit(kind="exact", n=int(used.n), m=int(a.sites), parents=a.parents, seed=a.seed,
         est={k: ex.estimate(k) for k in KEYS}, se={k: ex.se(k) for k in KEYS},
         truth={k: (ex.truth or {}).get(k) for k in KEYS})
    _, ops = c.rdr_operators(imputed=r, n_threads=a.threads)
    for P in a.probes:
        for s in range(a.n_seeds):
            se = "auto" if s == 0 else "none"     # one SE fit per probe count (auto: sandwich with imputed parents)
            t0 = time.time()
            res = rdr(y, ops, method="he", trace_probes=P, trace_seed=1000 * a.seed + s,
                      se=se, n_threads=a.threads)
            emit(kind="randomized", n=int(used.n), probes=P, probe_seed=s, parents=a.parents,
                 seed=a.seed, seconds=time.time() - t0,
                 est={k: res.estimate(k) for k in KEYS},
                 se={k: res.se(k) for k in KEYS} if s == 0 else None)


def cost(a):
    from popstatgensim.estimators import rdr

    c, r = dataset(a)
    if a.route == "exact":
        with Peak() as build:
            used, mats = c.rdr_grms(imputed=r, n_threads=a.threads)
        y = used.phenotype("z")
        with Peak() as fit:
            rdr(y, mats, method="he", n_threads=a.threads)
    else:
        with Peak() as build:
            used, mats = c.rdr_operators(imputed=r, n_threads=a.threads)
        y = used.phenotype("z")
        with Peak() as fit:
            rdr(y, mats, method="he", trace_probes=a.probes[0], n_threads=a.threads)
    emit(kind="cost", route=a.route, probes=a.probes[0] if a.route == "randomized" else None,
         n=int(used.n), m=int(a.sites), parents=a.parents, threads=a.threads,
         build_s=build.seconds, fit_s=fit.seconds, total_s=build.seconds + fit.seconds,
         build_gb=build.gb, fit_gb=fit.gb, peak_gb=max(build.gb, build.kept_gb + fit.gb))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["accuracy", "cost"])
    p.add_argument("--n", type=int, default=5000, help="founders per generation")
    p.add_argument("--sites", type=int, default=20000)
    p.add_argument("--causal", type=int, default=1000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--parents", choices=["true", "imputed"], default="true")
    p.add_argument("--probes", type=int, nargs="+", default=[20, 50, 200])
    p.add_argument("--n-seeds", type=int, default=10)
    p.add_argument("--route", choices=["exact", "randomized"], default="randomized")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    {"accuracy": accuracy, "cost": cost}[a.mode](a)


if __name__ == "__main__":
    main()
