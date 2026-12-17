"""Dispersal refit, F6: structure by ancestor depth, F(g), on a population with the refitted
dispersal history (D-0176).

Runs the measurement script ``structure_by_depth.py`` (task-20261215-062658; it lives on that
branch, so the job passes a copy taken at a fixed commit with ``--sbd``) unchanged, except that
its population gets ``dispersal_history``: the early epoch (``long_e``, ``scale_e``, as in
``fit_point.early_epoch``) for the first ``generations - t_switch`` generations, today's kernels
for the last ``t_switch``. The run is split at the epoch boundary and the depth recorder rides
along both parts (it reads absolute generations). Run the same wrapper with ``--long-e 0.08`` for
the baseline, so the two differ only in the kernel.

Run: ``python f6_depth.py --sbd PATH --long-e 0.0127 [--t-switch 3 --scale-e 25.4] -- run
--n-cohort 20000 --generations 50 --out DIR`` (everything after ``--`` goes to the script).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    argv = sys.argv[1:]
    cut = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sbd", required=True, help="structure_by_depth.py (copy at a fixed commit)")
    ap.add_argument("--long-e", type=float, required=True)
    ap.add_argument("--scale-e", type=float, default=25.4)
    ap.add_argument("--stay-e", type=float, default=0.85)
    ap.add_argument("--t-switch", type=int, default=3)
    a = ap.parse_args(argv[:cut])
    rest = argv[cut + 1:]
    gens = int(rest[rest.index("--generations") + 1]) if "--generations" in rest else 50

    spec = importlib.util.spec_from_file_location("structure_by_depth", a.sbd)
    SBD = importlib.util.module_from_spec(spec)
    sys.modules["structure_by_depth"] = SBD
    spec.loader.exec_module(SBD)
    from fit_point import early_epoch

    ep = early_epoch(a.long_e, a.scale_e, a.stay_e)
    hist = [{"generations": gens - a.t_switch, **ep}]

    def build(n_cohort, seed, sites, traits=None):
        import popstatgensim as psg
        from popstatgensim import profiles

        sim = profiles.simulation(SBD.SIM)
        # the modified population profile is built directly, with the seed and size the
        # simulation profile would use (its release guard refuses a changed part)
        prof = sim.population_profile.modify(generations=gens, dispersal_history=hist)
        kw = {} if traits is None else {"traits": traits}
        n = sim.population_size(n_cohort)
        pop = prof.build(n, sim._seeds(seed, None, None)["population"], run=False,
                         genome=psg.GenomeMap.human_like(sites),
                         storage_options={"lazy_founders": True}, **kw)
        eps = prof.family.structures(n)
        assert sum(g for g, _ in eps) == gens, eps
        assert pop.structure.dispersal == eps[0][1].dispersal, "first epoch not in force"
        run0 = pop.run

        def run(n, recorders=None, **kw):
            if kw:                                   # the panmictic control: no epochs
                return run0(n, recorders=recorders, **kw)
            assert n == gens
            (g1, _), later = eps[0], eps[1:]
            run0(g1, recorders=recorders)
            for g, S in later:
                run0(g, structure=S, recorders=recorders)

        pop.run = run
        SBD.log(f"dispersal history: {[(g, S.dispersal) for g, S in eps]}")
        return sim, pop

    SBD.build = build
    sys.argv = [a.sbd] + rest
    SBD.main(rest)
    if "--out" in rest:
        import json

        out = rest[rest.index("--out") + 1]
        with open(os.path.join(out, "f6_dispersal.json"), "w") as fh:
            json.dump({"sbd": a.sbd, "sim": SBD.SIM, "generations": gens, "t_switch": a.t_switch,
                       "dispersal_history": hist}, fh, indent=1)


if __name__ == "__main__":
    main()
