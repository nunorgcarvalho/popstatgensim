"""The yearly mating model (`mating.YearlyMating`) against mating_model.tex and its prototype.

Reproduces the numerical checks of the model document's prototype (thesisMgr
notes/teaching/sims/explore/mating_model: checks.py, demog.py) with the psgs implementation:

1. ``rate``      yearly mating probability from equal weights (eq:weight-from-rate);
2. ``neutral``   mate correlation and mating probability by |z| at the product, neutral and kernel
                 individual terms (eq:neutral-scalar);
3. ``matrix``    a target cross-covariance of two variables (eq:B-from-C);
4. ``baseline``  probability of being mated by year (eq:mated-recurrence), full siblings by birth
                 spacing (eq:fs-prob) and expected offspring (eq:expected-offspring);
5. ``demog``     one generation under the prototype's demographic parameter set (demog.DEFAULT,
                 with age assortment): family sizes, separation and re-mating shares, sibling and
                 half-sibling counts, against the prototype run on the same inputs.

Checks 1-4 use the exact sampler (as the prototype) and the candidate sampler. Check 5 runs the
prototype too when ``--prototype DIR`` is given (else only psgs). Writes ``yearly_mating.json``.

    PYTHONPATH=src python validation/yearly_mating.py --out OUT [--prototype DIR] [--reps 5]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from popstatgensim.mating.yearly import Affinity, Candidates, YearlyMating, eta_from_rate, sample_matching

EXACT = Candidates(exact_below=10 ** 9)
CAND = Candidates(exact_below=0)


# -- 1. yearly mating probability -------------------------------------------------------------

def check_rate(rng, reps):
    rows = []
    for m in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        e = np.full(2000, eta_from_rate(m))
        row = {"m": m}
        for name, cand in (("exact", EXACT), ("candidates", CAND)):
            got = [(sample_matching(e, e, rng=rng, sweeps=4, candidates=cand)[0] >= 0).mean()
                   for _ in range(reps)]
            row[name] = float(np.mean(got))
            row[name + "_se"] = float(np.std(got, ddof=1) / np.sqrt(reps))
        rows.append(row)
    return rows


# -- 2. one matching variable -----------------------------------------------------------------

def check_neutral(rng, reps, n=4000):
    rows = []
    for beta in (0.5, 1.0, 2.0):
        rho = (np.sqrt(1 + 4 * beta ** 2) - 1) / (2 * beta)
        for name, g in (("product", 0.0), ("neutral", beta * rho), ("kernel", beta)):
            for sname, cand in (("exact", EXACT), ("candidates", CAND)):
                cs, lo, hi, rate = [], [], [], []
                for _ in range(reps):
                    zf, zm = rng.normal(size=n), rng.normal(size=n)
                    eta = eta_from_rate(0.3) + 0.25 * np.log(1 + g)
                    mf, _ = sample_matching(np.full(n, eta), np.full(n, eta), zf[:, None],
                                            zm[:, None], np.array([[beta]]), g / 2 * zf ** 2,
                                            g / 2 * zm ** 2, rng=rng, sweeps=6, candidates=cand,
                                            scale=False, names=("z",), widths=np.array([np.inf]))
                    ok = mf >= 0
                    cs.append(np.corrcoef(zf[ok], zm[mf[ok]])[0, 1])
                    lo.append(ok[np.abs(zf) < 0.5].mean())
                    hi.append(ok[np.abs(zf) > 1.5].mean())
                    rate.append(ok.mean())
                rows.append(dict(beta=beta, gamma=name, sampler=sname, rho_target=float(rho),
                                 corr=float(np.mean(cs)),
                                 corr_se=float(np.std(cs, ddof=1) / np.sqrt(reps)),
                                 rate=float(np.mean(rate)), rate_center=float(np.mean(lo)),
                                 rate_extreme=float(np.mean(hi))))
    return rows


# -- 3. two variables, target cross-covariance ------------------------------------------------

def check_matrix(rng, reps, n=4000):
    C = np.array([[0.5, 0.2], [0.1, 0.3]])
    aff = Affinity.cross_covariance(("a", "b"), C)
    B, Gf, Gm = aff.matrices()
    out = {"C_target": C.tolist()}
    for sname, cand in (("exact", EXACT), ("candidates", CAND)):
        acc, rate = [], []
        for _ in range(reps):
            zf, zm = rng.normal(size=(n, 2)), rng.normal(size=(n, 2))
            # scale=True: the pair term averages one, so the propensity alone sets the rate
            e = np.full(n, eta_from_rate(0.4))
            mf, _ = sample_matching(e, e, zf, zm, B, 0.5 * np.einsum("na,ab,nb->n", zf, Gf, zf),
                                    0.5 * np.einsum("na,ab,nb->n", zm, Gm, zm), rng=rng, sweeps=6,
                                    candidates=cand, scale=True, names=("a", "b"),
                                    widths=np.array([np.inf, np.inf]))
            ok = mf >= 0
            a, b = zf[ok], zm[mf[ok]]
            acc.append((a - a.mean(0)).T @ (b - b.mean(0)) / ok.sum())
            rate.append(ok.mean())
        out[sname] = {"C_sim": np.mean(acc, 0).tolist(), "rate": float(np.mean(rate))}
    return out


# -- 4. baseline regime -----------------------------------------------------------------------

def fs_by_spacing(mother, father, year, smax=20):
    order = np.lexsort((year, mother))
    om, of, ob = mother[order], father[order], year[order]
    tot, full = np.zeros(64), np.zeros(64)
    start = np.flatnonzero(np.r_[True, om[1:] != om[:-1]])
    end = np.r_[start[1:], om.size]
    for a, b in zip(start, end):
        for i in range(a, b):
            s = ob[i + 1:b] - ob[i]
            np.add.at(tot, np.minimum(s, 63), 1)
            np.add.at(full, np.minimum(s, 63), of[i + 1:b] == of[i])
    return tot, full


def check_baseline(rng, cand, N=8000):
    delta, m, nu = 0.03, 0.2, 0.25
    model = YearlyMating(age_window=(18, 45), propensity_first=(eta_from_rate(m),),
                         propensity_again=(eta_from_rate(m),), separation=(delta,),
                         fertility_level=nu, fertility_year_after_birth=1.0, size="free", candidates=cand)
    sex = (np.arange(N) % 2).astype(np.int8)
    out = model.simulate(sex, np.zeros(N), rng)
    chi_sim = out.year_stats[:, 2] / (N / 2)
    chi, c = [], 0.0
    for _ in chi_sim:
        c = c * (1 - delta) + (1 - c * (1 - delta)) * m
        chi.append(c)
    kids = np.bincount(out.mother, minlength=N)
    tot, full = fs_by_spacing(out.mother, out.father, out.birth_year)
    r = (1 - delta) * (1 - m)
    ci = m / (1 - r)
    fs = [dict(s=s, sim=float(full[s] / tot[s]), n=int(tot[s]),
               theory=float((1 - delta) ** s / (ci + (1 - ci) * r ** s)))
          for s in range(1, 21) if tot[s] > 200]
    return {"mated_prob": {"sim": chi_sim.tolist(), "theory": chi},
            "expected_offspring": {"sim": float(kids[sex == 0].mean()), "theory": float(nu * sum(chi))},
            "fs_prob": fs, "time": out.diagnostics["time_matching"]}


# -- 5. demographic parameter set --------------------------------------------------------------

DEFAULT = dict(m_peak=0.14, m_mode=24.0, m_width=0.45, m_again=0.10, eta_sd=0.6, sep_peak=0.035,
               sep_inf=0.012, fd_boost=0.8, h1=1.2, h2=0.35, h3=0.25, nu=0.30, male_shift=2.5,
               phi_sd=0.4)


def demog_tables(t=DEFAULT):
    """The prototype's demog.build curves (identical formulas)."""
    amin, amax = 16, 50
    ages = np.arange(amin, amax + 1)
    x = np.maximum(ages - amin + 0.5, 0.5) / (t["m_mode"] - amin)
    m_first = t["m_peak"] * np.exp(-np.log(x) ** 2 / (2 * t["m_width"] ** 2))
    m_again = t["m_again"] * np.where(ages < 40, 1.0, np.exp(-(ages - 40) / 4.0)) * (ages >= 18)
    m_again = np.maximum(m_again, 1e-6)
    d = np.arange(40)
    sep = t["sep_peak"] * (d / 4.0) * np.exp(1 - d / 4.0) + t["sep_inf"]
    fa = 1.0 / (1.0 + np.exp((ages - 40.0) / 2.5))
    fa[ages < 17] = 0.3
    fd = 1.0 + t["fd_boost"] * np.exp(-d / 2.0)
    fn = np.array([1.0, t["h1"], t["h2"]] + [t["h3"] * 0.8 ** i for i in range(9)])
    return dict(amin=amin, amax=amax, eta_first=eta_from_rate(m_first),
                eta_again=eta_from_rate(m_again), sep=sep, fa=fa, fd=fd, fn=fn)


def age_affinity(birth, sex, shift, gap_sd=3.5):
    """The prototype's age_setup: standardized (male-shifted) birth year, rho for the gap SD."""
    z = birth + np.where(sex == 1, shift, 0.0)
    s = z.std()
    rho = max(0.0, 1 - gap_sd ** 2 / (2 * s ** 2))
    beta = rho / (1 - rho ** 2)
    return beta, rho


def psgs_demog_model(birth, sex, t=DEFAULT, cand=None, **kw):
    tb = demog_tables(t)
    beta, rho = age_affinity(birth, sex, t["male_shift"])
    aff = Affinity.matrix("age", beta, beta * rho, beta * rho, standardize=True,
                          male_offset=t["male_shift"])
    return YearlyMating(age_window=(tb["amin"], tb["amax"]),
                        propensity_first=tuple(tb["eta_first"]), propensity_again=tuple(tb["eta_again"]),
                        propensity_sd=t["eta_sd"], male_age_shift=t["male_shift"],
                        separation=tuple(tb["sep"]), fertility_level=t["nu"],
                        fertility_by_age=tuple(tb["fa"]), fertility_by_pair_age=tuple(tb["fd"]),
                        fertility_by_parity=tuple(tb["fn"]), fecundity_sd=t["phi_sd"],
                        affinity=aff, size="free", scale="year",
                        candidates=cand if cand is not None else Candidates(), **kw)


def summarize(birth, sex, mother, father, year, n_mates, sep_log, form_log):
    """The prototype's demog.summarize on plain arrays (same formulas)."""
    N = birth.size
    om, of, ob = mother, father, year
    n = om.size
    pair = om.astype(np.int64) * N + of
    _, c_pair = np.unique(pair, return_counts=True)
    _, c_m = np.unique(om, return_counts=True)
    _, c_f = np.unique(of, return_counts=True)
    fs = int((c_pair * (c_pair - 1) // 2).sum())
    mhs = int((c_m * (c_m - 1) // 2).sum()) - fs
    phs = int((c_f * (c_f - 1) // 2).sum()) - fs
    Qm = (c_m * (c_m - 1)).sum() / (n * (n - 1))
    Qp = (c_f * (c_f - 1)).sum() / (n * (n - 1))
    s = dict(n_offspring=n, fs_per=2 * fs / n, mhs_per=2 * mhs / n, phs_per=2 * phs / n,
             half_share=(mhs + phs) / max(fs + mhs + phs, 1), Ne_over_N=4 / (Qm + Qp) / N,
             mu_pair=float(c_pair.mean()), var_pair=float(c_pair.var()))
    kids = np.bincount(om, minlength=N) + np.bincount(of, minlength=N)
    fem = sex == 0
    k = np.minimum(kids[fem], 4)
    pf = np.bincount(k, minlength=5) / fem.sum()
    for i in range(5):
        s[f"parity_f{i}"] = float(pf[i])
    s["tfr"] = float(kids[fem].mean())
    age_m = ob - birth[om]
    s["mac"] = float(age_m.mean())
    order = np.lexsort((ob, om))
    first = np.ones(n, bool)
    first[order[1:]] = om[order[1:]] != om[order[:-1]]
    s["mab1"] = float(age_m[first].mean())
    s["age_gap_mean"] = float((birth[om] - birth[of]).mean())
    s["age_gap_sd"] = float((birth[om] - birth[of]).std())

    def mpf(par, oth):
        pr = np.unique(np.stack([par, oth]), axis=1)
        _, c = np.unique(pr[0], return_counts=True)
        return float((c >= 2).mean())

    s["mpf_f"] = mpf(om, of)
    s["mpf_m"] = mpf(of, om)
    s["ever_mated_f"] = float((n_mates[fem] > 0).mean())
    s["mates_2plus_f"] = float((n_mates[fem] > 1).mean())
    _, inv_m, c_m2 = np.unique(om, return_inverse=True, return_counts=True)
    _, inv_f, c_f2 = np.unique(of, return_inverse=True, return_counts=True)
    _, inv_p, c_p = np.unique(np.stack([om, of]), axis=1, return_inverse=True, return_counts=True)
    inv_p = inv_p.ravel()
    s["any_half"] = float(((c_m2[inv_m] > c_p[inv_p]) | (c_f2[inv_f] > c_p[inv_p])).mean())
    s["only_child"] = float(((c_m2[inv_m] == 1) & (c_f2[inv_f] == 1)).mean())
    sl, fl = sep_log, form_log
    skey = sl[0] * N + sl[1]
    o = np.argsort(skey, kind="stable")
    skey_s, syear_s = skey[o], sl[2][o]
    key = om * N + of
    if skey_s.size:
        pos = np.minimum(np.searchsorted(skey_s, key), skey_s.size - 1)
        hit = skey_s[pos] == key
        gap_y = np.where(hit, syear_s[pos] - ob, 10 ** 6)
    else:
        gap_y = np.full(key.size, 10 ** 6)
    s["sep_by15"] = float(((gap_y >= 0) & (gap_y <= 15)).mean())
    s["sep_by6"] = float(((gap_y >= 0) & (gap_y <= 6)).mean())
    is_mother = np.zeros(N, bool)
    is_mother[om] = True
    f_sep, y_sep = sl[0], sl[2]
    sel = is_mother[f_sep] & ((y_sep - birth[f_sep]) < 45)
    y0 = fl[2].min() if fl.shape[1] else 0
    fkey = np.sort(fl[0] * 10 ** 4 + (fl[2] - y0))
    lo = f_sep[sel] * 10 ** 4 + (y_sep[sel] - y0)
    nxt = np.searchsorted(fkey, lo)
    nxt_c = np.minimum(nxt, max(fkey.size - 1, 0))
    ok = (fkey[nxt_c] // 10 ** 4 == f_sep[sel]) & (fkey[nxt_c] - lo <= 5) & (nxt < fkey.size)
    s["remate5"] = float(ok.mean()) if sel.any() else float("nan")
    second = np.zeros(n, bool)
    second[order[1:]] = (om[order[1:]] == om[order[:-1]]) & first[order[:-1]]
    prev = np.zeros(n, np.int64)
    prev[order[1:]] = ob[order[:-1]]
    s["int12"] = float((ob[second] - prev[second]).mean())
    return s


def founders(n, rng, birth_sd=6.0):
    sex = (np.arange(n) % 2).astype(np.int8)
    rng.shuffle(sex)
    birth = np.rint(rng.normal(0, birth_sd, n)).astype(np.int64)
    return sex, birth


def run_psgs_demog(seed, n, cand, **kw):
    rng = np.random.default_rng(seed)
    sex, birth = founders(n, rng)
    model = psgs_demog_model(birth.astype(float), sex, cand=cand, **kw)
    by = birth.astype(float)
    # z: the prototype's (male-shifted) birth year, written as age (minus the birth year) since
    # Affinity subtracts male_offset from the males' values: a male shift years older matches
    out = model.simulate(sex, by, rng, read=lambda name: -by)
    sep = out.pair_separated
    sl = np.stack([out.pair_female[sep], out.pair_male[sep], out.pair_ended[sep]])
    fl = np.stack([out.pair_female, out.pair_male, out.pair_formed])
    return summarize(birth, sex, out.mother, out.father, out.birth_year, out.n_mates, sl, fl)


def run_proto_demog(seed, n, path):
    sys.path.insert(0, path)
    import matesim as ms  # noqa: E402  (the prototype, reference only)
    import demog as dm    # noqa: E402

    rng = np.random.default_rng(seed)
    gen = ms.founders(n, rng, birth_sd=6.0)
    B, G, _ = dm.age_setup(gen, DEFAULT["male_shift"])
    p = dm.build({}, B=B, Gf=G, Gm=G, auto_norm="year")
    out = ms.simulate_generation(gen, p, rng)
    return summarize(gen.birth, gen.sex, out["mother"], out["father"], out["birth"],
                     out["n_mates"], out["sep_log"], out["form_log"])


def mean_se(rows):
    keys = rows[0].keys()
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float)
        out[k] = [float(np.nanmean(v)), float(np.nanstd(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=".")
    p.add_argument("--prototype", default=None)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--n_demog", type=int, default=6000)
    p.add_argument("--tag", default="")
    p.add_argument("--only", default=None, help="comma-separated subset of rate,neutral,matrix,baseline,demog")
    a = p.parse_args()
    only = None if a.only is None else set(a.only.split(","))
    rng = np.random.default_rng(7)
    R = {}
    t0 = time.time()
    if only is None or "rate" in only:
        R["rate"] = check_rate(rng, a.reps)
        print("rate", json.dumps(R["rate"]), f"{time.time() - t0:.0f}s", flush=True)
    if only is None or "neutral" in only:
        R["neutral"] = check_neutral(rng, a.reps)
        print("neutral", json.dumps(R["neutral"]), f"{time.time() - t0:.0f}s", flush=True)
    if only is None or "matrix" in only:
        R["matrix"] = check_matrix(rng, a.reps)
        print("matrix", json.dumps(R["matrix"]), flush=True)
    if only is None or "baseline" in only:
        R["baseline"] = {s: check_baseline(rng, c) for s, c in (("exact", EXACT), ("candidates", CAND))}
        print("baseline", json.dumps(R["baseline"]), f"{time.time() - t0:.0f}s", flush=True)
    if only is None or "demog" in only:
        D = {}
        for name, cand in (("psgs_exact", EXACT), ("psgs_candidates", Candidates())):
            D[name] = mean_se([run_psgs_demog(100 + r, a.n_demog, cand) for r in range(a.reps)])
            print(name, f"{time.time() - t0:.0f}s", flush=True)
        if a.prototype:
            D["prototype"] = mean_se([run_proto_demog(100 + r, a.n_demog, a.prototype)
                                      for r in range(a.reps)])
        R["demog"] = D
    R["seconds"] = time.time() - t0
    path = f"{a.out}/yearly_mating{'_' + a.tag if a.tag else ''}.json"
    with open(path, "w") as f:
        json.dump(R, f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
