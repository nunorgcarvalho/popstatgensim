"""Realized relatedness and IBD segment sharing by relationship type, against Hill & Weir (2011).

Designed pedigrees (``Population.from_pedigree`` with ``copies: n``) give n disjoint families
with independent founders. In each family one pair of relatives of a given type is read from the
simulator's exact IBD record on the default human-like map (``GenomeMap.human_like``, 22
autosomes, 35.6 Morgans, no sex-specific maps), no traits.

Relationship types are pairs reached from a common ancestor by ``u`` and ``v`` meioses (``u = 0``:
the ancestor itself, a lineal pair); ``half`` means one common ancestor instead of a couple.

Theory (Haldane map, no interference; exact, computed here by an independent two-locus
enumeration over the meioses of the two descent lines, no simulation):

* mean of the relatedness R (proportion IBD, ``R = sum of haplotype-segment cM / (2 L)``);
* SD of R, which is Hill & Weir's variance of actual relationship (their closed forms for
  siblings, half siblings, lineal pairs, avuncular and first cousins are checked against it);
* the expected number of haplotype IBD segments of at least ``t`` cM and their expected total
  length: each of ``A`` ancestral haplotypes (2 per common ancestor) shared through ``m = u + v``
  meioses starts a segment with probability ``2^-m`` at a chromosome start and at rate ``m 2^-m``
  per Morgan elsewhere, and ends at rate ``m`` per Morgan (or at the chromosome end).

Interference reference (``--nu``): the same pedigrees with the meiosis replaced, inside this
script only, by a gamma-renewal chiasma process of shape ``nu`` (Sturt / McPeek-Speed model;
``nu = 1`` is Haldane's, and is checked against the exact theory) thinned by 1/2 per gamete, at
the same map length. It sizes what the missing crossover interference changes; the library
itself has no interference.

Run ``PYTHONPATH=src python validation/ibd_by_relationship.py --size toy`` (seconds) or
``--size full`` (10^4 pairs per type, plus the interference sweep; about an hour on 4 cores).
"""

from __future__ import annotations

import math
import time

import numpy as np

from _common import Check, finish, parse_args, set_threads

# -- relationship types ----------------------------------------------------------------------
# name: (u, v, half)
TYPES = {
    "full siblings": (1, 1, False),
    "half siblings": (1, 1, True),
    "grandparent-grandchild": (0, 2, False),
    "avuncular": (1, 2, False),
    "half avuncular": (1, 2, True),
    "first cousins": (2, 2, False),
    "half first cousins": (2, 2, True),
    "first cousins once removed": (2, 3, False),
    "half first cousins once removed": (2, 3, True),
    "second cousins": (3, 3, False),
    "half second cousins": (3, 3, True),
    "second cousins once removed": (3, 4, False),
    "third cousins": (4, 4, False),
    "third cousins once removed": (4, 5, False),
    "half third cousins once removed": (4, 5, True),
    "half fourth cousins once removed": (5, 6, True),
    "fourth cousins": (5, 5, False),
    "fourth cousins once removed": (5, 6, False),
    "half fourth cousins": (5, 5, True),
    "fifth cousins": (6, 6, False),
    "eighth cousins": (9, 9, False),
}
THRESHOLDS = (2.0, 3.0, 4.0, 7.0, 40.0)
THRESHOLDS_MAIN = (2.0, 3.0, 4.0, 7.0)   # theory checks and tables; 40 cM only for the published comparison
SIZES = {"toy": dict(copies=300, chunk=300, types=["full siblings", "half siblings", "first cousins",
                                                   "second cousins"], nus=(4.0,), nu_copies=300),
         "full": dict(copies=10000, chunk=2500, types=list(TYPES), nus=(1.0, 2.0, 4.0, 6.0, 8.0, 12.0),
                      nu_copies=10000)}
N_SITES = 2200   # sites of the human-like map; segments live on the tick axis, not the sites


def design(u: int, v: int, half: bool, copies: int) -> tuple[dict, str, str]:
    """A ``psgs.pedigree/1`` spec of one pair and the ids of its two members."""
    ind = [{"id": "F1", "generation": 0}, {"id": "F2", "generation": 0}]
    if half:
        ind.append({"id": "F3", "generation": 0})

    def line(tag, k, mother_pair):
        ids, prev = [], None
        for i in range(1, k + 1):
            if i == 1:
                mo, fa = mother_pair
            else:
                sp = f"{tag}s{i}"
                ind.append({"id": sp, "generation": i - 1})
                mo, fa = (prev, sp) if i % 2 else (sp, prev)
            cid = f"{tag}{i}"
            ind.append({"id": cid, "generation": i, "mother": mo, "father": fa})
            ids.append(cid)
            prev = cid
        return prev

    # sexes: F1 mother of A's line start; line parents alternate so each child has both sexes
    a_end = line("a", u, ("F1", "F2")) if u else "F1"
    b_end = line("b", v, ("F1", "F3" if half else "F2"))
    spec = {"schema": "psgs.pedigree/1", "individuals": ind, "copies": copies}
    return spec, a_end, b_end


def n_founders(u, v, half):
    return 2 + int(half) + max(u - 1, 0) + max(v - 1, 0)


# -- exact Haldane theory --------------------------------------------------------------------
def _line_moments(k: int, both: bool, r: float) -> np.ndarray:
    """M[h, h'] = P(the line's end carries ancestral haplotype h at locus x and h' at locus y),
    for a descent line of ``k`` individuals from a couple (haplotypes 0,1 of the first parent,
    2,3 of the second; ``both=False`` drops the second parent's), recombination fraction ``r``
    between the loci. ``k = 0`` is the first parent itself."""
    if k == 0:
        M = np.zeros((4, 4))
        M[:2, :2] = 1.0
        return M
    # state arrays over all outcomes of the meioses so far; labels -1 = not an ancestral hap
    w = np.ones(1)
    lx = [np.zeros(1, int), np.zeros(1, int)]
    ly = [np.zeros(1, int), np.zeros(1, int)]

    def gamete(w, sx_lab_x, sx_lab_y):
        # sx_lab_x[s], sx_lab_y[s]: label at x / y on the parent's strand s; returns arrays over
        # the 4 outcomes (s, c): (weights factor, label x, label y)
        out = []
        for s in (0, 1):
            for c in (0, 1):
                out.append((0.5 * (r if c else 1 - r), sx_lab_x[s], sx_lab_y[s ^ c]))
        return out

    # first individual: hap 0 from parent 1, hap 1 from parent 2
    parts1 = gamete(w, [np.zeros(1, int), np.ones(1, int)], [np.zeros(1, int), np.ones(1, int)])
    parts2 = (gamete(w, [np.full(1, 2), np.full(1, 3)], [np.full(1, 2), np.full(1, 3)]) if both
              else [(1.0, np.full(1, -1), np.full(1, -1))])
    W, X0, Y0, X1, Y1 = [], [], [], [], []
    for p1 in parts1:
        for p2 in parts2:
            W.append(p1[0] * p2[0]), X0.append(p1[1]), Y0.append(p1[2])
            X1.append(p2[1]), Y1.append(p2[2])
    w = np.array(W)
    lx = [np.concatenate([x for x in X0]), np.concatenate([x for x in X1])]
    ly = [np.concatenate([x for x in Y0]), np.concatenate([x for x in Y1])]
    for _ in range(k - 1):      # next individual: hap 0 from this one, hap 1 from an outsider
        ws, nx0, ny0 = [], [], []
        for s in (0, 1):
            for c in (0, 1):
                ws.append(w * 0.5 * (r if c else 1 - r))
                nx0.append(lx[s])
                ny0.append(ly[s ^ c])
        w = np.concatenate(ws)
        lx = [np.concatenate(nx0), np.full(w.size, -1)]
        ly = [np.concatenate(ny0), np.full(w.size, -1)]
    M = np.zeros((4, 4))
    for h in range(4):
        cx = (lx[0] == h) | (lx[1] == h)
        for g in range(4):
            cy = (ly[0] == g) | (ly[1] == g)
            M[h, g] = float(w[cx & cy].sum())
    return M


def covariance_curve(u: int, v: int, half: bool, d: np.ndarray) -> np.ndarray:
    """C(d) = Cov(R(x), R(x + d)) for loci d Morgans apart (Haldane), R(x) the local relatedness."""
    mean = None
    out = np.empty(d.size)
    for q, dd in enumerate(d):
        r = 0.5 * (1.0 - math.exp(-2.0 * dd))
        MA = _line_moments(u, True, r)
        MB = _line_moments(v, not half, r)
        if mean is None:
            A0, B0 = _line_moments(u, True, 0.0), _line_moments(v, not half, 0.0)
            mean = 0.5 * float(sum(A0[h, h] * B0[h, h] for h in range(4)))
        out[q] = 0.25 * float((MA * MB).sum()) - mean ** 2
    return out


def theory_moments(u: int, v: int, half: bool, chrom_cm) -> dict:
    """Exact mean and SD of R on chromosomes of the given lengths (cM), no interference."""
    l = np.asarray(chrom_cm, float) / 100.0
    L = l.sum()
    grid = np.linspace(0.0, l.max(), 90)
    # C is smooth in d; interpolate on a fine grid (Gauss-free: trapezoid on 4000 points)
    C = covariance_curve(u, v, half, grid)
    var = 0.0
    for li in l:
        dd = np.linspace(0.0, li, 4001)
        var += 2.0 * np.trapezoid((li - dd) * np.interp(dd, grid, C), dd)
    mean = 0.5 * 2.0 ** -(u + v) * (4 if not half else 2) if u > 0 else 2.0 ** -(v)
    return {"mean": mean, "sd": math.sqrt(var) / L}


def hill_weir_sd(kind: str, chrom_cm) -> float:
    """Hill & Weir (2011, Box 1) closed forms (their phi_n), whole genome = chromosomes weighted
    by l_i^2 / L^2. kinds: fs, hs, gp, av, c1."""
    l = np.asarray(chrom_cm, float) / 100.0
    L = l.sum()

    def phi(n, x):
        if n == 0:
            return 0.0
        r = np.arange(1, n + 1)
        comb = np.array([math.comb(n, int(k)) for k in r], float)
        return (0.25 ** n / (2 * x * x)) * float(np.sum(comb * (2 * r * x - 1 + np.exp(-2 * r * x)) / r ** 2))

    f = {"fs": lambda x: 2 * phi(2, x) - phi(1, x),
         "hs": lambda x: phi(2, x) - 0.5 * phi(1, x),
         "gp": lambda x: 0.25 * phi(1, x),
         "av": lambda x: 2 * phi(3, x) - phi(2, x) + phi(1, x) / 8,
         "c1": lambda x: 2 * phi(4, x) - phi(3, x) + 0.375 * phi(2, x) - 0.125 * phi(1, x)}[kind]
    return math.sqrt(sum(li * li * f(li) for li in l)) / L


def theory_segments(u: int, v: int, half: bool, chrom_cm, t: float) -> dict:
    """Expected number and total length (cM) of haplotype IBD segments of at least ``t`` cM."""
    m = u + v
    A = 2 * (1 if u == 0 or half else 2)
    cnt = tot = 0.0
    for lc in np.asarray(chrom_cm, float):
        l = lc / 100.0                      # Morgans
        tt = t / 100.0
        if l < tt:
            continue
        x = np.linspace(0.0, l - tt, 20001)       # start positions able to reach tt
        s = l - x
        ok_cnt = math.exp(-m * tt)
        e_len = tt * ok_cnt + (math.exp(-m * tt) - np.exp(-m * s)) / m
        cnt_x = np.full_like(x, ok_cnt)
        w0 = 1.0
        wi = m
        cnt += 2.0 ** -m * (w0 * cnt_x[0] + wi * np.trapezoid(cnt_x, x))
        tot += 2.0 ** -m * (w0 * e_len[0] + wi * np.trapezoid(e_len, x)) * 100.0
    return {"count": A * cnt, "length_cm": A * tot}


# -- interference reference meiosis (script-local) ---------------------------------------------
_KERNEL = None


def _interference_kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import numba as nb

    @nb.njit(cache=True)
    def draw(chrom_ticks, tpm, nu, n_gametes, seed, start, counts, buf):
        np.random.seed(seed)
        n_c = chrom_ticks.size - 1
        lam = 2.0 * nu                      # gamma rate: chiasma density 2 per Morgan
        k = 0
        for g in range(n_gametes):
            start[g] = np.random.randint(0, 2)
            n0 = k
            for c in range(n_c):
                if c > 0 and np.random.randint(0, 2) == 1:
                    buf[k] = chrom_ticks[c]
                    k += 1
                l = (chrom_ticks[c + 1] - chrom_ticks[c]) / tpm
                # equilibrium start: Erlang(j) with j uniform on 1..nu (integer nu)
                j = np.random.randint(1, int(nu) + 1)
                pos = np.random.gamma(j, 1.0 / lam)
                while pos < l:
                    if np.random.random() < 0.5:     # chiasma is in this gamete's chromatid
                        t = chrom_ticks[c] + max(1, int(pos * tpm))
                        t = min(t, chrom_ticks[c + 1] - 1)
                        buf[k] = t
                        k += 1
                    pos += np.random.gamma(nu, 1.0 / lam)
            # sort this gamete's switches (boundaries precede crossovers within a chromosome)
            seg = buf[n0:k]
            seg.sort()
            # cancel coincident pairs
            w = n0
            i = n0
            while i < k:
                if i + 1 < k and buf[i] == buf[i + 1]:
                    i += 2
                else:
                    buf[w] = buf[i]
                    w += 1
                    i += 1
            k = w
            counts[g] = k - n0
        return k

    _KERNEL = draw
    return draw


def make_interference_draw(nu: float, seed0: int):
    from popstatgensim.genome.transmission import Transmission

    kern = _interference_kernel()
    state = {"n": 0}

    def draw_transmission(map, n_gametes, rng, parent_sex=None):
        seed = int(rng.integers(0, 2 ** 31 - 1))
        start = np.zeros(n_gametes, np.uint8)
        counts = np.zeros(n_gametes, np.int64)
        cap = int(n_gametes * (map.n_chrom + 4 * map.morgans * 2 + 60))
        buf = np.zeros(cap, np.uint32)
        k = kern(np.asarray(map.chrom_ticks, np.int64), float(map.ticks_per_morgan), float(nu),
                 n_gametes, seed, start, counts, buf)
        off = np.zeros(n_gametes + 1, np.int64)
        np.cumsum(counts, out=off[1:])
        return Transmission(start, off, buf[:k].copy())

    return draw_transmission


# -- simulation --------------------------------------------------------------------------------
def simulate_type(name, copies, chunk, seed, nu=None, thresholds=THRESHOLDS):
    """Per-pair measurements over ``copies`` families (chunks of ``chunk`` families)."""
    import popstatgensim as psg
    from popstatgensim.cohort import relatedness as R

    u, v, half = TYPES[name]
    genome = psg.GenomeMap.human_like(N_SITES, 22)
    L_cm = float(np.asarray(genome.chrom_cm).sum())
    out = {"R": [], "n_any": []}
    for t in thresholds:
        out[f"n{t:g}"] = []
        out[f"len{t:g}"] = []
    seg_len = {t: [] for t in thresholds}
    done, ci = 0, 0
    patch = None
    if nu is not None:
        import popstatgensim.genome.store as store

        patch = store.draw_transmission
        store.draw_transmission = make_interference_draw(nu, seed)
    try:
        while done < copies:
            n = min(chunk, copies - done)
            spec, a_end, b_end = design(u, v, half, n)
            nf = n * n_founders(u, v, half)
            pop = psg.Population.from_pedigree(
                spec, genome, psg.founders.Independent(n=nf, afs=np.full(N_SITES, 0.5)),
                seed=seed * 1000 + ci)
            from popstatgensim.simulation.designed import read_pedigree
            ped_ids = read_pedigree(spec)
            role = np.asarray(ped_ids.role)
            ra, rb = ped_ids.role_ids.index(a_end), ped_ids.role_ids.index(b_end)
            fam = np.asarray(ped_ids.family)
            ia = np.flatnonzero(role == ra)
            ib = np.flatnonzero(role == rb)
            ia, ib = ia[np.argsort(fam[ia])], ib[np.argsort(fam[ib])]
            idx = np.concatenate([ia, ib])
            seg = R.ibd_segments_among(pop, idx, min_cm=0.0)
            fam_of = {int(g): k for k, g in enumerate(ia)}
            fam_of.update({int(g): k for k, g in enumerate(ib)})
            # rows are all same-family pairs (a, b): families are independent
            f = np.array([fam_of[int(x)] for x in seg.i]) if seg.n else np.zeros(0, int)
            ln = seg.length_cm
            out["R"].append(np.bincount(f, weights=ln, minlength=n) / (2 * L_cm))
            out["n_any"].append(np.bincount(f, minlength=n))
            for t in thresholds:
                k = ln >= t
                out[f"n{t:g}"].append(np.bincount(f[k], minlength=n))
                out[f"len{t:g}"].append(np.bincount(f[k], weights=ln[k], minlength=n))
                seg_len[t].append(ln[k])
            done += n
            ci += 1
    finally:
        if patch is not None:
            import popstatgensim.genome.store as store

            store.draw_transmission = patch
    res = {k: np.concatenate(x) for k, x in out.items()}
    res["seg_len"] = {t: np.concatenate(x) for t, x in seg_len.items()}
    res["L_cm"] = L_cm
    res["chrom_cm"] = np.asarray(genome.chrom_cm, float)
    return res


def copies_for(name: str, base: int) -> int:
    """More families for the far relatives, whose sharing is rare (m = u + v meioses)."""
    u, v, half = TYPES[name]
    m = u + v
    return base * (1 if m <= 10 else 3 if m <= 12 else 10) if base >= 5000 else base


def sd_se(x):
    x = np.asarray(x, float)
    n = x.size
    sd = x.std(ddof=1)
    k = ((x - x.mean()) ** 4).mean() / max(x.var() ** 2, 1e-300)
    return sd, sd * math.sqrt(max(k - 1, 0.0) / (4 * n))


def _extra_args():
    """--types (comma list of type names), --nus (comma list, 0 for none), --copies, removed from argv."""
    import argparse
    import sys

    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--types", default=None)
    p.add_argument("--nus", default=None)
    p.add_argument("--copies", type=int, default=None)
    a, rest = p.parse_known_args()
    sys.argv[1:] = rest
    return a


def main():
    ex = _extra_args()
    args = parse_args(__doc__.split("\n")[0], {"toy": 1, "full": 1})
    set_threads(args.threads)
    t0 = time.time()
    size = dict(SIZES[args.size])
    if ex.types:
        size["types"] = [t.strip() for t in ex.types.split(",")]
    if ex.nus is not None:
        size["nus"] = tuple(float(x) for x in ex.nus.split(",") if float(x) > 0)
    if ex.copies:
        size["copies"] = size["nu_copies"] = ex.copies
    checks, extra = [], {"types": {}, "interference": {}}
    sims = {}
    for name in size["types"]:
        u, v, half = TYPES[name]
        s = simulate_type(name, copies_for(name, size["copies"]), size["chunk"], args.seed)
        sims[name] = s
        th = theory_moments(u, v, half, s["chrom_cm"])
        n = s["R"].size
        sd, sdse = sd_se(s["R"])
        title = "Relatedness R: mean and SD by type (Haldane theory, exact)"
        checks.append(Check(title, f"{name} mean", th["mean"], float(s["R"].mean()),
                            sd / math.sqrt(n), note=f"{n} pairs"))
        checks.append(Check(title, f"{name} SD", th["sd"], sd, sdse, note=f"{n} pairs"))
        row = {"n_pairs": n, "p0": float((s["n_any"] > 0).mean()), "mean": float(s["R"].mean()), "sd": sd, "sd_se": sdse,
               "theory": th, "p_any": float((s["n_any"] > 0).mean())}
        for t in THRESHOLDS:
            ts = theory_segments(u, v, half, s["chrom_cm"], t)
            if t not in THRESHOLDS_MAIN:
                row[f"p{t:g}"] = float((s[f"n{t:g}"] > 0).mean())
                continue
            nt = s[f"n{t:g}"]
            checks.append(Check(f"Segments of at least {t:g} cM: mean number per pair",
                                name, ts["count"], float(nt.mean()),
                                float(nt.std(ddof=1) / math.sqrt(n)),
                                atol=0.02 * ts["count"] if ts["count"] > 0 else 1e-4))
            row[f"p{t:g}"] = float((nt > 0).mean())
            sl = s["seg_len"][t]
            if sl.size >= 30 and ts["count"] > 0:
                checks.append(Check(f"Mean length (cM) of segments of at least {t:g} cM", name,
                                    ts["length_cm"] / ts["count"], float(sl.mean()),
                                    float(sl.std(ddof=1) / math.sqrt(sl.size)),
                                    note=f"{sl.size} segments"))
            row[f"count{t:g}"] = float(nt.mean())
            row[f"count{t:g}_theory"] = ts["count"]
            row[f"meanlen{t:g}"] = (float(s["seg_len"][t].mean()) if s["seg_len"][t].size
                                    else math.nan)
        extra["types"][name] = row
    # published probabilities of sharing (Williams 2026, HGG Advances; Ped-sim with interference and
    # sex-specific maps on a 3346 cM sex-averaged genome; the map here has 3560 cM). Percent.
    published = [("third cousins", 0, 98.5), ("fifth cousins", 0, 32.7), ("eighth cousins", 0, 0.961),
                 ("fourth cousins once removed", 0, 51.3), ("half fourth cousins", 0, 48.4),
                 ("second cousins once removed", 0, 99.93), ("half second cousins", 0, 99.84),
                 ("fourth cousins once removed", 3, 40.9), ("fourth cousins once removed", 7, 28.8),
                 ("half fourth cousins", 3, 39.2), ("half fourth cousins", 7, 28.2),
                 ("fourth cousins", 7, 48.5), ("half third cousins once removed", 7, 47.9),
                 ("second cousins", 40, 55.1), ("half first cousins once removed", 40, 65.0),
                 ("first cousins", 40, 99.71), ("half avuncular", 40, 99.92)]
    for name, t, pub in published:
        if name in sims:
            key = "n_any" if t == 0 else f"n{t:g}"
            x = sims[name][key] > 0
            p_ = float(x.mean())
            checks.append(Check("P(at least one segment of at least t cM), percent: published "
                                "(Ped-sim, interference, sex-specific maps) against this simulator "
                                "(Haldane)", f"{name}, t = {t:g}" if t else f"{name}, any length",
                                pub, 100 * p_, 100 * math.sqrt(p_ * (1 - p_) / x.size),
                                kind="info", note=f"{x.size} pairs"))
    # closed forms of Hill & Weir against the exact enumeration
    for kind, name in (("fs", "full siblings"), ("hs", "half siblings"),
                       ("gp", "grandparent-grandchild"), ("av", "avuncular"),
                       ("c1", "first cousins")):
        if name in sims:
            u, v, half = TYPES[name]
            th = theory_moments(u, v, half, sims[name]["chrom_cm"])
            checks.append(Check("Hill & Weir closed form against the exact enumeration (SD of R)",
                                name, hill_weir_sd(kind, sims[name]["chrom_cm"]), th["sd"], 1e-3,
                                atol=1e-4, z_tol=1e9))
    # interference sizing
    for nu in size["nus"]:
        for name in size["types"]:
            u, v, half = TYPES[name]
            ref = sims[name]
            s = simulate_type(name, copies_for(name, size["nu_copies"]), size["chunk"], args.seed + 7, nu=nu)
            sd, sdse = sd_se(s["R"])
            sd0, sd0se = sd_se(ref["R"])
            th = theory_moments(u, v, half, s["chrom_cm"])
            ratio = sd / sd0
            r_se = ratio * math.hypot(sdse / sd, sd0se / sd0)
            if nu == 1.0:
                checks.append(Check("Reference meiosis at nu = 1 (Haldane) against exact theory",
                                    f"{name} SD", th["sd"], sd, sdse))
            else:
                checks.append(Check(f"Interference nu = {nu:g}: SD of R relative to the "
                                    "simulator (no interference)", name, 1.0, ratio, r_se,
                                    kind="info"))
            e = {"sd": sd, "sd_se": sdse, "sd_ratio": ratio, "sd_ratio_se": r_se,
                 "mean": float(s["R"].mean())}
            for t in (0.0,) + THRESHOLDS:
                key = "n_any" if t == 0.0 else f"n{t:g}"
                e[f"p{t:g}"] = float((s[key] > 0).mean())
            extra["interference"].setdefault(str(nu), {})[name] = e
    header = (f"Human-like map ({N_SITES} sites, 22 autosomes, 35.6 Morgans, sex-averaged, "
              f"Haldane meiosis); {size['copies']} families per type; interference sweep "
              f"nu in {list(size['nus'])}, {size['nu_copies']} families per type.")
    finish("ibd_by_relationship", args, checks, header=header, extra=extra, t0=t0)


if __name__ == "__main__":
    main()
