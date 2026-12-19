"""Analytic founder IBD: expected IBD segments by length band between demes of a coalescent history.

For two haplotypes sampled in demes r and s at time 0 of an msprime history, let f_rs(t) be the
density of their coalescence time t (generations). A segment whose two haplotypes coalesce t
generations ago is ended by crossovers on either lineage, about 2t per Morgan, so its length is
about exponential with rate lambda = 2t (Palamara et al. 2012, AJHG 91:809). The expected number
of segments per Morgan with length in [u, v) (Morgans) is then

    b_rs(u, v) = integral f_rs(t) * lambda * (exp(-lambda u) - exp(-lambda v)) dt,  lambda = 2 (t + R),

and the expected fraction of the genome they cover is

    c_rs(u, v) = integral f_rs(t) * ((1 + lambda u) exp(-lambda u) - (1 + lambda v) exp(-lambda v)) dt.

``R`` (``t_offset``) is the number of generations between the haplotypes that are compared and the
sampled history: 0 for the founders themselves; the run-in length for present-day descendants of
the founders, whose segments are also cut by the run-in's meioses. On a chromosome of finite
length G the count of segments at least x long is ``(1 + lambda (G - x)) exp(-lambda x)`` (x <= G),
which adds the two chromosome-end segments; ``genome_cm`` switches to that form.

f_rs(t) comes from msprime's demography debugger (`coalescence_rate_trajectory`): the rate r(t) of
the not-yet-coalesced pair and the probability p(t) of not having coalesced, f = r p, exact for a
piecewise-constant history between the steps. Inside each step the density is r_k p_k
exp(-r_k (t - t_k)), integrated by Gauss-Legendre nodes.

What is approximate: the exponential length given t (it ignores recombinations whose lineage
coalesces back into the same ancestor, which lengthens true segments a little, and segments
being cut where the coalescence time changes but the ancestor does not); continuous time; and,
with ``t_offset``, the run-in's meioses taken as exactly ``R`` per lineage. A pair of diploid
people has four haplotype pairs, so per person pair multiply by 4 (`FounderIBD.per_person_pair`).

F_ST between demes (`deme_fst`) uses the mean coalescence times of the same history: Hudson's
F_ST_rs = 1 - (T_rr + T_ss) / (2 T_rs).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["DEFAULT_BANDS_CM", "CoalescenceDensities", "FounderIBD", "coalescence_densities",
           "band_ibd", "founder_ibd", "deme_fst", "expected_pair_ibd"]

#: The length bands of the structure targets (cM): 2-4, 4-6, 6-10, 10+.
DEFAULT_BANDS_CM: tuple = ((2.0, 4.0), (4.0, 6.0), (6.0, 10.0), (10.0, np.inf))


def _demography(history):
    """An msprime ``Demography`` from a Demography, a demes Graph, or a demes YAML path."""
    import msprime

    if isinstance(history, msprime.Demography):
        return history
    if isinstance(history, (str, bytes)) or hasattr(history, "__fspath__"):
        import demes

        return msprime.Demography.from_demes(demes.load(history))
    return msprime.Demography.from_demes(history)


def _sampled_populations(dem, populations):
    if populations is not None:
        names = [dem[p].name for p in populations]
    else:
        names = [p.name for p in dem.populations
                 if p.initial_size > 0 and p.default_sampling_time in (None, 0)
                 and getattr(p, "initially_active", True) is not False]
    if not names:
        raise ValueError("no sampled populations: pass populations=")
    return names


def _time_grid(t_max: float, dt: float, dt_far: float) -> np.ndarray:
    """Step edges: ``dt`` apart up to 200 generations, then growing to at most ``dt_far``."""
    near = np.arange(0.0, min(200.0, t_max), dt)
    if t_max <= 200.0:
        return np.append(near, t_max)
    far, t, step = [], 200.0, dt
    while t < t_max:
        far.append(t)
        step = min(step * 1.05, dt_far)
        t += step
    return np.append(np.concatenate([near, far]), t_max)


@dataclass
class CoalescenceDensities:
    """Pairwise coalescence-time densities of the sampled demes, as quadrature nodes.

    Attributes
    ----------
    populations : list of str
        The K sampled demes, in order.
    t : (m,) float
        Quadrature nodes (generations before the sampled time).
    f_w : (K, K, m) float
        Density times quadrature weight at each node: ``sum(g(t) * f_w[r, s])`` approximates
        ``integral g(t) f_rs(t) dt`` over ``[0, t_max]``. Symmetric in r, s.
    uncoalesced : (K, K) float
        Probability that the pair has not coalesced by ``t_max``.
    t_max : float
    """

    populations: list
    t: np.ndarray
    f_w: np.ndarray
    uncoalesced: np.ndarray
    t_max: float

    def to_dict(self) -> dict:
        return {"populations": list(self.populations), "t_max": self.t_max,
                "uncoalesced": self.uncoalesced.tolist(),
                "mass_by_pair": self.f_w.sum(-1).tolist()}


def coalescence_densities(history, populations=None, *, t_max: float | None = None,
                          min_length_cm: float = 1.0, dt: float = 1.0, dt_far: float = 10.0,
                          nodes: int = 4, validate_steps: bool = False,
                          method: str = "debugger") -> CoalescenceDensities:
    """Coalescence-time densities f_rs(t) for every pair of sampled demes, from msprime's
    demography debugger.

    Parameters
    ----------
    history : msprime.Demography, demes.Graph or path to a demes YAML file
    populations : list of deme names or ids, optional
        The demes the haplotypes are sampled from (default: every deme with a positive size that
        is sampled at time 0).
    t_max : float, optional
        Last generation integrated. Default: 30 / (2 * min_length), past which
        ``exp(-2 t u)`` is below 1e-13 for every band starting at ``min_length_cm``.
    min_length_cm : float
        Shortest band start the densities are meant for (sets the default ``t_max``).
    dt, dt_far : float
        Step width up to 200 generations, and the largest step beyond.
    nodes : int
        Gauss-Legendre nodes per step.
    validate_steps : bool
        msprime's double-step check (four times the work).
    method : {"debugger", "pair_chain"}
        ``"debugger"``: msprime's ``coalescence_rate_trajectory``, whose state space grows as
        ``3^D`` with ``D`` demes (minutes per pair at nine demes). ``"pair_chain"``: the same
        continuous-time model as a chain on the ordered pairs of demes of two lineages (``D^2``
        states; `_pair_chain_densities`), with sizes held at each step's midpoint; seconds at
        any number of demes. The debugger holds each step's starting rate, so under fast
        growth and in the wide steps past 200 generations it is off by up to about 1 percent;
        the pair chain is within 1e-4 of itself at half the step.
    """
    dem = _demography(history)
    names = _sampled_populations(dem, populations)
    K = len(names)
    if t_max is None:
        t_max = 30.0 / (2.0 * min_length_cm / 100.0)
    edges = _time_grid(float(t_max), dt, dt_far)
    if method == "pair_chain":
        return _pair_chain_densities(dem, names, edges, nodes, float(t_max))
    if method != "debugger":
        raise ValueError(f"method must be 'debugger' or 'pair_chain', got {method!r}")
    dbg = dem.debug()
    x, w = np.polynomial.legendre.leggauss(nodes)
    lo, hi = edges[:-1], edges[1:]
    h = hi - lo
    tau = (lo[:, None] + 0.5 * h[:, None] * (x[None, :] + 1.0))            # (steps, nodes)
    wq = 0.5 * h[:, None] * w[None, :]
    f_w = np.zeros((K, K, tau.size))
    unco = np.zeros((K, K))
    for a in range(K):
        for b in range(a, K):
            lin = {names[a]: 2} if a == b else {names[a]: 1, names[b]: 1}
            rate, p = dbg.coalescence_rate_trajectory(edges, lin,
                                                      double_step_validation=validate_steps)
            rate = np.nan_to_num(np.asarray(rate, float))
            p = np.asarray(p, float)
            r, pk = rate[:-1, None], p[:-1, None]
            dens = r * pk * np.exp(-r * (tau - lo[:, None]))
            f_w[a, b] = f_w[b, a] = (dens * wq).ravel()
            unco[a, b] = unco[b, a] = p[-1]
    return CoalescenceDensities(names, tau.ravel(), f_w, unco, float(t_max))


def _pair_chain_densities(dem, names, edges, nodes: int, t_max: float) -> CoalescenceDensities:
    """Pair coalescence densities from the two-lineage chain over ordered pairs of demes.

    Epochs come from msprime's demography debugger (sizes, growth rates, migration matrices);
    at each epoch's start, population splits and mass migrations move lineages. Within a step
    of the time grid (epoch starts added to it), every size is held at the step's midpoint and
    the chain is solved by matrix exponentials; the density at a node is the probability of
    being in a same-deme pair times that deme's coalescence rate ``1 / (2 N)``.
    """
    try:            # tiny matrices: BLAS threads only add overhead (100x on a busy node)
        from threadpoolctl import threadpool_limits

        with threadpool_limits(1):
            return _pair_chain_run(dem, names, edges, nodes, t_max)
    except ImportError:
        return _pair_chain_run(dem, names, edges, nodes, t_max)


def _pair_chain_run(dem, names, edges, nodes: int, t_max: float) -> CoalescenceDensities:
    from scipy.linalg import expm

    dbg = dem.debug()
    pops = [p.name for p in dem.populations]
    D = len(pops)
    idx = {n: k for k, n in enumerate(pops)}
    starts = [e.start_time for e in dbg.epochs if 0 < e.start_time < t_max]
    edges = np.unique(np.concatenate([edges, starts]))
    x, w = np.polynomial.legendre.leggauss(nodes)
    S = D * D

    def epoch_at(t):
        for e in dbg.epochs:
            if e.start_time <= t < e.end_time:
                return e
        return dbg.epochs[-1]

    def event_matrix(e):
        """(D, D) lineage move at an epoch's start."""
        T = np.eye(D)
        for ev in e.events:
            kind = type(ev).__name__
            if kind == "PopulationSplit":
                a = idx[dem[ev.ancestral].name]
                for d in ev.derived:
                    k = idx[dem[d].name]
                    T[k] = 0.0
                    T[k, a] = 1.0
            elif kind == "MassMigration":
                k, a = idx[dem[ev.source].name], idx[dem[ev.dest].name]
                row = T[k].copy()
                T[k] = row * (1 - ev.proportion)
                T[k, a] += ev.proportion
            elif kind in ("PopulationParametersChange", "MigrationRateChange",
                          "SymmetricMigrationRateChange", "InstantaneousBottleneck"):
                if kind == "InstantaneousBottleneck":
                    raise NotImplementedError("instantaneous bottlenecks in the pair chain")
            else:
                raise NotImplementedError(f"demographic event {kind} in the pair chain")
        return T

    def sizes(e, t):
        out = np.full(D, np.inf)
        for k, p in enumerate(e.populations):
            if p.start_size > 0:
                out[k] = p.start_size * np.exp(-p.growth_rate * (t - e.start_time))
        return out

    I = np.eye(D)
    same = np.array([k * D + k for k in range(D)])
    K = len(names)
    start_states = np.array([idx[names[a]] * D + idx[names[b]] for a in range(K)
                             for b in range(K)])
    prob = np.zeros((start_states.size, S))
    prob[np.arange(start_states.size), start_states] = 1.0
    lo_all, hi_all = edges[:-1], edges[1:]
    f_list, t_list = [], []
    cur_epoch = None
    for lo, hi in zip(lo_all, hi_all):
        e = epoch_at(lo)
        if e is not cur_epoch:
            if cur_epoch is not None or e.start_time > 0:
                T = event_matrix(e)
                if not np.allclose(T, I):
                    prob = prob @ np.kron(T, T)
            cur_epoch = e
        N = sizes(e, 0.5 * (lo + hi))
        M = np.asarray(e.migration_matrix, dtype=np.float64).copy()
        np.fill_diagonal(M, 0.0)
        M -= np.diag(M.sum(1))
        Q = np.kron(M, I) + np.kron(I, M)
        c = np.zeros(S)
        c[same] = 1.0 / (2.0 * N)
        Q -= np.diag(c)
        tau = lo + 0.5 * (hi - lo) * (x + 1.0)
        for tn, wn in zip(tau, w):
            pn = prob @ expm(Q * (tn - lo))
            f_list.append((pn @ c) * 0.5 * (hi - lo) * wn)
            t_list.append(tn)
        prob = prob @ expm(Q * (hi - lo))
    f = np.stack(f_list, axis=-1).reshape(K, K, -1)
    f = 0.5 * (f + f.transpose(1, 0, 2))
    unco = prob.sum(1).reshape(K, K)
    unco = 0.5 * (unco + unco.T)
    return CoalescenceDensities(list(names), np.asarray(t_list), f, unco, float(t_max))


def _bands_morgans(bands_cm) -> np.ndarray:
    b = np.asarray([(float(lo), float(hi)) for lo, hi in bands_cm], dtype=float)
    if (b[:, 0] < 0).any() or (b[:, 1] <= b[:, 0]).any():
        raise ValueError(f"bands must be (lo, hi) cM with 0 <= lo < hi: {bands_cm}")
    return b / 100.0


def _tail_count(lam: np.ndarray, x: float, G: float | None) -> np.ndarray:
    """Expected segments at least ``x`` Morgans long, per Morgan (G None) or on a chromosome of
    G Morgans."""
    if np.isinf(x):
        return np.zeros_like(lam)
    if G is None:
        return lam * np.exp(-lam * x)
    if x > G:
        return np.zeros_like(lam)
    return (1.0 + lam * (G - x)) * np.exp(-lam * x)


def _tail_cover(lam: np.ndarray, x: float) -> np.ndarray:
    if np.isinf(x):
        return np.zeros_like(lam)
    return (1.0 + lam * x) * np.exp(-lam * x)


@dataclass
class FounderIBD:
    """Expected IBD between haplotypes of demes r and s, by length band.

    Attributes
    ----------
    populations : list of str
    bands_cm : list of (lo, hi)
    t_offset : float
        Generations added to every coalescence time (the run-in length for present-day people).
    genome_cm : list of float or None
        Chromosome lengths (cM) the counts are summed over; None: counts are per Morgan of an
        infinitely long chromosome.
    segments : (K, K, n_bands)
        Expected segments per haplotype pair (per Morgan if ``genome_cm`` is None, else over the
        genome): b_rs(u, v).
    coverage : (K, K, n_bands)
        Expected fraction of the genome covered by segments in the band, per haplotype pair
        (infinite-chromosome form).
    uncoalesced : (K, K)
        Probability mass beyond the densities' ``t_max`` (left out; it only feeds shorter
        segments).
    """

    populations: list
    bands_cm: list
    t_offset: float
    genome_cm: list | None
    segments: np.ndarray
    coverage: np.ndarray
    uncoalesced: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def per_person_pair(self) -> np.ndarray:
        """(K, K, n_bands) expected segments per pair of diploid people with all four haplotypes
        from the given demes: 4 * segments."""
        return 4.0 * self.segments

    def expected(self, a_i, a_j) -> np.ndarray:
        """Expected segments per band for person pairs with region shares ``a_i``, ``a_j``
        ((K,) or (n, K) each, rows paired): sum_rs a_i(r) a_j(s) * 4 b_rs."""
        return expected_pair_ibd(a_i, a_j, self.per_person_pair)

    def to_dict(self) -> dict:
        return {"populations": list(self.populations),
                "bands_cm": [[lo, None if np.isinf(hi) else hi] for lo, hi in self.bands_cm],
                "t_offset": self.t_offset, "genome_cm": self.genome_cm,
                "segments_per_haplotype_pair": self.segments.tolist(),
                "coverage_per_haplotype_pair": self.coverage.tolist(),
                "uncoalesced": self.uncoalesced.tolist(), "meta": self.meta}


def band_ibd(dens: CoalescenceDensities, bands_cm=DEFAULT_BANDS_CM, *, t_offset: float = 0.0,
             genome_cm=None) -> FounderIBD:
    """b_rs(u, v) and the coverage for every deme pair and band, from the densities.

    ``genome_cm``: a chromosome length or a list of them (cM), to count segments on finite
    chromosomes (ends included) summed over the genome; None for per-Morgan counts.
    """
    bm = _bands_morgans(bands_cm)
    lam = 2.0 * (dens.t + float(t_offset))
    G = None
    if genome_cm is not None:
        G = [float(g) / 100.0 for g in np.atleast_1d(genome_cm)]
    nb = bm.shape[0]
    K = len(dens.populations)
    seg = np.zeros((K, K, nb))
    cov = np.zeros((K, K, nb))
    for k, (u, v) in enumerate(bm):
        if G is None:
            g_seg = _tail_count(lam, u, None) - _tail_count(lam, v, None)
        else:
            g_seg = sum(_tail_count(lam, u, Gc) - _tail_count(lam, v, Gc) for Gc in G)
        g_cov = _tail_cover(lam, u) - _tail_cover(lam, v)
        seg[..., k] = dens.f_w @ g_seg
        cov[..., k] = dens.f_w @ g_cov
    return FounderIBD(list(dens.populations), [tuple(b) for b in np.asarray(bands_cm, float)],
                      float(t_offset), None if G is None else [g * 100.0 for g in G], seg, cov,
                      dens.uncoalesced.copy(), {"t_max": dens.t_max})


def founder_ibd(history, bands_cm=DEFAULT_BANDS_CM, populations=None, *, t_offset: float = 0.0,
                genome_cm=None, **density_kw) -> FounderIBD:
    """One call: the densities of ``history`` and the band IBD (see `coalescence_densities` and
    `band_ibd`). The default ``t_max`` follows the shortest band start."""
    density_kw.setdefault("min_length_cm", max(min(lo for lo, _ in bands_cm), 0.1))
    dens = coalescence_densities(history, populations, **density_kw)
    return band_ibd(dens, bands_cm, t_offset=t_offset, genome_cm=genome_cm)


def deme_fst(history, populations=None, **kw) -> dict:
    """Mean pairwise coalescence times T_rs (generations) and Hudson's F_ST between every pair of
    sampled demes: F_ST_rs = 1 - (T_rr + T_ss) / (2 T_rs). ``kw`` go to msprime's
    ``mean_coalescence_time``. The history must coalesce eventually (a merge, or migration
    connecting every deme)."""
    dem = _demography(history)
    names = _sampled_populations(dem, populations)
    dbg = dem.debug()
    K = len(names)
    T = np.zeros((K, K))
    for a in range(K):
        for b in range(a, K):
            lin = {names[a]: 2} if a == b else {names[a]: 1, names[b]: 1}
            T[a, b] = T[b, a] = dbg.mean_coalescence_time(lin, **kw)
    d = np.diag(T)
    fst = 1.0 - (d[:, None] + d[None, :]) / (2.0 * T)
    np.fill_diagonal(fst, 0.0)
    return {"populations": names, "T": T, "fst": fst}


def expected_pair_ibd(a_i, a_j, b) -> np.ndarray:
    """sum_rs a_i(r) a_j(s) b[r, s, band]: expected IBD of person pairs from region shares.

    ``a_i``, ``a_j``: (K,) or (n, K) (rows paired); ``b``: (K, K, n_bands) per person pair
    (e.g. `FounderIBD.per_person_pair`). Returns (n_bands,) or (n, n_bands).
    """
    a_i, a_j = np.asarray(a_i, float), np.asarray(a_j, float)
    return np.einsum("...r,rsb,...s->...b", a_i, np.asarray(b, float), a_j)
