"""Realized quantities of a simulated population, set against their closed-form predictions.

The measurement side of the ``relative_covariance`` writeup (popstatgenwriteups), whose
predictions live in `popstatgensim.theory` (``theory.am``, ``theory.relatives``). Everything
here reads stored trait values, the union table and, where a quantity needs it, genotypes; it
returns plain records with ``to_dict()`` (plain JSON) and a readable ``str()``.

- `mate_correlations`: phenotypic and genetic correlation between mates, per matching round
  and pooled, for any trait or component (from `Unions`).
- `segregation_variance`: ``Var(g_o - (g_m + g_f) / 2)``.
- `am_quantities`: every quantity the assortative-mating (AM) equilibrium predictions need
  (the alpha's ``measure_am_quantities``), as an `AMMeasurements` record.
- `compare_to_theory`: the ``theory.am`` equilibrium predictions evaluated at measured inputs,
  with predicted, measured and relative error per equation (`TheoryComparison`).
- `compare_trajectory`: measured generation-by-generation ``V_A``, ``h2`` and ``rho_g`` next
  to ``theory.am.am_trajectory``.
- `relative_covariance`: per relative class, the number of pairs and the simulated covariance
  and correlation of the phenotype (or any component) next to ``theory.relatives.predicted_cov``
  (`RelativeCovariance`).

Scales
------
Per-allele effects are fixed for the whole simulation and every genetic value is
``sum_j b_j (x_j - 2 p0_j)``, centred on the founders' pooled frequencies ``p0``. So genetic
values, their variances and covariances are on the trait's own scale and comparable across
generations; no quantity here is re-standardized per generation (the alpha's
``measure_segregation_variance`` assumed shared units that its variance forcing broke; here a
``pin=True`` component is the only thing rescaled, and the truth report lists it).
*Standardized* effects, where a formula needs them (``M_e``, ``sum beta^2 a_kk``), are
``beta_j = b_j sqrt(2 p0_j (1 - p0_j))``: the pinned base-generation standardization, so they do
not drift with allele frequencies.

Value labels
------------
Functions taking ``values`` accept, per trait: ``"y"`` (the observed value), ``"A_total"``
(the additive value of the individual's own genotype, as in `traits.Truth`), any component
name of the trait (``"A"``, ``"E"``, ``"VT"``, ...), ``"liability"``, or ``"trait.component"``
for another trait. Variances and covariances are population moments (``ddof=0``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from ..theory import am as am_theory
from ..theory.relatives import PathSignature, predicted_cov, signature_name

__all__ = [
    "AMMeasurements",
    "MateCorrelations",
    "RelativeCovariance",
    "TheoryComparison",
    "TrajectoryComparison",
    "CLASS_SIGNATURES",
    "am_quantities",
    "compare_to_theory",
    "compare_trajectory",
    "mate_correlations",
    "relative_covariance",
    "segregation_variance",
]


# -- small helpers ----------------------------------------------------------------------------

def _json(v):
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, np.ndarray):
        return _json(v.tolist())
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _fmt(x, width: int = 10, digits: int = 4) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-".rjust(width)
    if isinstance(x, (int, np.integer)):
        return str(int(x)).rjust(width)
    return f"{float(x):.{digits}f}".rjust(width)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return math.nan
    ac, bc = a - a.mean(), b - b.mean()
    den = math.sqrt(float(ac @ ac) * float(bc @ bc))
    return float(ac @ bc) / den if den > 0 else math.nan


def _var(x: np.ndarray) -> float:
    return float(np.var(x)) if x.size else math.nan


def _ratio(a: float, b: float) -> float:
    return a / b if (b > 0 and not math.isnan(b)) else math.nan


def _generation_index(pop, generation: int) -> int:
    n = pop.n_generations
    g = int(generation)
    g = g + n if g < 0 else g
    if not 0 <= g < n:
        raise IndexError(f"generation {generation} out of range for {n} generations")
    return g


def _generation_idx(pop, g: int) -> np.ndarray:
    rows = pop.individuals.generation_slice(g)
    return np.arange(rows.start, rows.stop, dtype=np.int64)


class _Values:
    """Reads ``"y"``, ``"A_total"``, components and ``"trait.component"`` of one trait."""

    def __init__(self, pop, trait: str) -> None:
        from ..traits.components.base import LIABILITY
        from ..traits.components.genetic import Additive
        from ..traits.truth import _linear_parts

        arch = pop.architecture.spec
        arch[trait]  # KeyError for an unknown trait
        self.pop, self.trait = pop, trait
        self.a_total = _linear_parts(arch, f"{trait}.{LIABILITY}", Additive)

    @staticmethod
    def label(v) -> str:
        return "y" if v is None else str(v)

    def get(self, label, individuals: np.ndarray) -> np.ndarray:
        from ..traits.components.base import parse_ref

        values = self.pop.values
        label = self.label(label)
        if label in ("y", self.trait):
            return values.get(self.trait, None, individuals=individuals)
        if label == "A_total":
            out = np.zeros(individuals.size)
            for ref, w in self.a_total.items():
                t, c = parse_ref(ref)
                out += w * values.get(t, c, individuals=individuals)
            return out
        if "." in label:
            t, c = parse_ref(label)
            return values.get(t, c, individuals=individuals)
        return values.get(self.trait, label, individuals=individuals)


# -- mate correlations ------------------------------------------------------------------------

@dataclass
class MateCorrelations:
    """Correlations between mates' values over a set of unions, per matching round and pooled.

    Attributes
    ----------
    trait : str
    generation : int or None
        Offspring generation whose parents' matings were measured (None for an explicit set).
    values : list of str
        Value labels (see the module notes), e.g. ``["y", "A_total"]``.
    n_pairs : int
        Unions measured (childless unions included).
    corr : dict
        Value label -> Pearson correlation of (mother's value, father's value) over all unions.
    rounds : list of int
        Matching rounds present (0 = first).
    n_pairs_by_round : dict
        Round -> number of unions.
    corr_by_round : dict
        Round -> {value label -> correlation}. Rounds are not pooled in theory (DECISIONS
        D-0014): use these for ``rho_y_by_round``.

    Notes
    -----
    The mates' values are the parents' stored values (their generation's scale; see the module
    notes), correlated as (mother, father) pairs, not double-entry, so this can differ slightly
    from ``Truth.relatives["spouses"]``, which uses both orders.
    """

    trait: str
    generation: int | None
    values: list[str]
    n_pairs: int
    corr: dict[str, float]
    rounds: list[int]
    n_pairs_by_round: dict[int, int]
    corr_by_round: dict[int, dict[str, float]]

    @property
    def rho_y(self) -> float:
        """Pooled phenotypic correlation between mates (NaN if ``"y"`` was not measured)."""
        return self.corr.get("y", math.nan)

    @property
    def rho_g(self) -> float:
        """Pooled correlation of ``A_total`` between mates (NaN if not measured)."""
        return self.corr.get("A_total", math.nan)

    def rho_y_by_round(self) -> dict[int, float]:
        """Round -> realized phenotypic correlation, the mapping `theory.relatives` takes."""
        return {r: c.get("y", math.nan) for r, c in self.corr_by_round.items()}

    def table(self) -> list[dict]:
        """One row per round (and a final ``"all"`` row): round, pairs, one column per value."""
        rows = [{"round": r, "n_pairs": self.n_pairs_by_round[r], **self.corr_by_round[r]}
                for r in self.rounds]
        rows.append({"round": "all", "n_pairs": self.n_pairs, **self.corr})
        return rows

    def to_dict(self) -> dict:
        return _json(asdict(self))

    def __str__(self) -> str:
        head = f"Mate correlations of {self.trait}"
        if self.generation is not None:
            head += f" (matings that produced generation {self.generation})"
        lines = [head, "round".ljust(8) + "pairs".rjust(10) + "".join(v.rjust(12) for v in self.values)]
        for row in self.table():
            lines.append(str(row["round"]).ljust(8) + _fmt(row["n_pairs"])
                         + "".join(_fmt(row[v], 12) for v in self.values))
        return "\n".join(lines)


def _union_rows(pop, generation, individuals) -> np.ndarray:
    u = pop.unions
    if individuals is None:
        g = _generation_index(pop, generation)
        return np.flatnonzero(np.asarray(u.generation) == g)
    ind = np.asarray(individuals, dtype=np.int64).reshape(-1)
    un = np.asarray(pop.individuals.union)[ind]
    return np.unique(un[un >= 0])


def mate_correlations(pop, trait: str, *, generation: int = -1, individuals=None,
                      values: Sequence = ("y", "A_total")) -> MateCorrelations:
    """Realized correlations between mates, per matching round and pooled.

    Parameters
    ----------
    pop : Population
    trait : str
    generation : int
        Offspring generation (negative counts from the latest): the unions measured are those
        that produced it, childless ones included. Must be at least 1.
    individuals : array of global indices, optional
        Instead of ``generation``: the unions that produced these individuals (childless unions
        are then not included).
    values : sequence of value labels
        Default ``("y", "A_total")``: ``rho_y`` and ``rho_g``.

    Returns
    -------
    MateCorrelations
        Values are on their stored scale (see the module notes); a correlation is NaN for fewer
        than two unions or a constant value.
    """
    vals = _Values(pop, trait)
    labels = [vals.label(v) for v in values]
    rows = _union_rows(pop, generation, individuals)
    if individuals is None and _generation_index(pop, generation) == 0:
        raise ValueError("generation 0 (the founders) was not produced by mating")
    u = pop.unions
    mo = np.asarray(u.mother)[rows]
    fa = np.asarray(u.father)[rows]
    rnd = np.asarray(u.round)[rows]
    vm = {lab: vals.get(lab, mo) for lab in labels}
    vf = {lab: vals.get(lab, fa) for lab in labels}
    corr = {lab: _corr(vm[lab], vf[lab]) for lab in labels}
    rounds = sorted(int(r) for r in np.unique(rnd))
    by_round, n_by = {}, {}
    for r in rounds:
        k = rnd == r
        n_by[r] = int(k.sum())
        by_round[r] = {lab: _corr(vm[lab][k], vf[lab][k]) for lab in labels}
    gen = None if individuals is not None else _generation_index(pop, generation)
    return MateCorrelations(trait=trait, generation=gen, values=labels, n_pairs=int(rows.size),
                            corr=corr, rounds=rounds, n_pairs_by_round=n_by,
                            corr_by_round=by_round)


# -- segregation variance ---------------------------------------------------------------------

def segregation_variance(pop, trait: str, *, value: str = "A_total", generation: int = -1,
                         individuals=None) -> float:
    """Variance of offspring values around their parents' mean, ``Var(g_o - (g_m + g_f) / 2)``.

    Parameters
    ----------
    pop : Population
    trait : str
    value : str
        Value label (default ``"A_total"``, the additive genetic value).
    generation : int
        Offspring generation (default the latest); or give ``individuals``.
    individuals : array of global indices, optional
        The offspring to use. Members without both parents are left out.

    Returns
    -------
    float
        On the trait's scale (fixed per-allele effects, so offspring and parental values share
        units whatever happened between the generations). The writeup predicts
        ``0.5 V_A (1 - rho_g)`` (``theory.am.predict_seg_var``).

    Raises
    ------
    ValueError
        If no offspring has two recorded parents.
    """
    vals = _Values(pop, trait)
    ind = (_generation_idx(pop, _generation_index(pop, generation)) if individuals is None
           else np.asarray(individuals, dtype=np.int64).reshape(-1))
    par = pop.individuals.parents_of(ind)
    ok = (par[:, 0] >= 0) & (par[:, 1] >= 0)
    if not ok.any():
        raise ValueError("no offspring with two recorded parents (founders have none)")
    ind, par = ind[ok], par[ok]
    eps = vals.get(value, ind) - 0.5 * (vals.get(value, par[:, 0]) + vals.get(value, par[:, 1]))
    return float(np.var(eps))


# -- AM quantities ----------------------------------------------------------------------------

@dataclass
class AMMeasurements:
    r"""Realized quantities of one generation that the AM equilibrium predictions need.

    ``V_A``, ``V_Y``, ``h2`` describe the measured individuals (generation ``generation``);
    ``rho_y`` and ``rho_g`` describe the **mating that produced them** (their parents'
    unions, pooled over matching rounds; ``rho_y_by_round`` per round), and ``var_seg`` is the
    variance of their genetic values around their parents' mean. At equilibrium the
    generations coincide; the labelling is exact so a burn-in can be read honestly.

    Scales (module notes): every variance is on the trait's own scale, with the fixed
    per-allele effects; standardized effects use ``p0`` (pinned base standardization).

    Attributes
    ----------
    generation : int or None
        None when an explicit set of individuals spanning several generations was measured.
    trait : str
    n : int
        Individuals measured.
    V_A : float
        ``Var(A_total)``: the realized additive variance, what the writeup predicts.
    V_Y : float
        ``Var(y)``.
    h2 : float
        ``V_A / V_Y`` (absorbs the realized genetic-environmental covariance).
    V_E : float
        ``Var(y - A_total)``: everything that is not the additive value of the own genotype
        (parental genetic effects, transmission, groups, noise).
    h2_cov_free : float
        ``V_A / (V_A + V_E)``, the writeup's definition under its ``GE-indep`` assumption
        (prefer it when feeding the predictions).
    corr_g_e : float
        ``Corr(A_total, y - A_total)``, what ``GE-indep`` assumes to be zero.
    rho_y, rho_g : float or None
        Pooled mate correlations of ``y`` and ``A_total`` (None for the founders).
    rho_y_by_round : dict or None
        Round -> realized ``rho_y``.
    n_mate_pairs : int or None
    var_seg : float or None
        `segregation_variance` of ``A_total``.
    parent_V_A, parent_V_Y, parent_h2 : float or None
        The same moments in the parents' generation (one generation earlier).
    genic_V_A : float
        ``sum_j 2 p0_j (1 - p0_j) b_j^2 = sum_j beta_j^2`` over ``A_total``'s causal sites: the
        variance under random mating and linkage equilibrium at ``p0`` (the alpha's pinned
        ``V_A_from_effects``; constant across generations).
    genic_V_A_current : float
        The same at the measured individuals' allele frequencies (the alpha's
        ``V_A_from_effects_current_std``); the gap to ``genic_V_A`` is allele-frequency drift.
    M_e : float
        ``(sum beta^2)^2 / sum beta^4`` of the standardized effects (``eq:Me-def``).
    sum_beta4 : float
    sum_beta2_a : float or None
        ``sum_k beta_k^2 a_kk`` with ``a_kk`` the covariance between an individual's maternal
        and paternal allele at causal site ``k`` (gametic-phase covariance) divided by
        ``2 p0_k (1 - p0_k)``; on the per-allele scale this is ``sum_k b_k^2 Cov(h_mk, h_fk)``.
        The drag term of ``eq:VA-eq-exact`` (un-doubled). None when not computed.
    mean_a_kk, max_abs_a_kk : float or None
        Over ``A_total``'s causal sites (the alpha averaged over every site).
    drift : dict or None
        Allele-frequency drift of the measured individuals relative to ``p0`` over all sites:
        ``rel_dhet`` (signed relative change in mean heterozygosity, use it to test
        ``1 - t / (2N)``), ``mean_abs_dp``, ``max_abs_dp``, ``mean_rel_dsd`` (unsigned mean
        relative change of each site's genotype SD), ``max_rel_dsd``, ``n_lost``,
        ``n_lost_base``, ``mean_het_now``, ``mean_het_base``, ``M``.
    """

    generation: int | None
    trait: str
    n: int
    V_A: float
    V_Y: float
    h2: float
    V_E: float
    h2_cov_free: float
    corr_g_e: float
    genic_V_A: float
    genic_V_A_current: float
    M_e: float
    sum_beta4: float
    rho_y: float | None = None
    rho_g: float | None = None
    rho_y_by_round: dict | None = None
    n_mate_pairs: int | None = None
    var_seg: float | None = None
    parent_V_A: float | None = None
    parent_V_Y: float | None = None
    parent_h2: float | None = None
    sum_beta2_a: float | None = None
    mean_a_kk: float | None = None
    max_abs_a_kk: float | None = None
    drift: dict | None = None

    def to_dict(self) -> dict:
        return _json(asdict(self))

    def __str__(self) -> str:
        where = f"generation {self.generation}" if self.generation is not None else "individuals"
        lines = [f"AM measurements of {self.trait}, {where} (n={self.n})"]
        for k, v in asdict(self).items():
            if k in ("generation", "trait", "n", "drift", "rho_y_by_round"):
                continue
            lines.append(f"  {k:<18}{'-' if v is None else _fmt(v, 12, 6).strip()}")
        if self.rho_y_by_round:
            lines.append("  rho_y_by_round    " + ", ".join(
                f"{r}: {_fmt(v, 0).strip()}" for r, v in self.rho_y_by_round.items()))
        if self.drift:
            lines.append(f"  drift             rel_dhet={_fmt(self.drift['rel_dhet'], 0, 5).strip()} "
                         f"mean_abs_dp={_fmt(self.drift['mean_abs_dp'], 0, 5).strip()} "
                         f"n_lost={self.drift['n_lost']}")
        return "\n".join(lines)


def _hw_departure(store, ind: np.ndarray, sites: np.ndarray, b: np.ndarray, p0: np.ndarray,
                  block: int = 4096) -> tuple[float, float, float]:
    """(sum b^2 Cov(h_m, h_f), mean a_kk, max |a_kk|) over ``sites``, decoding in blocks."""
    cov = np.empty(sites.size)
    for a in range(0, sites.size, block):
        h = store.haplotypes(ind, sites[a:a + block]).astype(np.float64)   # (n, 2, w)
        h0 = h[:, 0, :] - h[:, 0, :].mean(axis=0)
        h1 = h[:, 1, :] - h[:, 1, :].mean(axis=0)
        cov[a:a + block] = (h0 * h1).mean(axis=0)
    het = 2.0 * p0[sites] * (1.0 - p0[sites])
    a_kk = np.divide(cov, het, out=np.zeros_like(cov), where=het > 0)
    if sites.size == 0:
        return 0.0, math.nan, math.nan
    return float((b * b) @ cov), float(a_kk.mean()), float(np.abs(a_kk).max())


def _drift(freq: np.ndarray, p0: np.ndarray, generation) -> dict:
    d_abs = np.abs(freq - p0)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_rel = np.where(p0 > 0, d_abs / p0, np.nan)
        sd_now = np.sqrt(2.0 * freq * (1.0 - freq))
        sd_base = np.sqrt(2.0 * p0 * (1.0 - p0))
        sd_rel = np.where(sd_base > 0, np.abs(sd_now - sd_base) / sd_base, np.nan)
    het_now = float(np.mean(2.0 * freq * (1.0 - freq)))
    het_base = float(np.mean(2.0 * p0 * (1.0 - p0)))

    def nanstat(fn, x):
        x = x[np.isfinite(x)]
        return float(fn(x)) if x.size else math.nan

    return {
        "rel_dhet": het_now / het_base - 1.0 if het_base > 0 else math.nan,
        "mean_het_now": het_now,
        "mean_het_base": het_base,
        "generations_elapsed": generation,
        "mean_abs_dp": float(d_abs.mean()),
        "max_abs_dp": float(d_abs.max()),
        "mean_rel_dp": nanstat(np.mean, d_rel),
        "max_rel_dp": nanstat(np.max, d_rel),
        "mean_rel_dsd": nanstat(np.mean, sd_rel),
        "max_rel_dsd": nanstat(np.max, sd_rel),
        "n_lost": int(np.sum((freq == 0) | (freq == 1))),
        "n_lost_base": int(np.sum((p0 == 0) | (p0 == 1))),
        "M": int(p0.size),
    }


def _moments(vals: _Values, ind: np.ndarray) -> tuple[float, float, float, float]:
    """(V_A, V_Y, V_E, Corr(g, e)) of ``ind``."""
    g = vals.get("A_total", ind)
    y = vals.get("y", ind)
    e = y - g
    return _var(g), _var(y), _var(e), _corr(g, e)


def am_quantities(pop, trait: str, *, generation: int = -1, individuals=None,
                  hw_departure: bool = True, drift: bool = True) -> AMMeasurements:
    """Measure every quantity the AM equilibrium predictions need (`compare_to_theory`).

    Parameters
    ----------
    pop : Population
    trait : str
    generation : int
        Generation measured (default the latest); or give ``individuals``.
    individuals : array of global indices, optional
        Measure these instead (their mating quantities come from the unions that produced
        them; ``parent_*`` from all their parents).
    hw_departure : bool
        Compute ``sum_beta2_a`` and ``a_kk`` (decodes the haplotypes of the measured
        individuals at ``A_total``'s causal sites, in blocks).
    drift : bool
        Compute the drift diagnostic (one streaming pass over every site for the measured
        individuals); ``genic_V_A_current`` then reuses those frequencies.

    Returns
    -------
    AMMeasurements
        See its docstring for the definition and scale of every field.
    """
    from .genotypes import GenotypeView

    vals = _Values(pop, trait)
    if individuals is None:
        gen = _generation_index(pop, generation)
        ind = _generation_idx(pop, gen)
    else:
        ind = np.asarray(individuals, dtype=np.int64).reshape(-1)
        gens = np.unique(np.asarray(pop.individuals.generation)[ind])
        gen = int(gens[0]) if gens.size == 1 else None
    t = pop.truth(ind, trait)
    V_A, V_Y = t.var_A[trait], t.var_y[trait]
    _, _, V_E, corr_g_e = _moments(vals, ind)
    sites, b = t.effects_A[trait]
    p0 = pop.p0
    beta = b * np.sqrt(2.0 * p0[sites] * (1.0 - p0[sites]))
    sum_b4 = float(np.sum(beta ** 4))

    drift_d = None
    if drift:
        freq = np.asarray(GenotypeView(pop.genome, ind).freq)
        drift_d = _drift(freq, p0, gen)
        p_now = freq[sites]
    else:
        p_now = (GenotypeView(pop.genome, ind, sites).freq if sites.size else np.zeros(0))
    genic_cur = float((2.0 * p_now * (1.0 - p_now)) @ (b * b))

    sba = mean_a = max_a = None
    if hw_departure:
        sba, mean_a, max_a = _hw_departure(pop.genome, ind, sites, b, p0)

    out = AMMeasurements(generation=gen, trait=trait, n=int(ind.size), V_A=V_A, V_Y=V_Y,
                         h2=_ratio(V_A, V_Y), V_E=V_E, h2_cov_free=_ratio(V_A, V_A + V_E),
                         corr_g_e=corr_g_e, genic_V_A=float(t.genic_var_A[trait]),
                         genic_V_A_current=genic_cur, M_e=am_theory.effective_n_variants(beta),
                         sum_beta4=sum_b4, sum_beta2_a=sba, mean_a_kk=mean_a,
                         max_abs_a_kk=max_a, drift=drift_d)

    par = pop.individuals.parents_of(ind)
    has = (par[:, 0] >= 0) & (par[:, 1] >= 0)
    if has.any():
        mc = mate_correlations(pop, trait, generation=gen if individuals is None else -1,
                               individuals=None if individuals is None else ind)
        out.rho_y, out.rho_g = mc.rho_y, mc.rho_g
        out.rho_y_by_round = mc.rho_y_by_round()
        out.n_mate_pairs = mc.n_pairs
        out.var_seg = segregation_variance(pop, trait, individuals=ind)
        parents = np.unique(par[has].ravel())
        pVA, pVY, _, _ = _moments(vals, parents)
        out.parent_V_A, out.parent_V_Y, out.parent_h2 = pVA, pVY, _ratio(pVA, pVY)
    return out


# -- comparison with the equilibrium theory -----------------------------------------------------

@dataclass
class TheoryComparison:
    """Predicted against measured, per writeup equation.

    ``rows`` holds one dict per equation: ``equation`` (the writeup's label), ``quantity``,
    ``predicted``, ``measured`` and ``rel_err = (measured - predicted) / predicted`` (NaN when
    an input is missing). ``inputs`` records what the predictions were evaluated at.
    """

    rows: list[dict]
    inputs: dict

    def __getitem__(self, equation: str) -> dict:
        for r in self.rows:
            if r["equation"] == equation:
                return r
        raise KeyError(equation)

    def __contains__(self, equation: str) -> bool:
        return any(r["equation"] == equation for r in self.rows)

    def table(self) -> list[dict]:
        return [dict(r) for r in self.rows]

    def to_dict(self) -> dict:
        return _json({"rows": self.rows, "inputs": self.inputs})

    def __str__(self) -> str:
        ins = " ".join(f"{k}={_fmt(v, 0).strip()}" for k, v in self.inputs.items()
                       if not isinstance(v, (dict, str)))
        lines = [f"AM equilibrium theory vs simulation ({ins})",
                 "equation".ljust(22) + "quantity".ljust(12) + "predicted".rjust(12)
                 + "measured".rjust(12) + "rel_err".rjust(10)]
        for r in self.rows:
            lines.append(r["equation"].ljust(22) + r["quantity"].ljust(12)
                         + _fmt(r["predicted"], 12) + _fmt(r["measured"], 12)
                         + _fmt(r["rel_err"], 10, 3))
        return "\n".join(lines)


def _num(x) -> float:
    return math.nan if x is None else float(x)


def compare_to_theory(measured: AMMeasurements, VA_0: float | None = None,
                      h2_0: float | None = None, *, base: AMMeasurements | None = None,
                      cov_free: bool = True) -> TheoryComparison:
    """The ``theory.am`` equilibrium predictions evaluated at **measured** inputs.

    ``eq:rhog-eq`` is predicted from the measured ``rho_y`` and ``h2_0``; every other equation
    from the measured ``rho_g``, so that a miss in ``eq:rhog-eq`` (which the rank-matching
    pairing can cause on its own) does not propagate into the others and mask their accuracy.

    Parameters
    ----------
    measured : AMMeasurements
        At (or near) equilibrium.
    VA_0, h2_0 : float, optional
        Base-generation additive variance (same scale as ``measured.V_A``) and heritability.
        Pass the covariance-free ``h2_0`` (``AMMeasurements.h2_cov_free``). Taken from
        ``base`` when omitted.
    base : AMMeasurements, optional
        The base generation's measurements: ``VA_0 = base.V_A``, ``h2_0 = base.h2_cov_free``
        (``base.h2`` with ``cov_free=False``).
    cov_free : bool
        Compare ``eq:hsq-eq`` against ``measured.h2_cov_free`` (default) rather than
        ``measured.h2``.

    Returns
    -------
    TheoryComparison
        Rows ``eq:rhog-eq``, ``eq:VA-eq``, ``eq:VA-eq-correction`` (uses ``M_e``),
        ``eq:VA-eq-exact`` (uses the measured ``sum_beta2_a``), ``eq:hsq-eq``,
        ``eq:g-seg-var`` and ``eq:g-seg-var-exact``.
    """
    if base is not None:
        VA_0 = base.V_A if VA_0 is None else VA_0
        h2_0 = (base.h2_cov_free if cov_free else base.h2) if h2_0 is None else h2_0
    if VA_0 is None or h2_0 is None:
        raise ValueError("give VA_0 and h2_0, or base=")
    VA_0, h2_0 = float(VA_0), float(h2_0)
    rho_y, rho_g = _num(measured.rho_y), _num(measured.rho_g)
    sba = _num(measured.sum_beta2_a)
    h2_meas = measured.h2_cov_free if cov_free else measured.h2

    def safe(fn, *args) -> float:
        if any(isinstance(a, float) and math.isnan(a) for a in args):
            return math.nan
        try:
            return float(fn(*args))
        except ValueError:
            return math.nan

    def row(eq, quantity, predicted, meas):
        meas = _num(meas)
        rel = (meas - predicted) / predicted if (predicted and not math.isnan(predicted)) else math.nan
        return {"equation": eq, "quantity": quantity, "predicted": predicted, "measured": meas,
                "rel_err": rel}

    rows = [
        row("eq:rhog-eq", "rho_g", safe(am_theory.predict_rho_g_eq, rho_y, h2_0), rho_g),
        row("eq:VA-eq", "V_A", safe(am_theory.predict_VA_eq, VA_0, rho_g), measured.V_A),
        row("eq:VA-eq-correction", "V_A",
            safe(am_theory.predict_VA_eq_corrected, VA_0, rho_g, _num(measured.M_e)), measured.V_A),
        row("eq:VA-eq-exact", "V_A", safe(am_theory.predict_VA_eq_exact, VA_0, sba, rho_g),
            measured.V_A),
        row("eq:hsq-eq", "h2", safe(am_theory.predict_h2_eq, h2_0, rho_g), h2_meas),
        row("eq:g-seg-var", "var_seg", safe(am_theory.predict_seg_var, measured.V_A, rho_g),
            measured.var_seg),
        row("eq:g-seg-var-exact", "var_seg", safe(am_theory.predict_seg_var_exact, VA_0, sba),
            measured.var_seg),
    ]
    inputs = {"VA_0": VA_0, "h2_0": h2_0, "rho_y": rho_y, "rho_g": rho_g,
              "M_e": _num(measured.M_e), "sum_beta2_a": sba,
              "h2_measured": "h2_cov_free" if cov_free else "h2"}
    return TheoryComparison(rows=rows, inputs=inputs)


@dataclass
class TrajectoryComparison:
    """Measured generation-by-generation AM response next to ``theory.am.am_trajectory``.

    ``rows`` has one dict per generation ``t`` (``t = 0`` is ``start``): ``generation``,
    ``VA`` and ``VA_pred`` (both in units of the start generation's covariance-free phenotypic
    variance ``V_A0 + V_E0``), ``h2`` (covariance-free) and ``h2_pred``, ``rho_g`` (of the mating
    *of* generation ``t``, NaN for the last) and ``rho_g_pred``, and ``rho_y`` measured.
    ``inputs`` holds ``h2_0``, the ``rho_y`` the recursion was run with (mean realized), and
    ``V_Y0``.
    """

    trait: str
    rows: list[dict]
    inputs: dict

    def table(self) -> list[dict]:
        return [dict(r) for r in self.rows]

    def to_dict(self) -> dict:
        return _json({"trait": self.trait, "rows": self.rows, "inputs": self.inputs})

    def __str__(self) -> str:
        cols = ("VA", "VA_pred", "h2", "h2_pred", "rho_g", "rho_g_pred", "rho_y")
        lines = [f"AM trajectory of {self.trait}: h2_0={_fmt(self.inputs['h2_0'], 0).strip()} "
                 f"rho_y={_fmt(self.inputs['rho_y'], 0).strip()} (VA in units of V_Y at the start)",
                 "gen".ljust(5) + "".join(c.rjust(11) for c in cols)]
        for r in self.rows:
            lines.append(str(r["generation"]).ljust(5) + "".join(_fmt(r[c], 11) for c in cols))
        return "\n".join(lines)


def compare_trajectory(pop, trait: str, *, start: int = 0, stop: int | None = None,
                       rho_y: float | None = None) -> TrajectoryComparison:
    """Measured ``V_A``, ``h2`` and ``rho_g`` per generation against ``am_trajectory``.

    Parameters
    ----------
    pop : Population
    trait : str
    start, stop : int
        Generations ``start .. stop`` (default the latest), ``start`` playing the writeup's
        base generation ``t = 0`` (it should have mated at random, or be the founders).
    rho_y : float, optional
        Phenotypic mate correlation for the recursion (default: the mean realized ``rho_y``
        of the matings of generations ``start .. stop - 1``).

    Returns
    -------
    TrajectoryComparison
        Covariance-free moments (``V_A`` and ``V_E = Var(y - A_total)``), from stored values
        only (no genotype decoding).
    """
    vals = _Values(pop, trait)
    start = _generation_index(pop, start)
    stop = _generation_index(pop, -1 if stop is None else stop)
    if stop < start:
        raise ValueError("stop must not precede start")
    gens = list(range(start, stop + 1))
    mom = [_moments(vals, _generation_idx(pop, g)) for g in gens]
    VA0, _, VE0, _ = mom[0]
    VY0 = VA0 + VE0
    h2_0 = _ratio(VA0, VY0)
    mates = [mate_correlations(pop, trait, generation=g + 1) if g + 1 < pop.n_generations else None
             for g in gens]
    ry = [m.rho_y if m is not None else math.nan for m in mates]
    rg = [m.rho_g if m is not None else math.nan for m in mates]
    if rho_y is None:
        finite = [r for r in ry[:-1] if not math.isnan(r)] or [r for r in ry if not math.isnan(r)]
        rho_y = float(np.mean(finite)) if finite else math.nan
    traj = am_theory.am_trajectory(h2_0, rho_y, len(gens) - 1)
    rows = []
    for k, g in enumerate(gens):
        VA, _, VE, _ = mom[k]
        rows.append({"generation": g, "VA": _ratio(VA, VY0), "VA_pred": float(traj.VA[k]),
                     "h2": _ratio(VA, VA + VE), "h2_pred": float(traj.h2[k]),
                     "rho_g": rg[k], "rho_g_pred": float(traj.rho_g[k]), "rho_y": ry[k]})
    return TrajectoryComparison(trait=trait, rows=rows,
                                inputs={"h2_0": h2_0, "rho_y": float(rho_y), "V_Y0": VY0,
                                        "start": start, "stop": stop})


# -- relative covariances -----------------------------------------------------------------------

#: Path signature of each named class of `population.relatives`, in that class's pair order.
CLASS_SIGNATURES: dict[str, PathSignature] = {
    "spouses": PathSignature(0, 0, ((1, 0),), "terminal_mating", "terminal_mating"),
    "parent_offspring": PathSignature(1, 0, (), "source", "sink"),
    "grandparent_grandchild": PathSignature(2, 0, (), "source", "sink"),
    "full_siblings": PathSignature(2, 2, ((1, 2),)),
    "maternal_half_siblings": PathSignature(2, 2, ((2, 2),)),
    "paternal_half_siblings": PathSignature(2, 2, ((2, 2),)),
    "half_siblings": PathSignature(2, 2, ((2, 2),)),
    "step_siblings": PathSignature(2, 2, ((3, 2),)),
    "avuncular": PathSignature(3, 2, ((1, 2),)),
    "half_avuncular": PathSignature(3, 2, ((2, 2),)),
    "first_cousins": PathSignature(4, 2, ((1, 2),)),
    "half_first_cousins": PathSignature(4, 2, ((2, 2),)),
    "first_cousins_once_removed": PathSignature(5, 2, ((1, 2),)),
    "second_cousins": PathSignature(6, 2, ((1, 2),)),
    "parents_of_spouses": PathSignature(2, 0, ((1, 0),), "source", "source"),
}

#: Default classes of `relative_covariance`.
DEFAULT_KINDS = ("spouses", "parent_offspring", "full_siblings", "half_siblings",
                 "grandparent_grandchild", "avuncular", "first_cousins")

_ORDERED = {"parent_offspring", "grandparent_grandchild", "avuncular", "half_avuncular",
            "first_cousins_once_removed"}


@dataclass
class RelativeCovariance:
    """Simulated covariance between relatives, per class, next to its closed-form prediction.

    Attributes
    ----------
    trait : str
    n : int
        Cohort size.
    generations : list of int
        Generations of the cohort.
    rows : list of dict
        One per (class, value): ``kind`` (class name), ``value`` (value label), ``n_pairs``,
        ``cov``, ``corr`` (simulated, among the cohort's pairs), ``pred_cov``, ``pred_corr``
        (``theory.relatives.predicted_cov`` at ``inputs``; NaN where the theory says nothing),
        ``signature`` (the writeup's name of the path) and ``inputs`` (``"cohort"``, or
        ``"spouses"`` for the spouse class, whose prediction uses ``inputs["spouses"]``).
    inputs : dict
        ``V_A``, ``V_Y``, ``rho_y``, ``rho_g`` the predictions of every class but spouses used,
        ``n_mate_pairs``, ``source`` per input (``"measured"`` or ``"given"``), and
        ``generations`` per input: the generations whose individuals it was measured on (for
        ``rho_y`` and ``rho_g``, the mates' generations), None for a given input. With a spouse
        class, ``spouses`` holds the same keys for the spouses' own generation and matings
        (None when the cohort has no spouse pairs).

    Methods
    -------
    table() : the rows; ``row(kind, value="y")`` : one row; ``to_dict()``; ``str()`` a table.
    """

    trait: str
    n: int
    generations: list[int]
    rows: list[dict]
    inputs: dict
    columns: tuple = field(default=("kind", "value", "n_pairs", "cov", "corr", "pred_cov",
                                    "pred_corr", "signature", "inputs"), repr=False)

    def table(self) -> list[dict]:
        """The rows as a list of dicts (``columns`` order)."""
        return [{c: r[c] for c in self.columns} for r in self.rows]

    def row(self, kind, value: str = "y") -> dict:
        """The row of one class and value label."""
        name = kind if isinstance(kind, str) else signature_name(kind)
        for r in self.rows:
            if r["kind"] == name and r["value"] == value:
                return dict(r)
        raise KeyError((name, value))

    def to_dict(self) -> dict:
        return _json({"trait": self.trait, "n": self.n, "generations": self.generations,
                      "rows": self.table(), "inputs": self.inputs})

    def __str__(self) -> str:
        i = self.inputs
        head = (f"Relative covariances of {self.trait} (cohort n={self.n}, generations "
                f"{self.generations})\ntheory at " + _inputs_line(i))
        if i.get("spouses"):
            head += "\nspouses: theory at " + _inputs_line(i["spouses"], own=True)
        w = max([len("class")] + [len(r["kind"]) for r in self.rows]) + 2
        wv = max([len("value")] + [len(r["value"]) for r in self.rows]) + 2
        lines = [head, "class".ljust(w) + "value".ljust(wv) + "pairs".rjust(8) + "cov".rjust(10)
                 + "corr".rjust(10) + "pred_cov".rjust(10) + "pred_corr".rjust(10)]
        for r in self.rows:
            lines.append(r["kind"].ljust(w) + r["value"].ljust(wv) + _fmt(r["n_pairs"], 8)
                         + _fmt(r["cov"]) + _fmt(r["corr"]) + _fmt(r["pred_cov"])
                         + _fmt(r["pred_corr"]))
        return "\n".join(lines)


def _pair_moments(v: np.ndarray, a: np.ndarray, b: np.ndarray, symmetric: bool):
    """(cov, corr) of ``v`` over pairs; symmetric classes count both orders of each pair."""
    x, y = v[a], v[b]
    if symmetric:
        x, y = np.concatenate([x, y]), np.concatenate([y, x])
    if x.size < 2:
        return math.nan, math.nan
    xc, yc = x - x.mean(), y - y.mean()
    cov = float(xc @ yc) / x.size
    den = math.sqrt(float(xc @ xc) * float(yc @ yc))
    return cov, (float(xc @ yc) / den if den > 0 else math.nan)


def _inputs_line(i: dict, own: bool = False) -> str:
    """``V_A=... V_Y=... (generations [..]) rho_y=... rho_g=... (mates of generations [..])``."""
    gens = i.get("generations", {})
    src = i.get("source", {})

    def where(keys, what):
        g = sorted({x for k in keys for x in (gens.get(k) or [])})
        if all(src.get(k) == "given" for k in keys):
            return "(given)"
        return f"({what} {g})" if g else "(no data)"

    v = " ".join(f"{k}={_fmt(i[k], 0).strip()}" for k in ("V_A", "V_Y"))
    r = " ".join(f"{k}={_fmt(i[k], 0).strip()}" for k in ("rho_y", "rho_g"))
    line = (f"{v} {where(('V_A', 'V_Y'), 'generation' if own else 'generations')} "
            f"{r} {where(('rho_y', 'rho_g'), 'their own matings, generation' if own else 'mates of generations')}")
    given = [k for k in ("V_A", "V_Y", "rho_y", "rho_g") if src.get(k) == "given"]
    if given and len(given) < 4:
        line += f" (given: {', '.join(given)})"
    return line


def _theory_inputs(vals, idx: np.ndarray, generations, unions_rows: np.ndarray, pop,
                   theory: dict) -> dict:
    """Measured V_A, V_Y over ``idx`` and rho_y, rho_g over the union rows, with ``theory``
    overriding; generations recorded per input."""
    mo = np.asarray(pop.unions.mother)[unions_rows]
    fa = np.asarray(pop.unions.father)[unions_rows]
    measured = {"V_A": _var(vals.get("A_total", idx)), "V_Y": _var(vals.get("y", idx)),
                "rho_y": _corr(vals.get("y", mo), vals.get("y", fa)),
                "rho_g": _corr(vals.get("A_total", mo), vals.get("A_total", fa))}
    mate_gens = sorted({int(g) - 1 for g in np.asarray(pop.unions.generation)[unions_rows].tolist()})
    out = {k: float(theory.get(k, measured[k])) for k in measured}
    out["n_mate_pairs"] = int(unions_rows.size)
    out["source"] = {k: ("given" if k in theory else "measured") for k in measured}
    gen_of = {"V_A": list(generations), "V_Y": list(generations), "rho_y": mate_gens, "rho_g": mate_gens}
    out["generations"] = {k: (None if k in theory else gen_of[k]) for k in measured}
    return out


def _kind_name(kind) -> tuple[str, PathSignature | None, bool]:
    """(display name, signature, symmetric) of a class name or a PathSignature."""
    if isinstance(kind, PathSignature):
        return signature_name(kind), kind, kind.proband_A_case == kind.proband_B_case
    from ..population.relatives import ALPHA_CLASS_NAMES

    name = str(kind).strip().lower()
    name = ALPHA_CLASS_NAMES.get(name, name)
    return name, CLASS_SIGNATURES.get(name), name not in _ORDERED


def relative_covariance(cohort, trait: str, kinds: Sequence | None = None, *,
                        values: Sequence = ("y", "A_total"),
                        theory: Mapping[str, float] | None = None) -> RelativeCovariance:
    """Covariance and correlation between relatives, per class, with the theory's prediction.

    Parameters
    ----------
    cohort : Cohort
        Pairs are taken among its members (both relatives must be members; the relatives a path
        runs through need not be).
    trait : str
    kinds : sequence, optional
        Relationship classes: names of `population.relatives` (``"full_siblings"``,
        ``"parent_offspring"``, ...), alpha names (``"full_sibs"``), or
        `theory.relatives.PathSignature` values. Default `DEFAULT_KINDS`.
    values : sequence of value labels
        Default ``("y", "A_total")``: the phenotype and the additive genetic value. Any
        component name works for the simulated moments.
    theory : mapping, optional
        Inputs of the prediction to use instead of the measured ones: any of ``V_A``, ``V_Y``,
        ``rho_y``, ``rho_g`` (for every class, spouses included).

    Returns
    -------
    RelativeCovariance
        ``print(result)`` shows the table.

    Notes
    -----
    Simulated moments: symmetric classes (siblings, cousins, spouses) use both orders of each
    pair (double-entry), ordered ones (parent, child) the pair as listed; ``ddof=0``. Pairs
    overlap (a sibship of three gives three pairs), so the sampling error of a correlation is
    larger than ``(1 - r^2) / sqrt(n_pairs)``.

    Predictions (writeup ``eq:path-product`` with ``eq:proband-correction``): for ``"y"``,
    ``predicted_cov(signature, V_A, rho_y, rho_g, phenotypic=True)`` and
    ``pred_corr = pred_cov / V_Y``; for ``"A_total"``, ``phenotypic=False`` and
    ``pred_corr = pred_cov / V_A``; other values get no prediction. The theory is primary
    phenotypic AM on ``y = g + e`` at equilibrium, with ``e`` independent between relatives:
    shared environment, transmission or parental genetic effects show up as the gap between
    the two columns, which is the point. Measured inputs: ``V_A = Var(A_total)`` and
    ``V_Y = Var(y)`` over the whole cohort, ``rho_y`` and ``rho_g`` pooled over the unions that
    produced the cohort's generations (pooled over matching rounds; the class-level signature
    carries no rounds); ``inputs["generations"]`` and the printed table say which generations
    each was measured on. Founders-only cohorts have no measured mate correlation, so their
    predictions are NaN unless ``theory`` supplies one.

    The spouse class is the exception: its inputs come from the spouses' own generation(s)
    (``V_A``, ``V_Y`` over the cohort's members of the generations its spouse pairs belong to)
    and their own matings (``rho_y``, ``rho_g`` over the unions of those generations), in
    ``inputs["spouses"]``. Its prediction ``V_A rho_y^2 / rho_g`` tests ``rho_g = rho_y h2``
    and nothing else, so inputs pooled across generations bias it: in the validation study
    (``docs/validation_report.md``, section 3) a cohort of two generations three generations
    into assortative mating gave a predicted-to-measured ratio of about 1.04 with pooled inputs
    and 1.00 with the spouses' own. The other classes span generations by construction, so they
    keep the cohort-pooled inputs.
    """
    pop = cohort.pop
    vals = _Values(pop, trait)
    kinds = DEFAULT_KINDS if kinds is None else (kinds if isinstance(kinds, (list, tuple)) else [kinds])
    labels = [vals.label(v) for v in values]
    idx = cohort.idx
    columns = {lab: vals.get(lab, idx) for lab in labels}
    theory = dict(theory or {})
    unknown = set(theory) - {"V_A", "V_Y", "rho_y", "rho_g"}
    if unknown:
        raise ValueError(f"theory takes V_A, V_Y, rho_y, rho_g; got {sorted(unknown)}")
    union_gen = np.asarray(pop.unions.generation)
    gens = [x for x in cohort.generations if x > 0]
    rows_u = np.flatnonzero(np.isin(union_gen, gens))
    inputs = _theory_inputs(vals, idx, cohort.generations, rows_u, pop, theory)
    inputs["spouses"] = None
    member_gen = np.asarray(pop.individuals.generation)[idx]

    rows = []
    for kind in kinds:
        name, sig, symmetric = _kind_name(kind)
        pairs = cohort.pairs(kind)
        a, b = pairs[:, 0], pairs[:, 1]
        use = inputs
        if sig is not None and sig == CLASS_SIGNATURES["spouses"]:
            sg = sorted(set(member_gen[a].tolist()) | set(member_gen[b].tolist()))
            if sg:
                own = _theory_inputs(vals, idx[np.isin(member_gen, sg)], sg,
                                     np.flatnonzero(np.isin(union_gen, [x + 1 for x in sg])), pop, theory)
                inputs["spouses"] = use = own
        V_A, V_Y, rho_y, rho_g = (use[k] for k in ("V_A", "V_Y", "rho_y", "rho_g"))
        for lab in labels:
            cov, corr = _pair_moments(columns[lab], a, b, symmetric)
            pc = pr = math.nan
            if sig is not None and lab in ("y", "A_total"):
                try:
                    pc = float(predicted_cov(sig, V_A, rho_y, rho_g, phenotypic=(lab == "y"),
                                             rho_y_by_round="pooled"))
                except (ValueError, ZeroDivisionError):
                    pc = math.nan
                pr = _ratio(pc, V_Y if lab == "y" else V_A)
            rows.append({"kind": name, "value": lab, "n_pairs": int(pairs.shape[0]), "cov": cov,
                         "corr": corr, "pred_cov": pc, "pred_corr": pr,
                         "signature": signature_name(sig) if sig is not None else None,
                         "inputs": "spouses" if use is not inputs else "cohort"})
    return RelativeCovariance(trait=trait, n=cohort.n, generations=cohort.generations,
                              rows=rows, inputs=inputs)
