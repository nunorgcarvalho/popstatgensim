"""Named bundles of requests: the measuring functions that ``cohort.measure`` used to hold.

Integration design, section 3.8. Each bundle builds quantity requests (``*_requests``),
evaluates them with `quantities.evaluate`, and wraps the measurements in the record it has
always returned, with its printed table:

- `mate_correlations` -> `MateCorrelations`: ``corr(v[i], v[j]; pairs=mates, symmetrize=false)``
  per matching round (``by=round``) and pooled, on the generation that mated (or, for a cohort,
  on the matings that produced it: ``members=parents``).
- `segregation_variance` -> float: ``var(g - 0.5*g[mother] - 0.5*g[father])``.
- `am_quantities` -> `AMMeasurements`: ``var(g)``, ``var(y)``, ``var(e)``, ``corr(g, e)``, the
  mate correlations of the parents' matings, the segregation variance, the parents' moments, and
  the site-level sums over ``g``'s effects (``sum(beta_std**4; over=sites, sites=causal)``, the
  disequilibrium and drift requests of `quantities.site`) and the function ``M_e``.
- `relative_covariance` -> `RelativeCovariance`: ``cov`` and ``corr`` of ``v[i], v[j]`` per
  relation (double entry for symmetric ones), next to ``theory.relatives.predicted_cov``.

Value labels
------------
Functions taking ``values`` accept, per trait: ``"y"`` (the observed value), ``"g"`` (the
genetic value of the individual's own genotype, additive, dominance and gene-by-gene
interaction, as in `traits.Truth`), ``"g_add"`` (its additive part), ``"e"`` (``latent -
g``), any component name of the trait (``"additive"``, ``"noise"``, ``"transmission"``, ...), ``"liability"``, or
``"trait.component"`` for another trait. Variances and covariances are population moments
(``ddof=0``).

Scales
------
Per-allele effects are fixed for the whole simulation and every genetic value is
``sum_j b_j (x_j - 2 p0_j)``, centered on the reference frequencies ``p0`` (the founder model's
root (ancestral) frequencies, `founders.Founders.freq`). So genetic
values, their variances and covariances are on the trait's own scale and comparable across
generations; nothing is re-standardized per generation. *Standardized* effects, where a formula
needs them (``M_e``, ``sum beta^2 a_kk``), are ``beta_j = b_j sqrt(2 p0_j (1 - p0_j))``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from ..population.relations import RELATIONS, get_relation
from ..theory.relatives import PathSignature, predicted_cov, signature_name
from .evaluate import evaluate

__all__ = [
    "AMMeasurements",
    "MateCorrelations",
    "RelativeCovariance",
    "DEFAULT_KINDS",
    "am_quantities",
    "mate_correlations",
    "mate_correlation_requests",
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


def _generation_ids(pop, g: int) -> np.ndarray:
    rows = pop.individuals.generation_slice(g)
    return np.arange(rows.start, rows.stop, dtype=np.int64)


def _v(label, role: str | None = None) -> str:
    """A value label as a variable reference of the grammar, at a role."""
    text = "y" if label is None else str(label)
    return text if role is None else f"{text}[{role}]"


def _scalar(m) -> float:
    return math.nan if m.value is None else float(m.value)


def _by_label(m) -> dict:
    """{label: value} of a measurement with one index level (empty when it has no rows)."""
    if m.index is None:
        return {}
    return dict(zip(m.index["labels"], m.value))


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
        Value labels (see the module notes), e.g. ``["y", "g"]``.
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
    from ``Truth.relatives["mates"]``, which uses both orders.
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
        """Pooled correlation of ``g`` between mates (NaN if not measured)."""
        return self.corr.get("g", math.nan)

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


def mate_correlation_requests(trait: str, values: Sequence, members: str = "both") -> list[dict]:
    """The requests of `mate_correlations`: pooled and per-round correlations and pair counts."""
    base = {"pairs": "mates", "members": members, "symmetrize": False, "trait": trait}
    out = [{"id": "n_pairs", "quantity": {"stat": "count", "args": [], **base}},
           {"id": "n_pairs_by_round", "quantity": {"stat": "count", "args": [], **base, "by": "round"}}]
    for lab in values:
        args = [_v(lab, "i"), _v(lab, "j")]
        out.append({"id": f"corr:{lab}", "quantity": {"stat": "corr", "args": args, **base}})
        out.append({"id": f"corr_by_round:{lab}",
                    "quantity": {"stat": "corr", "args": args, **base, "by": "round"}})
    return out


def mate_correlations(pop, trait: str, *, generation: int = -1, individuals=None,
                      values: Sequence = ("y", "g")) -> MateCorrelations:
    """Realized correlations between mates, per matching round and pooled.

    Parameters
    ----------
    pop : Population
    trait : str
    generation : int
        Offspring generation (negative counts from the latest): the unions measured are those
        that produced it, childless ones included (the mates of generation ``generation - 1``).
        Must be at least 1.
    individuals : array of global indices, optional
        Instead of ``generation``: the unions that produced these individuals (childless unions
        are then not included).
    values : sequence of value labels
        Default ``("y", "g")``: ``rho_y`` and ``rho_g``.

    Returns
    -------
    MateCorrelations
        Correlations of (mother's value, father's value), without double entry: the requests
        are ``corr(v[i], v[j]; pairs=mates, symmetrize=false)`` (mate pairs are listed
        female first), pooled and ``by=round``. NaN for fewer than two unions or a constant
        value.
    """
    pop.architecture.spec[trait]                          # KeyError for an unknown trait
    labels = [_v(v) for v in values]
    if individuals is None:
        gen = _generation_index(pop, generation)
        if gen == 0:
            raise ValueError("generation 0 (the founders) was not produced by mating")
        cohort, members = _generation_ids(pop, gen - 1), "both"
    else:
        gen = None
        cohort, members = np.asarray(individuals, dtype=np.int64).reshape(-1), "parents"
    ms = {m.id: m for m in evaluate(pop, cohort, mate_correlation_requests(trait, labels, members))}
    n_by = {int(r): int(c) for r, c in _by_label(ms["n_pairs_by_round"]).items()}
    rounds = sorted(n_by)
    corr = {lab: _scalar(ms[f"corr:{lab}"]) for lab in labels}
    by_round = {r: {} for r in rounds}
    for lab in labels:
        per = _by_label(ms[f"corr_by_round:{lab}"])
        for r in rounds:
            by_round[r][lab] = float(per[r])
    return MateCorrelations(trait=trait, generation=gen, values=labels,
                            n_pairs=int(ms["n_pairs"].value), corr=corr, rounds=rounds,
                            n_pairs_by_round=n_by, corr_by_round=by_round)


# -- segregation variance ---------------------------------------------------------------------

def segregation_variance(pop, trait: str, *, value: str = "g", generation: int = -1,
                         individuals=None) -> float:
    """Variance of offspring values around their parents' mean, ``Var(g_o - (g_m + g_f) / 2)``.

    The request ``var(v - 0.5*v[mother] - 0.5*v[father])`` over the offspring with both parents
    recorded.

    Parameters
    ----------
    pop : Population
    trait : str
    value : str
        Value label (default ``"g"``, the genetic value of the own genotype).
    generation : int
        Offspring generation (default the latest); or give ``individuals``.
    individuals : array of global indices, optional
        The offspring to use. Members without both parents are left out.

    Returns
    -------
    float
        On the trait's scale. The writeup predicts ``0.5 V_A (1 - rho_g)``
        (``theory.am.predict_seg_var``).

    Raises
    ------
    ValueError
        If no offspring has two recorded parents.
    """
    pop.architecture.spec[trait]
    ind = (_generation_ids(pop, _generation_index(pop, generation)) if individuals is None
           else np.asarray(individuals, dtype=np.int64).reshape(-1))
    v = _v(value)
    m = evaluate(pop, ind, {"stat": "var", "args": [f"{v} - 0.5 * {v}[mother] - 0.5 * {v}[father]"],
                            "trait": trait})[0]
    if not m.n_units:
        raise ValueError("no offspring with two recorded parents (founders have none)")
    return float(m.value)


# -- AM quantities ----------------------------------------------------------------------------

@dataclass
class AMMeasurements:
    r"""Realized quantities of one generation that the AM equilibrium predictions need.

    ``V_A``, ``V_Y``, ``h2`` describe the measured individuals (generation ``generation``);
    ``rho_y`` and ``rho_g`` describe the **mating that produced them** (their parents'
    unions, pooled over matching rounds; ``rho_y_by_round`` per round), and ``var_seg`` is the
    variance of their genetic values around their parents' mean. At equilibrium the
    generations coincide; the labeling is exact so a burn-in can be read honestly.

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
        ``Var(g)``: the realized variance of the genetic value of the own genotype (the additive
        variance when the trait has only additive genetic components), what the writeup predicts.
    V_Y : float
        ``Var(y)``.
    h2 : float
        ``V_A / V_Y`` (absorbs the realized genetic-environmental covariance).
    V_E : float
        ``Var(e)``, ``e = latent - g`` (``Var(y - g)`` for a trait without a link): everything
        that is not a function of the own genotype (parental genetic effects,
        transmission, groups, noise).
    h2_cov_free : float
        ``V_A / (V_A + V_E)``, the writeup's definition under its ``GE-indep`` assumption
        (prefer it when feeding the predictions).
    corr_g_e : float
        ``Corr(g, e)``, what ``GE-indep`` assumes to be zero.
    rho_y, rho_g : float or None
        Pooled mate correlations of ``y`` and ``g`` (None for the founders).
    rho_y_by_round : dict or None
        Round -> realized ``rho_y``.
    n_mate_pairs : int or None
    var_seg : float or None
        `segregation_variance` of ``g``.
    parent_V_A, parent_V_Y, parent_h2 : float or None
        The same moments in the parents' generation (one generation earlier).
    genic_V_A : float
        ``sum_j 2 p0_j (1 - p0_j) b_j^2 = sum_j beta_j^2`` over ``g``'s causal sites: the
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
        Over ``g``'s causal sites (the alpha averaged over every site).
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


def _ratio(a: float, b: float) -> float:
    return a / b if (b > 0 and not math.isnan(b)) else math.nan


#: Requests of the drift diagnostic (``drift_summary`` combines them): the cohort's allele
#: frequencies ``p_now`` against the reference frequencies ``p`` at every site.
_DRIFT = {
    "mean_het_now": "mean(2*p_now*(1 - p_now); over=sites)",
    "mean_het_base": "mean(2*p*q; over=sites)",
    "mean_abs_dp": "mean(abs(p_now - p); over=sites)",
    "max_abs_dp": "quantile(abs(p_now - p); p=1, over=sites)",
    "mean_rel_dp": "mean(abs(p_now - p) / p; over=sites, where=p > 0)",
    "max_rel_dp": "quantile(abs(p_now - p) / p; p=1, over=sites, where=p > 0)",
    "mean_rel_dsd": ("mean(abs(sqrt(2*p_now*(1 - p_now)) - sqrt(2*p*q)) / sqrt(2*p*q); "
                     "over=sites, where=p*q > 0)"),
    "max_rel_dsd": ("quantile(abs(sqrt(2*p_now*(1 - p_now)) - sqrt(2*p*q)) / sqrt(2*p*q); p=1, "
                    "over=sites, where=p*q > 0)"),
    "n_lost": "count(; over=sites, where=p_now == 0 or p_now == 1)",
    "n_lost_base": "count(; over=sites, where=p == 0 or p == 1)",
    "M": "count(; over=sites)",
}


def drift_requests() -> list[dict]:
    """The requests of the drift diagnostic, ids prefixed ``drift.``."""
    return [{"id": f"drift.{k}", "quantity": q} for k, q in _DRIFT.items()]


def drift_summary(ms: Mapping) -> dict:
    """The drift dict (``rel_dhet``, ``mean_het_now``, ... ``M``) from the evaluated
    `drift_requests`, keyed by id."""
    out = {k: _scalar(ms[f"drift.{k}"]) for k in _DRIFT}
    for k in ("n_lost", "n_lost_base", "M"):
        out[k] = int(out[k])
    het_now, het_base = out["mean_het_now"], out["mean_het_base"]
    out["rel_dhet"] = het_now / het_base - 1.0 if het_base > 0 else math.nan
    return {"rel_dhet": out.pop("rel_dhet"), **out}


def am_quantities(pop, trait: str, *, generation: int = -1, individuals=None,
                  hw_departure: bool = True, drift: bool = True) -> AMMeasurements:
    """Measure every quantity the AM equilibrium predictions need
    (`cohort.measure.compare_to_theory`).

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
        individuals at ``g``'s causal sites, in blocks).
    drift : bool
        Compute the drift diagnostic (one streaming pass over every site for the measured
        individuals); ``genic_V_A_current`` then reuses those frequencies.

    Returns
    -------
    AMMeasurements
        See its docstring for the definition and scale of every field.
    """
    pop.architecture.spec[trait]
    if individuals is None:
        gen = _generation_index(pop, generation)
        ind = _generation_ids(pop, gen)
    else:
        ind = np.asarray(individuals, dtype=np.int64).reshape(-1)
        gens = np.unique(np.asarray(pop.individuals.generation)[ind])
        gen = int(gens[0]) if gens.size == 1 else None
    causal = "over=sites, sites=causal"
    reqs = [{"id": k, "quantity": q, "args": {"trait": trait}} for k, q in (
        ("V_A", "var(g)"), ("V_Y", "var(y)"), ("V_E", "var(e)"), ("corr_g_e", "corr(g, e)"),
        ("genic_V_A", f"sum(2*p*q*beta**2; {causal})"), ("M_e", "M_e"),
        ("sum_beta4", f"sum(beta_std**4; {causal})"),
        ("genic_V_A_current", f"sum(2*p_now*(1 - p_now)*beta**2; {causal})"))]
    if drift:
        reqs.extend(drift_requests())
    if hw_departure:
        reqs.extend({"id": k, "quantity": q, "args": {"trait": trait}} for k, q in (
            ("sum_beta2_a", f"sum(beta**2 * D_nongametic; {causal})"),
            ("mean_a_kk", f"mean(D_nongametic / (2*p*q); {causal}, where=p*q > 0)"),
            ("max_abs_a_kk", f"quantile(abs(D_nongametic / (2*p*q)); p=1, {causal}, where=p*q > 0)")))
    ms = {m.id: m for m in evaluate(pop, ind, reqs)}
    V_A, V_Y, V_E = (_scalar(ms[k]) for k in ("V_A", "V_Y", "V_E"))
    hw = {k: _scalar(ms[k]) for k in ("sum_beta2_a", "mean_a_kk", "max_abs_a_kk")} if hw_departure else {}
    drift_d = None
    if drift:
        drift_d = drift_summary(ms)
        drift_d["generations_elapsed"] = gen
    out = AMMeasurements(generation=gen, trait=trait, n=int(ind.size), V_A=V_A, V_Y=V_Y,
                         h2=_ratio(V_A, V_Y), V_E=V_E, h2_cov_free=_ratio(V_A, V_A + V_E),
                         corr_g_e=_scalar(ms["corr_g_e"]), genic_V_A=_scalar(ms["genic_V_A"]),
                         genic_V_A_current=_scalar(ms["genic_V_A_current"]),
                         M_e=_scalar(ms["M_e"]), sum_beta4=_scalar(ms["sum_beta4"]),
                         sum_beta2_a=hw.get("sum_beta2_a"), mean_a_kk=hw.get("mean_a_kk"),
                         max_abs_a_kk=hw.get("max_abs_a_kk"), drift=drift_d)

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
        pVA, pVY = (_scalar(m) for m in evaluate(
            pop, parents, [{"id": "V_A", "quantity": "var(g)", "args": {"trait": trait}},
                           {"id": "V_Y", "quantity": "var(y)", "args": {"trait": trait}}]))
        out.parent_V_A, out.parent_V_Y, out.parent_h2 = pVA, pVY, _ratio(pVA, pVY)
    return out


# -- relative covariances -----------------------------------------------------------------------

#: Default classes of `relative_covariance`.
DEFAULT_KINDS = ("mates", "parent_offspring", "full_siblings", "half_siblings",
                 "grandparent_grandchild", "avuncular", "first_cousins")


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
        ``"mates"`` for the mate class, whose prediction uses ``inputs["mates"]``).
    inputs : dict
        ``V_A``, ``V_Y``, ``rho_y``, ``rho_g`` the predictions of every class but mates used,
        ``n_mate_pairs``, ``source`` per input (``"measured"`` or ``"given"``), and
        ``generations`` per input: the generations whose individuals it was measured on (for
        ``rho_y`` and ``rho_g``, the mates' generations), None for a given input. With a mate
        class, ``mates`` holds the same keys for the mates' own generation and matings
        (None when the cohort has no mate pairs).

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
        if i.get("mates"):
            head += "\nmates: theory at " + _inputs_line(i["mates"], own=True)
        w = max([len("class")] + [len(r["kind"]) for r in self.rows]) + 2
        wv = max([len("value")] + [len(r["value"]) for r in self.rows]) + 2
        lines = [head, "class".ljust(w) + "value".ljust(wv) + "pairs".rjust(8) + "cov".rjust(10)
                 + "corr".rjust(10) + "pred_cov".rjust(10) + "pred_corr".rjust(10)]
        for r in self.rows:
            lines.append(r["kind"].ljust(w) + r["value"].ljust(wv) + _fmt(r["n_pairs"], 8)
                         + _fmt(r["cov"]) + _fmt(r["corr"]) + _fmt(r["pred_cov"])
                         + _fmt(r["pred_corr"]))
        return "\n".join(lines)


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


def _theory_inputs(pop, trait, idx: np.ndarray, generations, mate_gens_census, theory: dict) -> dict:
    """Measured V_A, V_Y over ``idx`` and rho_y, rho_g over the matings of the census of
    ``mate_gens_census`` (mother with father), with ``theory`` overriding; generations recorded
    per input."""
    census = (np.concatenate([_generation_ids(pop, g) for g in mate_gens_census])
              if len(mate_gens_census) else np.zeros(0, np.int64))
    mates = {"pairs": "mates", "symmetrize": False, "trait": trait}
    va, vy = evaluate(pop, idx, [{"id": "V_A", "quantity": "var(g)", "args": {"trait": trait}},
                                 {"id": "V_Y", "quantity": "var(y)", "args": {"trait": trait}}])
    ry, rg, n, by_gen = evaluate(pop, census, [
        {"id": "rho_y", "quantity": {"stat": "corr", "args": ["y[i]", "y[j]"], **mates}},
        {"id": "rho_g", "quantity": {"stat": "corr", "args": ["g[i]", "g[j]"], **mates}},
        {"id": "n", "quantity": {"stat": "count", "args": [], **mates}},
        {"id": "by_gen", "quantity": {"stat": "count", "args": [], **mates, "by": "generation[i]"}}])
    measured = {"V_A": _scalar(va), "V_Y": _scalar(vy), "rho_y": _scalar(ry), "rho_g": _scalar(rg)}
    mate_gens = sorted(int(g) for g, c in _by_label(by_gen).items() if c > 0)
    out = {k: float(theory.get(k, measured[k])) for k in measured}
    out["n_mate_pairs"] = int(n.value)
    out["source"] = {k: ("given" if k in theory else "measured") for k in measured}
    gen_of = {"V_A": list(generations), "V_Y": list(generations), "rho_y": mate_gens, "rho_g": mate_gens}
    out["generations"] = {k: (None if k in theory else gen_of[k]) for k in measured}
    return out


def _kind_name(kind) -> tuple[str, PathSignature | None, bool]:
    """(display name, signature, symmetric) of a class name or a PathSignature."""
    if isinstance(kind, PathSignature):
        return signature_name(kind), kind, kind.proband_A_case == kind.proband_B_case
    rel = get_relation(kind)
    return rel.name, rel.signature, rel.symmetric


def _pairs_option(kind):
    if isinstance(kind, PathSignature):
        return {"path": [kind.sum_N_lin, kind.sum_N_o, [list(c) for c in kind.mating_chains],
                         kind.proband_A_case, kind.proband_B_case]}
    return get_relation(kind).name


def relative_covariance(cohort, trait: str, kinds: Sequence | None = None, *,
                        values: Sequence = ("y", "g"),
                        theory: Mapping[str, float] | None = None) -> RelativeCovariance:
    """Covariance and correlation between relatives, per class, with the theory's prediction.

    Parameters
    ----------
    cohort : Cohort
        Pairs are taken among its members (both relatives must be members; the relatives a path
        runs through need not be).
    trait : str
    kinds : sequence, optional
        Relationship classes: names in `population.relations` (``"full_siblings"``,
        ``"parent_offspring"``, ...), or `theory.relatives.PathSignature` values. Default
        `DEFAULT_KINDS`.
    values : sequence of value labels
        Default ``("y", "g")``: the phenotype and the genetic value of the own genotype. Any component name
        works for the simulated moments.
    theory : mapping, optional
        Inputs of the prediction to use instead of the measured ones: any of ``V_A``, ``V_Y``,
        ``rho_y``, ``rho_g`` (for every class, mates included).

    Returns
    -------
    RelativeCovariance
        ``print(result)`` shows the table.

    Notes
    -----
    Simulated moments are the requests ``cov(v[i], v[j]; pairs=<class>)`` and
    ``corr(v[i], v[j]; pairs=<class>)``: symmetric classes (siblings, cousins, mates) use both
    orders of each pair (double entry), ordered ones (parent, child) the pair as listed;
    ``ddof=0``. Pairs overlap (a sibship of three gives three pairs); the measurements carry a
    family jackknife standard error for that reason.

    Predictions (writeup ``eq:path-product`` with ``eq:proband-correction``): for ``"y"``,
    ``predicted_cov(signature, V_A, rho_y, rho_g, phenotypic=True)`` and
    ``pred_corr = pred_cov / V_Y``; for ``"g"``, ``phenotypic=False`` and
    ``pred_corr = pred_cov / V_A``; other values get no prediction. The theory is primary
    phenotypic AM on ``y = g + e`` at equilibrium, with ``e`` independent between relatives:
    shared environment, transmission or parental genetic effects show up as the gap between
    the two columns, which is the point. Measured inputs: ``V_A = Var(g)`` and ``V_Y = Var(y)``
    over the whole cohort, ``rho_y`` and ``rho_g`` over the matings that produced the cohort's
    generations (all of them, mother with father, pooled over matching rounds);
    ``inputs["generations"]`` and the printed table say which generations each was measured
    on. Founders-only cohorts have no measured mate correlation, so their predictions are NaN
    unless ``theory`` supplies one.

    The mate class is the exception: its inputs come from the mates' own generation(s)
    (``V_A``, ``V_Y`` over the cohort's members of the generations its mate pairs belong to)
    and their own matings, in ``inputs["mates"]``. Its prediction ``V_A rho_y^2 / rho_g`` tests
    ``rho_g = rho_y h2`` and nothing else, so inputs pooled across generations bias it (in the
    validation study, ``docs/validation_report.md`` section 3, a cohort of two generations
    three generations into assortative mating gave a predicted-to-measured ratio of about 1.04
    with pooled inputs and 1.00 with the mates' own).
    """
    pop = cohort.pop
    pop.architecture.spec[trait]
    kinds = DEFAULT_KINDS if kinds is None else (kinds if isinstance(kinds, (list, tuple)) else [kinds])
    labels = [_v(v) for v in values]
    idx = cohort.idx
    theory = dict(theory or {})
    unknown = set(theory) - {"V_A", "V_Y", "rho_y", "rho_g"}
    if unknown:
        raise ValueError(f"theory takes V_A, V_Y, rho_y, rho_g; got {sorted(unknown)}")
    gens = [x for x in cohort.generations if x > 0]
    inputs = _theory_inputs(pop, trait, idx, cohort.generations, [g - 1 for g in gens], theory)
    inputs["mates"] = None
    member_gen = np.asarray(pop.individuals.generation)[idx]

    rows = []
    for kind in kinds:
        name, sig, _ = _kind_name(kind)
        base = {"pairs": _pairs_option(kind), "members": "both", "trait": trait}
        reqs = [{"id": "n", "quantity": {"stat": "count", "args": [], **base}}]
        for lab in labels:
            for stat in ("cov", "corr"):
                reqs.append({"id": f"{stat}:{lab}",
                             "quantity": {"stat": stat, "args": [_v(lab, "i"), _v(lab, "j")], **base}})
        use = inputs
        is_mates = sig is not None and sig == RELATIONS["mates"].signature
        if is_mates:
            reqs.append({"id": "gens", "quantity": {"stat": "count", "args": [], **base,
                                                    "by": "generation[i]"}})
        ms = {m.id: m for m in evaluate(pop, idx, reqs)}
        n_pairs = int(ms["n"].value)
        if is_mates:
            sg = sorted(int(g) for g, c in _by_label(ms["gens"]).items() if c > 0)
            if sg:
                own = _theory_inputs(pop, trait, idx[np.isin(member_gen, sg)], sg, sg, theory)
                inputs["mates"] = use = own
        V_A, V_Y, rho_y, rho_g = (use[k] for k in ("V_A", "V_Y", "rho_y", "rho_g"))
        for lab in labels:
            cov, corr = _scalar(ms[f"cov:{lab}"]), _scalar(ms[f"corr:{lab}"])
            pc = pr = math.nan
            if sig is not None and lab in ("y", "g"):
                try:
                    pc = float(predicted_cov(sig, V_A, rho_y, rho_g, phenotypic=(lab == "y"),
                                             rho_y_by_round="pooled"))
                except (ValueError, ZeroDivisionError):
                    pc = math.nan
                pr = _ratio(pc, V_Y if lab == "y" else V_A)
            rows.append({"kind": name, "value": lab, "n_pairs": n_pairs, "cov": cov,
                         "corr": corr, "pred_cov": pc, "pred_corr": pr,
                         "signature": signature_name(sig) if sig is not None else None,
                         "inputs": "mates" if use is not inputs else "cohort"})
    return RelativeCovariance(trait=trait, n=cohort.n, generations=cohort.generations,
                              rows=rows, inputs=inputs)
