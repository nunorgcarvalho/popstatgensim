"""Path signatures and the closed-form covariance between relatives under assortative mating.

This module implements section "Tracing paths between relatives" of the
``relative_covariance`` writeup (popstatgenwriteups) and is independent of any population
object: it works on :class:`PathSignature` values, which
:meth:`popstatgensim.population.pedigree.Pedigree.relate` produces from a pedigree.

Vocabulary (the writeup's). The pedigree is a graph with undirected **mating edges** and
directed **meiosis edges**. A **path** between probands A and B alternates **lineal chains**
(``N_lin`` meioses each) and **mating chains** (``N_mu`` matings each); no individual repeats.
Oriented from older to younger chain, it is a chain digraph in which each mating chain has
out-degree ``N_o`` in {0, 1, 2}. A proband is a **sink** (youngest on its lineal chain), a
**source** (oldest on it) or sits on a **terminal mating** chain (no lineal chain of its own).

The genetic covariance carried by a path is (eq:path-product)::

    Cov[g_A, g_B] = V_A ((1 + rho_g)/2)^(sum N_lin - sum N_o) prod_j w_j
    w_j = 2^-N_o sum_{n=0}^{N_o} C(N_o, n) c(|N_mu - n|)        (eq:chain-weight)
    c(0) = 1,  c(k) = rho_g rho_y^(k-1) for k >= 1

and the phenotypic covariance multiplies by one proband correction per proband
(eq:proband-correction): 1 for a sink, (1 + rho_y)/(1 + rho_g) for a source, rho_y/rho_g for
a terminal-mating proband.

``N_S`` (the writeup's count of shared parents) is deliberately not implemented: it is a
presentational reparameterization, and the binomial form above reproduces all of its cases,
including the boundary its ``N_S = 0`` row needs a side condition for.

Every function here is polymorphic in ``V_A``, ``rho_y`` and ``rho_g``: passing sympy symbols
returns the closed form symbolically, which is how it is checked against the writeup's algebra.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import comb
from typing import Any

__all__ = [
    "PROBAND_CASES",
    "KNOWN_SIGNATURES",
    "PathSignature",
    "implied_covariance",
    "chain_weight",
    "proband_correction",
    "predicted_cov",
    "predicted_corr",
    "signature_name",
]

#: The three chain-digraph positions a proband can occupy (eq:proband-correction).
PROBAND_CASES = ("sink", "source", "terminal_mating")


def _is_zero(value: Any) -> bool:
    """Zero test that tolerates symbolic inputs (a symbol is never treated as zero)."""
    try:
        return abs(float(value)) < 1e-12
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class PathSignature:
    """Everything eq:path-product needs about a path, and nothing else.

    Parameters
    ----------
    sum_N_lin : int
        Total meioses over the path's lineal chains.
    sum_N_o : int
        Total out-degree over its mating chains; must equal the sum of the per-chain ``N_o``.
    mating_chains : tuple of (int, int)
        One ``(N_mu, N_o)`` per mating chain, ``N_mu >= 0`` and ``N_o`` in {0, 1, 2}.
    proband_A_case, proband_B_case : str
        Chain-digraph position of each proband, one of :data:`PROBAND_CASES`.
    mating_round_ids : tuple of tuple of int, optional
        Per mating chain, the matching round of each mating edge crossed (round indices, not
        correlations; they become ``rho_y`` values only through ``rho_y_by_round`` in
        :func:`predicted_cov`).
    """

    sum_N_lin: int
    sum_N_o: int
    mating_chains: tuple[tuple[int, int], ...]
    proband_A_case: str = "sink"
    proband_B_case: str = "sink"
    mating_round_ids: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "mating_chains", tuple((int(m), int(o)) for m, o in self.mating_chains)
        )
        if self.mating_round_ids is not None:
            object.__setattr__(
                self,
                "mating_round_ids",
                tuple(tuple(int(r) for r in chain) for chain in self.mating_round_ids),
            )
        for case in (self.proband_A_case, self.proband_B_case):
            if case not in PROBAND_CASES:
                raise ValueError(
                    f"proband case must be one of {list(PROBAND_CASES)}, got {case!r}."
                )
        if self.sum_N_lin < 0:
            raise ValueError(f"sum_N_lin must be non-negative, got {self.sum_N_lin}.")
        for n_mu, n_o in self.mating_chains:
            if n_mu < 0:
                raise ValueError(f"N_mu must be non-negative, got {n_mu}.")
            if not 0 <= n_o <= 2:
                raise ValueError(f"N_o must be in {{0, 1, 2}}, got {n_o}.")
        total = sum(n_o for _, n_o in self.mating_chains)
        if self.sum_N_o != total:
            raise ValueError(
                f"sum_N_o ({self.sum_N_o}) must equal the sum of per-chain N_o ({total})."
            )

    @property
    def n_mating_chains(self) -> int:
        """Number of mating chains on the path."""
        return len(self.mating_chains)

    @property
    def total_N_mu(self) -> int:
        """Total matings crossed."""
        return sum(n_mu for n_mu, _ in self.mating_chains)

    @property
    def key(self) -> tuple:
        """Hashable canonical key, symmetric in the probands (used for names and dedup)."""
        return (
            self.sum_N_lin,
            self.sum_N_o,
            tuple(sorted(self.mating_chains)),
            tuple(sorted((self.proband_A_case, self.proband_B_case))),
        )

    @property
    def label_key(self) -> tuple:
        """Parameter-free ordering used to label a pair: fewest total steps first.

        Ties break on fewer meioses, then fewer matings, then fewer chains, then the
        systematic name, so labels are stable and reproducible whatever the parameters.
        """
        mu = self.total_N_mu
        return (self.sum_N_lin + mu, self.sum_N_lin, mu, self.n_mating_chains,
                self.systematic_name())

    def mating_chain_ends(self) -> tuple[tuple[bool, bool], ...]:
        """Per mating chain, whether the path enters it at a mate pair (an out-edge of the
        chain) at its first and at its last end, in path order from A to B.

        Read off the chain digraph: the first chain's first end is a pair exactly when proband
        A is a sink (A descends from that pair along its lineal chain); every lineal chain
        between two mating chains descends from a pair of exactly one of them (it is the
        out-edge of one and the in-edge of the other); and each chain's ends hold ``N_o``
        pairs. The last chain's last end must then be a pair exactly when B is a sink.
        """
        out, first = [], self.proband_A_case == "sink"
        for _, n_o in self.mating_chains:
            last = n_o - int(first)
            if last not in (0, 1):
                raise ValueError(f"signature {self.systematic_name()}: N_o of its mating chains "
                                 "does not fit its proband positions")
            out.append((first, bool(last)))
            first = not last
        if out and out[-1][1] != (self.proband_B_case == "sink"):
            raise ValueError(f"signature {self.systematic_name()}: N_o of its mating chains does "
                             "not fit its proband positions")
        return tuple(out)

    def swapped(self) -> "PathSignature":
        """The same path read from B to A."""
        return PathSignature(
            self.sum_N_lin, self.sum_N_o, tuple(reversed(self.mating_chains)),
            self.proband_B_case, self.proband_A_case,
            tuple(tuple(reversed(r)) for r in reversed(self.mating_round_ids))
            if self.mating_round_ids is not None else None,
        )

    def systematic_name(self) -> str:
        """A stable name derived from the signature, e.g. ``Lin6-Mu[2/0,3/2]-snk+src``."""
        chains = ",".join(f"{n_mu}/{n_o}" for n_mu, n_o in self.mating_chains)
        abbrev = {"sink": "snk", "source": "src", "terminal_mating": "tmu"}
        ends = "+".join(sorted((abbrev[self.proband_A_case], abbrev[self.proband_B_case])))
        return f"Lin{self.sum_N_lin}-Mu[{chains}]-{ends}"


#: Conventional names for the signatures that have them (the writeup's relationship table
#: plus the collateral classes the pedigree enumerates). Everything else is named by
#: :meth:`PathSignature.systematic_name`. A signature fixes only the total meioses, not how
#: they split between the two probands, so collateral classes with the same total share a
#: signature, a name and a prediction: first cousins and great-avuncular pairs are both
#: ``(4, 2, ((1, 2),))``. :class:`popstatgensim.population.pedigree.Path` keeps the split.
KNOWN_SIGNATURES: dict[tuple, str] = {
    (0, 0, (), ("sink", "sink")): "self",
    (1, 0, (), ("sink", "source")): "parent-offspring",
    (2, 0, (), ("sink", "source")): "grandparent",
    (3, 0, (), ("sink", "source")): "great-grandparent",
    (2, 2, ((1, 2),), ("sink", "sink")): "full siblings",
    (2, 2, ((2, 2),), ("sink", "sink")): "half siblings",
    (2, 2, ((3, 2),), ("sink", "sink")): "step siblings",
    (2, 2, ((4, 2),), ("sink", "sink")): "step-step siblings",
    (3, 2, ((1, 2),), ("sink", "sink")): "avuncular (full)",
    (3, 2, ((2, 2),), ("sink", "sink")): "avuncular (half)",
    (4, 2, ((1, 2),), ("sink", "sink")): "first cousins",
    (4, 2, ((2, 2),), ("sink", "sink")): "half first cousins",
    (5, 2, ((1, 2),), ("sink", "sink")): "first cousins once removed",
    (6, 2, ((1, 2),), ("sink", "sink")): "second cousins",
    (0, 0, ((1, 0),), ("terminal_mating", "terminal_mating")): "parent--parent (mates)",
    (2, 0, ((1, 0),), ("source", "source")): "parents of a married couple",
}


def signature_name(signature: PathSignature) -> str:
    """Conventional name of a signature if it has one, else its systematic name."""
    return KNOWN_SIGNATURES.get(signature.key, signature.systematic_name())


def implied_covariance(N_mu: int, rho_y: Any, rho_g: Any,
                       rho_y_chain: Sequence[Any] | None = None) -> Any:
    """``c(N_mu)`` of eq:chain-weight: genetic correlation at mating distance ``N_mu``.

    Parameters
    ----------
    N_mu : int
        Matings crossed. ``c(0) = 1`` and ``c(N_mu) = rho_g rho_y^(N_mu - 1)`` otherwise.
    rho_y, rho_g : float or sympy expression
        Phenotypic and genetic correlation between mates.
    rho_y_chain : sequence, optional
        The ``rho_y`` of each of the ``N_mu`` matings between the two individuals, in order
        (matching rounds can realize different ``rho_y``). The correlation is then
        ``h^2 prod(rho_y_chain)`` with ``h^2 = rho_g / rho_y``: eq:chain-y with one factor
        ``mu_j = rho_{y,j} / V_Y`` per mating crossed, read at the genetic level at both ends
        (eq:chain-g), which is ``rho_g rho_y^(N_mu - 1)`` when every mating has ``rho_y``.
    """
    N_mu = int(N_mu)
    if N_mu < 0:
        raise ValueError(f"N_mu must be non-negative, got {N_mu}.")
    if N_mu == 0:
        return 1.0
    if rho_y_chain is None:
        return rho_g * rho_y ** (N_mu - 1)
    vals = list(rho_y_chain)
    if len(vals) != N_mu:
        raise ValueError(
            f"rho_y_chain needs one rho_y per mating crossed ({N_mu}), got {len(vals)}."
        )
    if _is_zero(rho_y):
        raise ValueError("per-mating rho_y needs h^2 = rho_g / rho_y, which rho_y = 0 leaves "
                         "undefined.")
    prod: Any = rho_g / rho_y
    for v in vals:
        prod = prod * v
    return prod


def chain_weight(N_mu: int, N_o: int, rho_y: Any, rho_g: Any,
                 rho_y_chain: Sequence[Any] | None = None,
                 pair_ends: tuple[bool, bool] | None = None) -> Any:
    """``w_j`` of eq:chain-weight: ``2^-N_o sum_n C(N_o, n) c(|N_mu - n|)``.

    The binomial form is the single source of truth; it gives the three named cases
    ``(1, 2) -> (1 + rho_g)/2`` (full sibs), ``(2, 2) -> (1 + 2 rho_g + rho_g rho_y)/4``
    (half sibs) and ``(3, 2) -> rho_g ((1 + rho_y)/2)^2`` (step sibs) with no side condition.

    Parameters
    ----------
    rho_y_chain : sequence, optional
        The ``rho_y`` of each of the chain's ``N_mu`` matings, in the order of the path. The
        weight is then the average of ``c`` over the chain's entry points as eq:chain-weight
        defines it: write the chain as individuals ``X_0 .. X_{N_mu}``; an end reached along an
        in-edge is entered at its end individual, one reached along an out-edge at the mate
        pair ``(X_0, X_1)`` or ``(X_{N_mu - 1}, X_{N_mu})``; ``c(X_a, X_b)`` is 1 for ``a = b``
        and ``h^2 prod_{j=a}^{b-1} rho_{y,j}`` otherwise (`implied_covariance`). Each term uses
        the matings between its own two entry points, so the two ends of a chain enter
        symmetrically. With every ``rho_{y,j} = rho_y`` it is the binomial form.
    pair_ends : (bool, bool), optional
        Whether the path enters the chain at a mate pair (an out-edge) at its first and at its
        last end; needed with ``rho_y_chain`` when ``N_o = 1``
        (`PathSignature.mating_chain_ends`). ``N_o = 0`` and ``2`` imply it.
    """
    if not 0 <= N_o <= 2:
        raise ValueError(f"N_o must be in {{0, 1, 2}}, got {N_o}.")
    if N_mu < 0:
        raise ValueError(f"N_mu must be non-negative, got {N_mu}.")
    if rho_y_chain is not None:
        return _chain_weight_per_mating(N_mu, N_o, rho_y, rho_g, list(rho_y_chain), pair_ends)
    total: Any = 0.0
    for n in range(N_o + 1):
        total = total + comb(N_o, n) * implied_covariance(abs(N_mu - n), rho_y, rho_g)
    return total / (2 ** N_o)


def _chain_weight_per_mating(N_mu, N_o, rho_y, rho_g, vals, pair_ends):
    if len(vals) != N_mu:
        raise ValueError(
            f"rho_y_chain needs one rho_y per mating of the chain ({N_mu}), got {len(vals)}."
        )
    if pair_ends is None:
        if N_o == 1:
            raise ValueError("a chain with one out-edge (N_o = 1) and per-mating rho_y needs "
                             "pair_ends: which end the path enters at a mate pair")
        pair_ends = (N_o == 2, N_o == 2)
    pair_ends = (bool(pair_ends[0]), bool(pair_ends[1]))
    if sum(pair_ends) != N_o:
        raise ValueError(f"pair_ends {pair_ends} does not match N_o = {N_o}.")
    first = (0, 1) if pair_ends[0] else (0,)
    last = (N_mu - 1, N_mu) if pair_ends[1] else (N_mu,)
    total: Any = 0.0
    for a in first:
        for b in last:
            lo, hi = min(a, b), max(a, b)
            total = total + implied_covariance(hi - lo, rho_y, rho_g, rho_y_chain=vals[lo:hi])
    return total / (len(first) * len(last))


def proband_correction(case: str, rho_y: Any, rho_g: Any) -> Any:
    """``C_X`` of eq:proband-correction for a proband in chain-digraph position ``case``."""
    if case not in PROBAND_CASES:
        raise ValueError(f"case must be one of {list(PROBAND_CASES)}, got {case!r}.")
    if case == "sink":
        return 1.0
    if case == "source":
        if _is_zero(1 + rho_g):
            raise ValueError("rho_g = -1 makes the source proband correction singular.")
        return (1 + rho_y) / (1 + rho_g)
    if _is_zero(rho_g):
        raise ValueError(
            "rho_g = 0 makes the terminal-mating proband correction (rho_y/rho_g) singular."
        )
    return rho_y / rho_g


def _round_rho_y(mapping: Mapping[int, Any], round_id: int, default: Any) -> Any:
    try:
        value = mapping[round_id]
    except (KeyError, IndexError, TypeError):
        return default
    return default if value is None else value


def predicted_cov(signature: PathSignature, V_A: Any, rho_y: Any, rho_g: Any,
                  phenotypic: bool = True,
                  rho_y_by_round: Mapping[int, Any] | str | None = None) -> Any:
    """Covariance carried by one path: eq:path-product, times eq:proband-correction.

    Parameters
    ----------
    signature : PathSignature
        The path. Any signature works, named or not.
    V_A : float
        Additive genetic variance (pass the measured value).
    rho_y, rho_g : float
        Phenotypic and genetic correlation between mates (measured, not nominal).
    phenotypic : bool
        True returns ``Cov[y_A, y_B]`` (proband corrections applied), False ``Cov[g_A, g_B]``.
    rho_y_by_round : mapping or ``"pooled"`` or None
        How a mating chain that crosses several matching rounds is scored (DECISIONS D-0014).
        A mapping ``{round: realized rho_y}`` gives the per-round product; ``"pooled"`` asks
        for the writeup's literal single-``rho_y`` form. ``None`` raises when a chain crosses
        two or more distinct rounds, because pooling silently would be a wrong number rather
        than an error; single-round chains need no decision.

    Raises
    ------
    ValueError
        For a chain with ``(N_mu, N_o) = (1, 1)``: one mating edge feeding one descending
        lineal chain *is* that descent, so such a path double-counts a meiosis and gives the
        entering proband the terminal-mating correction (an inflation of
        ``(1 + rho_g)/(h^2 (1 + rho_y))``). The writeup's figure script skips the same cell.
    """
    for n_mu, n_o in signature.mating_chains:
        if n_mu == 1 and n_o == 1:
            raise ValueError(
                "Signature contains an inadmissible (N_mu=1, N_o=1) mating chain: one mating "
                "edge feeding one descending lineal chain is that descent, so the path "
                "double-counts the meiosis. Use the lineal signature PathSignature(n, 0, ()) "
                "instead."
            )

    value = V_A * ((1 + rho_g) / 2) ** (signature.sum_N_lin - signature.sum_N_o)

    explicit_pooled = isinstance(rho_y_by_round, str)
    if explicit_pooled and rho_y_by_round != "pooled":
        raise ValueError(f"rho_y_by_round must be a mapping, 'pooled' or None, "
                         f"got {rho_y_by_round!r}.")
    mapping = None if explicit_pooled else rho_y_by_round
    rounds = signature.mating_round_ids
    ends = signature.mating_chain_ends() if mapping is not None and rounds is not None else None

    for idx, (n_mu, n_o) in enumerate(signature.mating_chains):
        entry = rounds[idx] if rounds is not None and idx < len(rounds) else None
        rho_y_chain = None
        if entry:
            if mapping is None and not explicit_pooled and len(set(entry)) > 1:
                raise ValueError(
                    f"Mating chain {idx} crosses matching rounds {sorted(set(entry))}, whose "
                    "realized rho_y can differ. Pass rho_y_by_round={round: rho_y, ...} for "
                    "the per-round product (D-0014), or rho_y_by_round='pooled' to ask for "
                    "the writeup's literal pooled form."
                )
            if mapping is not None:
                rho_y_chain = [_round_rho_y(mapping, r, rho_y) for r in entry]
        value = value * chain_weight(n_mu, n_o, rho_y, rho_g, rho_y_chain=rho_y_chain,
                                     pair_ends=None if rho_y_chain is None else ends[idx])

    if phenotypic:
        value = value * proband_correction(signature.proband_A_case, rho_y, rho_g)
        value = value * proband_correction(signature.proband_B_case, rho_y, rho_g)
    return value


def predicted_corr(signature: PathSignature, V_A: Any, V_Y: Any, rho_y: Any, rho_g: Any,
                   rho_y_by_round: Mapping[int, Any] | str | None = None) -> Any:
    """Phenotypic correlation implied by one path: ``predicted_cov(..., phenotypic=True) / V_Y``."""
    if isinstance(V_Y, (int, float)) and V_Y <= 0:
        raise ValueError("V_Y must be positive.")
    return predicted_cov(signature, V_A, rho_y, rho_g, phenotypic=True,
                         rho_y_by_round=rho_y_by_round) / V_Y
