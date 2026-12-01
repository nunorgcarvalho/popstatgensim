"""Measured quantities set against the closed-form assortative-mating predictions.

The comparison side of the ``relative_covariance`` writeup (popstatgenwriteups), whose
predictions live in `popstatgensim.theory.am`. The measuring functions that used to live here
(``mate_correlations``, ``segregation_variance``, ``am_quantities``, ``relative_covariance``)
are the named bundles of `popstatgensim.quantities.bundles`; these two comparisons are to be
superseded by check plans (integration design, section 4).

- `compare_to_theory`: the ``theory.am`` equilibrium predictions evaluated at measured inputs,
  with predicted, measured and relative error per equation (`TheoryComparison`).
- `compare_trajectory`: measured generation-by-generation ``V_A``, ``h2`` and ``rho_g`` next
  to ``theory.am.am_trajectory``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..quantities.bundles import AMMeasurements, _fmt, _generation_ids, _generation_index, _json, \
    _ratio, mate_correlations
from ..quantities.evaluate import evaluate
from ..theory import am as am_theory

__all__ = ["TheoryComparison", "TrajectoryComparison", "compare_to_theory", "compare_trajectory"]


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


def _moments(pop, trait: str, ind: np.ndarray) -> tuple[float, float, float, float]:
    """(V_A, V_Y, V_E, Corr(g, e)) of ``ind``."""
    ms = evaluate(pop, ind, [{"quantity": q, "args": {"trait": trait}}
                             for q in ("var(g)", "var(y)", "var(e)", "corr(g, e)")])
    return tuple(float(m.value) for m in ms)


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
        Covariance-free moments (``V_A`` and ``V_E = Var(y - g)``), from stored values
        only (no genotype decoding).
    """
    pop.architecture.spec[trait]
    start = _generation_index(pop, start)
    stop = _generation_index(pop, -1 if stop is None else stop)
    if stop < start:
        raise ValueError("stop must not precede start")
    gens = list(range(start, stop + 1))
    mom = [_moments(pop, trait, _generation_ids(pop, g)) for g in gens]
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
