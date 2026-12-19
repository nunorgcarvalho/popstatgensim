"""Estimators and records in the quantity registry (integration design, section 3.7).

**Estimators are heavy quantities.** ``estimator.greml``, ``estimator.he``, ``estimator.ldsc_h2``,
``estimator.ldsc_rg``, ``estimator.prscs`` and ``estimator.gwas_neff`` are registered functions
with ``cost="heavy"`` (`quantities.registry`). Requested like any quantity, with the options as ``args``::

    {"id": "greml", "quantity": "estimator.greml", "on": {"cohort": "sample"},
     "args": {"trait": "y", "grms": ["grm_snp"]}}

An estimator runs the wrapper of `popstatgensim.estimators` and returns **one measurement row
per estimate** of its `EstimateResult`: ``id`` is ``<request id>:<display name>`` (for example
``greml:h2[snp]``) and ``quantity`` is the request with ``component=<display name>``. The
``component`` option of the grammar selects one estimate: ``estimator.greml(; trait=y,
grms=[...], component=h2[snp])`` returns that single row, with the request's own id (a derived
check names the estimate by its quantity, not by an id). ``value`` and ``se`` are the estimate,
and the simulator's true value of the same parameter sits beside it in ``provenance["truth"]`` (with the z-score of the
estimate against it in ``provenance["z"]``; ``null`` where the truth is not unambiguous).
``provenance`` also names the estimator, the parts of the estimate (``param``, ``label``,
``traits``), the records it consumed (``records``: argument -> list of ``{name, digest}``) and
the versions. Rows are plain `Measurement` records, so ``json.dumps(row.to_dict())`` is one
line of a ``.jsonl`` file and `Measurement.from_dict` reads it back.

**Records** are the expensive intermediates that several estimators share: a GRM, summary
statistics, LD Scores or LD blocks (`RECORD_KINDS`). A record is described by a *spec*
``{kind, on: {cohort: name}, args: {...}}``, built by a `RecordStore` and **content addressed**:
two specs with the same kind, arguments and individuals are one record, whatever they are
named, and the store builds it once. An estimator names its records (the ``grms``,
``sumstats``, ``ld``, ... arguments hold record names) or gives a spec inline. A study's
``records:`` section is the table of named specs (`study.spec`); simmgr makes each record and
each heavy measurement its own node, which is what lets several estimators run on one stored
sample in parallel. The digest also holds the behavior version `RECORD_BEHAVIOR` (bump it when a
default or builder changes what a spec builds; see there) and, for records Falconer builds,
Falconer's version, so records saved by older behavior are not reused.

=============  =====================================================================
kind           args (all optional unless marked)
=============  =====================================================================
``grm``        ``component`` (``snp`` default, ``ibd``, ``pedigree``, ``rdr``),
               ``sites`` (``all`` or global site indices; ``snp`` only), ``alpha``,
               ``label`` (default the component; ``rdr`` gives ``o``, ``p``, ``op``),
               ``depth`` (``pedigree``), ``imputed`` and ``min_theta_perp`` (``rdr`` only:
               fit on imputed parental genotypes, see below)
``sumstats``   ``trait`` (required), ``design``, ``covariates``, ``pcs``, ``sites``
``grm_partition``  ``partition`` (required: a preset name such as ``maf3`` or ``ld_quartiles``, or
               ``[kind, spec]`` as in `cohort.partition.PARTITION_PRESETS`), ``names``, ``rest``,
               ``alpha``, ``prefix``, ``ld_window_cm``, ``block_size``; one GRM per class,
               which ``estimator.greml`` fits with their SNP counts (enrichment)
``ld_scores``  ``window_cm``, ``sites``
``ld_blocks``  ``sites``, ``block_cm``, ``boundaries``, ``max_sites``
=============  =====================================================================

RDR from imputed parents. An ``rdr`` GRM record with ``imputed`` builds the three matrices from
the parental genotypes imputed by ``Cohort.impute_parental``: ``imputed`` is a method name
(``"falconer:best"``, PC-aware by default since decision D-0115; ``"falconer:best:mean=pop"``
is the pooled opt-out) or a mapping ``{method: ..., <impute_parental options>}`` (plain values
only, so the record is a JSON spec and content-addressed by it), and ``min_theta_perp`` (default
0.02, ``null`` keeps everyone) is the information rule of ``Cohort.rdr_grms``: the probands it
leaves out are not in the record's individuals, and the estimators fit on the individuals the
record holds. The same code path as ``estimators.greml(cohort, trait, components="rdr",
imputed=...)``, so a simulated study runs RDR as a real-data analysis would. ``estimator.greml``
and ``estimator.he`` on one ``rdr`` record alone fit through ``falconer.rdr.fit``
(`estimators.rdr`, with ``pcs`` passed apart from the other covariates), so their rows include
``v_direct`` and ``v_nondirect`` and, with ``pcs``, the PC parts. ``pc_set`` (``"both"``, the
default, ``"parental"`` or ``"proband"``) chooses the PCs as ``greml(cohort, trait,
components="rdr", pc_set=...)`` does (`estimators._cohort`): the parental PCs come from the
record's true parents, or from its imputation (kept by the store with the record, and imputed
again if the record was given to the store from elsewhere). ``pc_fit`` (``"held_out"``, the
default, or ``"used"``) is the PCA's fit set, as there: by default the members of the request's
cohort that are neither in the record nor their descendants (decision D-0105).

Effective sample sizes (N_eff, trio-equivalent units; `estimators._neff`). The rows of an RDR fit
(``estimator.greml`` / ``estimator.he`` on one ``rdr`` record) carry the fit's N_eff block in
``provenance["neff"]``: the fit gets the ``theta_perp`` of the record's probands (1 with true
parents, the imputation's own otherwise). ``estimator.gwas_neff`` (``sumstats``) is one row per
sumstats record, ``n_eff[dir](<trait>)`` (``n_eff[pop](<trait>)`` for a population GWAS), with the
GWAS summary (`SumStats.neff_summary`) in ``provenance["neff"]``. simmgr re-keys either block into
its ``simmgr.neff/1`` record; non-finite numbers are ``null``.

Truth. For ``greml`` and ``he`` the truth is that of `estimators._cohort.cohort_truth`; for
``ldsc_h2`` it is the heritability ``Var(g) / Var(y)`` of the summary statistics' trait among the
individuals the request is on (so put the request on the cohort the GWAS used). ``truth: false``
in the arguments leaves it out.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ..checks.core.records import Measurement
from ..core.errors import MissingDataError
from .registry import quantity

__all__ = ["RECORD_KINDS", "RECORD_BEHAVIOR", "RecordStore", "attach_records", "record_store", "measurements",
           "estimate_rows"]

#: Behavior version of the records: part of every record's digest (`RecordStore.digest`), so a
#: record saved by older behavior is not found, and not reused, after a bump. **Bump it by hand
#: when the same record spec would build a different record**: a changed default (for example
#: the PC-aware ``"falconer:best"`` imputation, D-0115), a fixed bug in a builder, a changed
#: random stream or a changed information rule. Do not bump for a refactor, speed-up or new
#: option that leaves existing specs' records as they were. History: 1 = through the pooled-mean
#: ``"falconer:best"`` imputation; 2 = PC-aware ``"falconer:best"`` (D-0115) and
#: ``min_theta_perp`` 0.01. A bump makes every saved record miss (they are rebuilt).
RECORD_BEHAVIOR = 2

RECORD_KINDS = ("grm", "grm_partition", "sumstats", "ld_scores", "ld_blocks")

_ARGS = {
    "grm": {"component", "sites", "alpha", "label", "depth", "block_size", "imputed",
            "min_theta_perp"},
    "grm_partition": {"partition", "names", "rest", "alpha", "prefix", "ld_window_cm", "block_size"},
    "sumstats": {"trait", "design", "covariates", "pcs", "sites"},
    "ld_scores": {"window_cm", "sites"},
    "ld_blocks": {"sites", "block_cm", "boundaries", "max_sites"},
}
_GRM_COMPONENTS = ("snp", "ibd", "pedigree", "rdr")


# -- record specs ------------------------------------------------------------------------------

def _json(x: Any) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=_default)


def _default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"not JSON serializable: {type(x).__name__}")


def _normalize(spec: Mapping, where: str) -> dict:
    """``{kind, on, args}`` with the arguments checked against the kind."""
    unknown = set(spec) - {"kind", "on", "args"}
    if unknown:
        raise ValueError(f"{where}: a record has kind, on and args; got {sorted(unknown)}")
    kind = spec.get("kind")
    if kind not in RECORD_KINDS:
        raise ValueError(f"{where}: kind is one of {RECORD_KINDS}, got {kind!r}")
    args = dict(spec.get("args") or {})
    bad = set(args) - _ARGS[kind]
    if bad:
        raise ValueError(f"{where}: a {kind} record takes {sorted(_ARGS[kind])}; got {sorted(bad)}")
    if kind == "grm_partition" and "partition" not in args:
        raise ValueError(f"{where}: a grm_partition record needs args.partition (a preset name or "
                         "[kind, spec]; a per-site label array is a Python-API argument)")
    if kind == "sumstats" and "trait" not in args:
        raise ValueError(f"{where}: a sumstats record needs args.trait")
    if kind == "grm" and args.get("component", "snp") not in _GRM_COMPONENTS:
        raise ValueError(f"{where}: component is one of {_GRM_COMPONENTS}, got {args['component']!r}")
    if kind == "grm" and args.get("component", "snp") != "rdr" and \
            {"imputed", "min_theta_perp"} & set(args):
        raise ValueError(f"{where}: imputed and min_theta_perp go with component 'rdr'")
    if kind == "grm" and "min_theta_perp" in args and "imputed" not in args:
        raise ValueError(f"{where}: min_theta_perp goes with imputed")
    if kind == "grm" and "imputed" in args:
        _imputed_spec(args["imputed"], where)
    on = dict(spec.get("on") or {})
    if set(on) - {"cohort"}:
        raise ValueError(f"{where}: on is {{cohort: <name>}}, got {sorted(on)}")
    return {"kind": kind, "on": on, "args": args}


def _imputed_spec(value, where: str = "imputed"):
    """``(method, options)`` of an ``imputed`` argument: a method name or ``{method, ...options}``
    of plain values."""
    if isinstance(value, str):
        return value, {}
    if isinstance(value, Mapping) and isinstance(value.get("method"), str):
        return value["method"], {k: v for k, v in value.items() if k != "method"}
    raise ValueError(f"{where}: imputed is a method name or {{method: <name>, <options>}}, "
                     f"got {value!r}")


def _sites(value):
    if value is None or (isinstance(value, str) and value == "all"):
        return None
    if isinstance(value, str):
        raise ValueError(f"sites is 'all' or a list of global site indices, got {value!r}")
    return np.asarray(value, dtype=np.int64)


class RecordStore:
    """Named record specs, built on demand and kept, so estimators share them.

    Parameters
    ----------
    pop : Population
    cohorts : mapping of str to Cohort, optional
        The cohorts a record's ``on.cohort`` names.
    specs : mapping of str to record spec, optional
        ``name -> {kind, on, args}``.

    Attributes
    ----------
    n_built : collections.Counter
        Records built so far, by kind (a record shared by several estimators counts once).
    """

    def __init__(self, pop, cohorts: Mapping | None = None, specs: Mapping | None = None) -> None:
        self.pop = pop
        self.cohorts = dict(cohorts or {})
        self.specs = {k: _normalize(v, f"records[{k!r}]") for k, v in (specs or {}).items()}
        for k, s in self.specs.items():
            c = s["on"].get("cohort")
            if c is not None and c not in self.cohorts:
                raise ValueError(f"records[{k!r}].on.cohort names {c!r}, which is not a cohort; "
                                 f"cohorts: {sorted(self.cohorts)}")
        self._built: dict[str, Any] = {}
        self._imputed: dict[str, Any] = {}
        self.n_built: Counter = Counter()

    def spec(self, ref) -> tuple[str | None, dict]:
        """``(name or None, normalized spec)`` of a record name or an inline spec."""
        if isinstance(ref, str):
            if ref not in self.specs:
                raise KeyError(f"no record named {ref!r}; records: {sorted(self.specs)}")
            return ref, self.specs[ref]
        if isinstance(ref, Mapping):
            return None, _normalize(ref, "inline record")
        raise TypeError(f"a record is a name or a spec dict, got {type(ref).__name__}")

    def _individuals(self, spec: dict, default: np.ndarray) -> np.ndarray:
        c = spec["on"].get("cohort")
        return default if c is None else np.asarray(self.cohorts[c].idx, dtype=np.int64)

    def digest(self, ref, default_ids) -> str:
        """The content address of a record: its kind, arguments and individuals, the record
        behavior version (`RECORD_BEHAVIOR`) and, for a record built by Falconer, Falconer's
        version (``git describe`` of its checkout), so a saved record is reused only when the
        same code would build it again."""
        _, spec = self.spec(ref)
        ids = self._individuals(spec, np.asarray(default_ids, dtype=np.int64))
        key = {"kind": spec["kind"], "args": spec["args"], "behavior": RECORD_BEHAVIOR}
        if _uses_falconer(spec):
            from ..estimators.result import _falconer_version

            key["falconer"] = _falconer_version()
        h = hashlib.sha256(_json(key).encode())
        h.update(ids.tobytes())
        return h.hexdigest()[:16]

    def get(self, ref, default_ids):
        """The record (a `GRM`, or a list of three for ``rdr``; `SumStats`; `LDScores`;
        `LDBlocks`), built the first time it is asked for."""
        key = self.digest(ref, default_ids)
        if key not in self._built:
            _, spec = self.spec(ref)
            ids = self._individuals(spec, np.asarray(default_ids, dtype=np.int64))
            args = dict(spec["args"])
            if _is_imputed_rdr(spec):
                self._built[key] = _build_grm(self.pop.cohort(idx=ids), args,
                                              self.imputation(ref, default_ids))
            else:
                self._built[key] = _BUILDERS[spec["kind"]](self.pop.cohort(idx=ids), args)
            self.n_built[spec["kind"]] += 1
        return self._built[key]

    def imputation(self, ref, default_ids):
        """The `ParentalImputation` an ``rdr`` GRM record with ``imputed`` is built from (on the
        record's cohort, before the information rule), or None for any other record. Kept with
        the record; made again (``Cohort.impute_parental``) for a record given by `put`."""
        _, spec = self.spec(ref)
        if not _is_imputed_rdr(spec):
            return None
        key = self.digest(ref, default_ids)
        if key not in self._imputed:
            ids = self._individuals(spec, np.asarray(default_ids, dtype=np.int64))
            method, opts = _imputed_spec(spec["args"]["imputed"])
            self._imputed[key] = self.pop.cohort(idx=ids).impute_parental(method, **opts)
        return self._imputed[key]

    def put(self, ref, default_ids, record) -> None:
        """Give the store a record built elsewhere (for example loaded from a simmgr artifact),
        as if `get` had built it: ``ref`` and ``default_ids`` are those of `get`."""
        self._built[self.digest(ref, default_ids)] = record

    def save(self, out) -> list:
        """Write every record built so far to ``out/<digest>.npz`` (`records.save`); the
        paths written. A multi-matrix record (``rdr``) is written as ``<digest>_<label>.npz``."""
        import os

        os.makedirs(out, exist_ok=True)
        paths = []
        for key, rec in self._built.items():
            multi = isinstance(rec, list) or hasattr(rec, "grms")      # rdr list, GRMPartition
            for r in (rec if multi else [rec]):
                suffix = f"_{r.label}" if multi else ""
                path = os.path.join(os.fspath(out), f"{key}{suffix}.npz")
                r.save(path)
                paths.append(path)
        return paths


# -- builders ----------------------------------------------------------------------------------

def _uses_falconer(spec: dict) -> bool:
    """Whether Falconer builds this record (a pedigree or IBD GRM is built here alone)."""
    return not (spec["kind"] == "grm"
                and spec["args"].get("component", "snp") in ("ibd", "pedigree"))


def _is_imputed_rdr(spec: dict) -> bool:
    return (spec["kind"] == "grm" and spec["args"].get("component", "snp") == "rdr"
            and "imputed" in spec["args"])


def _build_grm(cohort, a: dict, imputed=None):
    """A GRM record; an ``rdr`` record with ``imputed`` is built from ``imputed`` when given (the
    store's own imputation), else from a fresh one."""
    from ..cohort.grm import grm
    from ..cohort.records import GRM

    comp = a.get("component", "snp")
    label = a.get("label", comp)
    extra = {"imputed", "min_theta_perp"} if comp == "rdr" else set()
    if comp != "snp" and set(a) - {"component", "label", "depth"} - extra:
        raise ValueError(f"a {comp} GRM takes component, label and depth only"
                         + (" (and imputed, min_theta_perp)" if extra else ""))
    if comp == "snp":
        opts = {k: a[k] for k in ("alpha", "block_size") if k in a}
        return grm(cohort.view(_sites(a.get("sites"))), label=label, **opts)
    if comp == "ibd":
        return GRM(2.0 * cohort.ibd_kinship().toarray(), 0, cohort.idx, label)
    if comp == "pedigree":
        from ..estimators._cohort import DEFAULT_DEPTH, pedigree_base

        base = pedigree_base(cohort, a.get("depth", DEFAULT_DEPTH))
        return GRM(2.0 * cohort.pedigree_kinship(base_generation=base).toarray(), 0, cohort.idx,
                   label)
    from ..estimators._cohort import rdr_matrices
    from ..cohort.impute import RDR_MIN_THETA_PERP

    if "imputed" in a and imputed is None:
        method, opts = _imputed_spec(a["imputed"])
        imputed = cohort.impute_parental(method, **opts)
    elif "imputed" not in a:
        imputed = None
    _, mats, _ = rdr_matrices(cohort, imputed, a.get("min_theta_perp", RDR_MIN_THETA_PERP))
    return mats


def _build_grm_partition(cohort, a: dict):
    spec = a["partition"]
    if isinstance(spec, list):
        spec = tuple(spec)
    opts = {k: a[k] for k in ("names", "rest", "alpha", "prefix", "ld_window_cm", "block_size")
            if k in a}
    return cohort.grm_partition(spec, **opts)


def _build_sumstats(cohort, a: dict):
    t, _, c = a["trait"].partition(".")
    return cohort.gwas(t, component=c or None, design=a.get("design", "population"),
                       covariates=a.get("covariates"), pcs=int(a.get("pcs", 0)),
                       sites=_sites(a.get("sites")))


def _build_ld_scores(cohort, a: dict):
    return cohort.ld_scores(window_cm=float(a.get("window_cm", 1.0)), sites=_sites(a.get("sites")))


def _build_ld_blocks(cohort, a: dict):
    sites = _sites(a.pop("sites", None))
    return cohort.ld_blocks(sites=sites, **a)


_BUILDERS = {"grm": _build_grm, "grm_partition": _build_grm_partition, "sumstats": _build_sumstats, "ld_scores": _build_ld_scores,
             "ld_blocks": _build_ld_blocks}


# -- the store of a context --------------------------------------------------------------------

def attach_records(ctx, store: RecordStore) -> RecordStore:
    """Make ``store`` the records of ``ctx`` (and of the contexts restricted from it)."""
    ctx._shared["record_store"] = store
    return store


def record_store(ctx) -> RecordStore:
    """The records of a context: the one attached, else an empty store (inline specs only)."""
    if "record_store" not in ctx._shared:
        if ctx.pop is None:
            raise MissingDataError("estimators need a Population, not a bare Pedigree")
        ctx._shared["record_store"] = RecordStore(ctx.pop)
    return ctx._shared["record_store"]


class _Used:
    """Which records an estimator read, for provenance."""

    def __init__(self, ctx) -> None:
        self.ctx, self.store, self.used = ctx, record_store(ctx), {}
        self.partition = None
        self.refs: list = []

    def get(self, arg: str, ref):
        name, _ = self.store.spec(ref)
        rec = self.store.get(ref, self.ctx.ids)
        self.used.setdefault(arg, []).append(
            {"name": name, "digest": self.store.digest(ref, self.ctx.ids)})
        return rec

    def grms(self, refs) -> list:
        if isinstance(refs, (str, Mapping)):
            refs = [refs]
        out, comps = [], []
        for ref in refs:
            _, spec = self.store.spec(ref)
            if spec["kind"] not in ("grm", "grm_partition"):
                raise ValueError(f"grms takes grm records; {ref!r} is a {spec['kind']} record")
            rec = self.get("grms", ref)
            self.refs.append(ref)
            if spec["kind"] == "grm_partition":
                if len(refs) > 1:
                    raise ValueError("a grm_partition record stands alone: enrichment needs GRMs "
                                     "that partition the SNPs")
                self.partition = rec
                comps.append("snp_partition")
                out.extend(rec)
                continue
            comps.append(spec["args"].get("component", "snp"))
            out.extend(rec if isinstance(rec, list) else [rec])
        return out, comps

    def one(self, arg: str, ref, kind: str):
        _, spec = self.store.spec(ref)
        if spec["kind"] != kind:
            raise ValueError(f"{arg} takes a {kind} record; {ref!r} is a {spec['kind']} record")
        return self.get(arg, ref)


# -- estimators --------------------------------------------------------------------------------

def _grm_fit_inputs(ctx, used: _Used, trait, grms, covariates, pcs, truth, pc_set=None,
                    pc_fit=None, pc_info=None):
    from ..estimators._cohort import cohort_truth, rdr_pc_set, rdr_pcs, rdr_theta_perp

    if trait is None:
        raise ValueError("an estimator needs trait=<name>")
    mats, comps = used.grms(grms)
    ind = mats[0].individuals
    for g in mats:
        if not np.array_equal(g.individuals, ind):
            raise ValueError("the GRMs are on different individuals; they must come from one cohort")
    if not np.isin(ind, ctx.ids).all():
        raise ValueError("a GRM holds individuals outside the cohort the request is on")
    coh = ctx.pop.cohort(idx=ind)
    t, _, c = trait.partition(".")
    y = coh.phenotype(t, c or None)
    if np.isnan(y).any():
        raise MissingDataError(f"{trait!r} is undefined for {int(np.isnan(y).sum())} members")
    # the RDR fit (one rdr record alone) takes the PCs apart from the other covariates: their
    # variance goes to the totals (`estimators.rdr`), by pc_set (`estimators._cohort`)
    fit_rdr = comps == ["rdr"]
    pc_set = rdr_pc_set(pc_set, fit_rdr)
    X = coh.design(covariates, pcs=0 if fit_rdr else int(pcs))
    P = theta = None
    if fit_rdr:
        # the imputation the record was built from (None: true parents); it gives the PCs of the
        # parents and the theta_perp of the probands (the N_eff of the fit)
        imputed = used.store.imputation(used.refs[0], ctx.ids)
        theta = rdr_theta_perp(coh, imputed)
        if pcs:
            P = rdr_pcs(coh, int(pcs), pc_set, imputed,  # its sites, whatever the pc_set (#30)
                        cohort=ctx.pop.cohort(idx=ctx.ids), pc_fit=pc_fit, info=pc_info)
    elif pc_fit is not None:
        raise ValueError("pc_fit= is used with the RDR fit on one rdr record with pcs")
    labels = [g.label for g in mats]
    if truth is None:
        truth = cohort_truth(coh, trait, tuple(dict.fromkeys(comps)), labels, used.partition)
    elif truth is False:
        truth = None
    return coh, y, mats, X, truth, fit_rdr, P, theta


def _fit(method, fn, y, mats, X, truth, fit_rdr, P, theta, options):
    """``fn`` (`estimators.greml` or `estimators.he`), or for an rdr record the RDR fit
    (`estimators.rdr`, the path of ``greml(cohort, trait, components="rdr")``); ``P`` is
    ``(pcs, direct_pcs)`` or None, ``theta`` the ``theta_perp`` of the probands (the N_eff of
    the fit, `estimators._cohort.rdr_theta_perp`)."""
    if fit_rdr:
        from ..estimators.rdr import rdr

        pcs, direct = (None, None) if P is None else P
        return rdr(y, mats, method=method, pcs=pcs, direct_pcs=direct, covariates=X,
                   truth=truth, theta_perp=theta, **options)
    return fn(y, mats, covariates=X, truth=truth, **options)


def _finish(res, used: _Used, pc_set=None, pc_info=None, **diag):
    res.diagnostics.update(diag)
    if res.diagnostics.get("rdr_fit", {}).get("n_pcs"):
        from ..estimators._cohort import rdr_pc_set

        info = dict(pc_info or {})
        if "message" in info:
            res.messages.append(info.pop("message"))
        res.diagnostics["rdr"] = {"pc_set": rdr_pc_set(pc_set, True), **info}
    res.diagnostics["records"] = used.used
    return res


@quantity("estimator.greml", needs=("values", "genotypes"), cost="heavy", rows=True,
          records=("grms",))
def greml(ctx, args, *, trait=None, grms=(), covariates=None, pcs=0, truth=None, pc_set=None,
          pc_fit=None, **options):
    """REML variance components of the GRM records ``grms`` for ``trait`` (`estimators.greml`);
    other options go to it (``solver``, ``max_iter``, ...). ``pc_set`` chooses the PCs of the
    RDR fit on one ``rdr`` record and ``pc_fit`` (``"held_out"``, the default, or ``"used"``) the
    PCA's fit set (module docstring)."""
    from ..estimators import greml as fit

    used = _Used(ctx)
    pc_info: dict = {}
    coh, y, mats, X, truth, fit_rdr, P, theta = _grm_fit_inputs(ctx, used, trait, grms, covariates, pcs,
                                                         truth, pc_set, pc_fit, pc_info)
    if used.partition is not None:
        options.setdefault("snp_counts", "n_sites")
    res = _fit("reml", fit, y, mats, X, truth, fit_rdr, P, theta, options)
    return _finish(res, used, pc_set, pc_info, trait=trait, n_cohort=int(coh.n))


@quantity("estimator.he", needs=("values", "genotypes"), cost="heavy", rows=True,
          records=("grms",))
def he(ctx, args, *, trait=None, grms=(), covariates=None, pcs=0, truth=None, pc_set=None,
       pc_fit=None, **options):
    """Haseman-Elston regression on the GRM records ``grms`` for ``trait`` (`estimators.he`);
    ``pc_set`` and ``pc_fit`` as for ``estimator.greml``."""
    from ..estimators import he as fit

    used = _Used(ctx)
    pc_info: dict = {}
    coh, y, mats, X, truth, fit_rdr, P, theta = _grm_fit_inputs(ctx, used, trait, grms, covariates, pcs,
                                                         truth, pc_set, pc_fit, pc_info)
    res = _fit("he", fit, y, mats, X, truth, fit_rdr, P, theta, options)
    return _finish(res, used, pc_set, pc_info, trait=trait, n_cohort=int(coh.n))


def _h2_truth(ctx, trait, truth):
    from ..estimators._cohort import cohort_truth

    if truth is False:
        return None
    if truth is not None:
        return truth
    if trait is None:
        return None
    out = cohort_truth(ctx.pop.cohort(idx=ctx.ids), trait, ("snp",), ["snp"])
    return None if out is None else {"h2": out["h2"]}


@quantity("estimator.ldsc_h2", needs=("values", "genotypes"), cost="heavy", rows=True,
          records=("sumstats", "ld", "weights"), dimensionless=True)
def ldsc_h2(ctx, args, *, sumstats=None, ld=None, weights=None, truth=None, **options):
    """SNP heritability by LD Score regression of the ``sumstats`` record against the ``ld``
    (LD Scores) record (`estimators.ldsc_h2`)."""
    from ..estimators import ldsc_h2 as fit

    used = _Used(ctx)
    ss = used.one("sumstats", sumstats, "sumstats")
    ref = used.one("ld", ld, "ld_scores")
    w = None if weights is None else used.one("weights", weights, "ld_scores")
    res = fit(ss, ref, weights=w, truth=_h2_truth(ctx, ss.trait, truth), **options)
    return _finish(res, used, trait=ss.trait)


@quantity("estimator.ldsc_rg", needs=("values", "genotypes"), cost="heavy", rows=True,
          records=("sumstats_1", "sumstats_2", "ld", "weights"), dimensionless=True)
def ldsc_rg(ctx, args, *, sumstats_1=None, sumstats_2=None, ld=None, weights=None, truth=None,
            **options):
    """Genetic correlation by cross-trait LD Score regression (`estimators.ldsc_rg`)."""
    from ..estimators import ldsc_rg as fit

    used = _Used(ctx)
    s1 = used.one("sumstats_1", sumstats_1, "sumstats")
    s2 = used.one("sumstats_2", sumstats_2, "sumstats")
    ref = used.one("ld", ld, "ld_scores")
    w = None if weights is None else used.one("weights", weights, "ld_scores")
    res = fit(s1, s2, ref, weights=w, truth=None if truth in (None, False) else truth, **options)
    return _finish(res, used, traits=[s1.trait, s2.trait])


@quantity("estimator.prscs", needs=("values", "genotypes"), cost="heavy", rows=True,
          records=("sumstats", "ld_blocks"))
def prscs(ctx, args, *, sumstats=None, ld_blocks=None, seed=None, truth=None, **options):
    """PRS-CS shrinkage fit of the ``sumstats`` record on the ``ld_blocks`` record
    (`estimators.prscs`); the rows are its global shrinkage ``phi`` and residual variance
    ``sigma``. ``seed`` defaults to a draw from the population's ``estimator.prscs`` stream."""
    from ..estimators import prscs as fit

    used = _Used(ctx)
    ss = used.one("sumstats", sumstats, "sumstats")
    ld = used.one("ld_blocks", ld_blocks, "ld_blocks")
    if seed is None:
        seed = int(ctx.stream("estimator.prscs", int(ctx.ids.size)).integers(2 ** 31 - 1))
    score = fit(ss, ld, seed=int(seed), truth=None if truth in (None, False) else truth, **options)
    if isinstance(score, list):
        raise ValueError("phi must be one value or None for a measurement row set")
    res = score.result
    if res is None:
        raise ValueError("PRS-CS returned no parameter estimates")
    return _finish(res, used, trait=ss.trait, seed=int(seed))


#: The headline N_eff column of each GWAS design and its row label: the realized direct effect
#: (the population effect for a population GWAS), as the summary's ``median`` leads.
_NEFF_LEAD = {"population": ("neff_pop", "pop"), "sib_difference": ("neff_dir", "dir"),
              "trio": ("neff_dir", "dir")}


@quantity("estimator.gwas_neff", needs=("values", "genotypes"), cost="heavy", rows=True,
          records=("sumstats",))
def gwas_neff(ctx, args, *, sumstats=None, truth=None):
    """Effective sample size (N_eff, trio-equivalent units) of the ``sumstats`` record's GWAS.

    One row, ``n_eff[dir](<trait>)`` (``n_eff[pop](<trait>)`` for a population GWAS): the median
    over sites of the realized direct-effect N_eff, with no standard error. The whole summary of
    the GWAS (medians and harmonic means of every column, the a-priori value, the
    realized/predicted ratio and its QC flag) is in ``provenance["neff"]``, which simmgr re-keys
    into its ``simmgr.neff/1`` record. Nothing is computed here: the numbers are the record's
    own ``neff_summary`` (`cohort.gwas`), so the record must have been built with Falconer's
    ``fam_impute.neff`` installed."""
    from ..estimators.result import Estimate, EstimateResult, versions

    used = _Used(ctx)
    ss = used.one("sumstats", sumstats, "sumstats")
    trait = getattr(ss, "direct", ss).trait                      # a trio record holds two SumStats
    block = getattr(ss, "neff_summary", None)
    if not block:
        raise MissingDataError(
            f"the sumstats record for {trait!r} carries no N_eff summary: it needs Falconer's "
            "fam_impute.neff, and a record written before N_eff was added has none")
    col, label = _NEFF_LEAD[block["design"]]
    row = Estimate.of("n_eff", label, [trait] if trait else (), block["median"][col])
    res = EstimateResult("gwas_neff", [row], diagnostics={"neff": block, "n_used": block["N"]},
                         messages=[block["log"]], versions=versions(falconer=True),
                         truth=None)
    return _finish(res, used, trait=trait)


# -- results -> rows ---------------------------------------------------------------------------

def _num(x):
    x = float(x)
    return x if math.isfinite(x) else None


def estimate_rows(result, *, id: str, quantity: Mapping, on: Mapping | None = None,
                  tool: str | None = None) -> list[Measurement]:
    """One `Measurement` per estimate of an `EstimateResult`, with the truth beside it.

    The estimates are the *components* of the estimator (``h2[snp]``, ``var_e``, ...; the
    ``component`` option of the grammar). With ``component`` in ``quantity`` only that one is
    returned, and ``id`` is the request's id unchanged. Without it every estimate is returned,
    with id ``<id>:<display name>`` and its own ``quantity``, the request plus
    ``component=<display name>``, so each row names the request that gives exactly it.
    ``se_method`` is the method's own (``diagnostics["se"]`` when it reports one, else ``"model"``); a missing standard error is ``None``. Everything a reader
    needs to tell the rows apart is in ``provenance`` (module docstring).
    """
    diag = result.diagnostics
    se_method = diag.get("se") if isinstance(diag.get("se"), str) else "model"
    n_used = diag.get("n_used")
    truth = result.truth or {}
    out = []
    component = quantity.get("component")
    names = [row.name for row in result.table()]
    if component is not None and component not in names:
        raise ValueError(f"{quantity['stat']} has no component {component!r}; components: {names}")
    for row in result.table():
        if component is not None and row.name != component:
            continue
        t = truth.get(row.name)
        z = None
        if t is not None and math.isfinite(row.se) and row.se > 0 and math.isfinite(row.estimate):
            z = (row.estimate - t) / row.se
        prov = {"tool": tool or _tool(), "estimator": result.method, "param": row.param,
                "label": row.label, "traits": list(row.traits), "name": row.name,
                "truth": None if t is None else _num(t) if math.isfinite(t) else None,
                "z": None if z is None else _num(z),
                "records": diag.get("records", {}), "versions": dict(result.versions)}
        if diag.get("converged") is not None:
            prov["converged"] = bool(diag["converged"])
        if isinstance(diag.get("neff"), Mapping):
            from ..estimators._neff import json_safe

            prov["neff"] = json_safe(diag["neff"])
        out.append(Measurement(
            id=id if component is not None else f"{id}:{row.name}",
            quantity=(dict(quantity) if component is not None
                      else {**quantity, "component": row.name}),
            value=_num(row.estimate),
            on=dict(on or {}), se=_num(row.se), se_method=se_method,
            n_units=None if n_used is None else int(n_used), provenance=prov))
    return out


def _tool() -> str:
    from .. import __version__

    return f"popstatgensim {__version__}"


def measurements(ctx, id: str, q: dict, on: Mapping) -> list[Measurement]:
    """Run the estimator named by the request ``q`` on ``ctx`` and return its rows (the
    ``rows=True`` path of `quantities.evaluate`)."""
    from .registry import FUNCTIONS

    if on.get("generation") is not None:
        raise ValueError("an estimator is requested on a cohort (on: {cohort: <name>}), not on "
                         "generations")
    f = FUNCTIONS[q["stat"]]
    opts = {k: v for k, v in q.items() if k not in ("stat", "args", "component")}
    result = f.fn(ctx, list(q["args"]), **opts)
    return estimate_rows(result, id=id, quantity=q, on=on)
