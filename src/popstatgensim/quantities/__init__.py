"""Derived quantities: a small algebra of statistics of variables over index sets.

Integration design, section 3. A quantity is a **statistic** of one or more **variables**,
taken over an **index set**, on a cohort (at a generation), returned with its sampling
uncertainty as a `Measurement` record (``checks.core.records``). Ground truth only: every
variable reads the simulator's state (trait values, pedigree), never an estimate of it.

::

    from popstatgensim import quantities as Q

    Q.measure(pop, "corr(y[i], y[j]; pairs=mates)", pop.cohort(-2))          # rho_y
    Q.measure(pop, "var(g - 0.5*g[mother] - 0.5*g[father])", pop.cohort())   # segregation
    Q.measure(pop, "corr(g[i], e[j]; pairs=nuclear_family+unrelated)", c)    # one per relation
    Q.evaluate(pop, None, [{"id": "va", "quantity": "var(g)", "on": {"generation": "each"}}])

Modules: `grammar` (text and dict forms: `parse`, `format`, `canonical`), `variables` (the
variable registry, `variable`), `units` (index sets and relations), `statistics` (values and
standard errors), `registry` (registered functions, `quantity`), `context`
(`QuantityContext`), `estimators` (estimators as heavy quantities and the records they share),
`evaluate` (`evaluate`, `measure`, `values`, `needs`), `site` (site-level variables,
``by=site``, ``over=sites``, ``sites=``), `bundles` (the named bundles that replace
``cohort.measure``'s measuring functions), `transmission` (transmission and IBD quantities),
`pedigree_vars` (pedigree distances, MRCAs and coalescence paths), `family`
(family-structure outcomes of mating: offspring, ages, siblings, relatives by class and degree), `origins` (requests that
enumerate the parents of origin ``m`` and ``p``) and `names` (``reserved_name``).
"""

from . import bundles, estimators, family, origins, pedigree_vars, site, transmission
from .context import QuantityContext
from .evaluate import evaluate, measure, needs, reads, trait_reads, values
from .grammar import STATISTICS, canonical, format, parse
from .names import is_reserved_name, reserved_name
from .registry import FUNCTIONS, quantity
from .variables import VARIABLES, variable, variable_names

__all__ = ["QuantityContext", "evaluate", "measure", "needs", "reads", "trait_reads", "values", "parse", "format",
           "canonical", "STATISTICS", "FUNCTIONS", "VARIABLES", "quantity", "variable", "variable_names",
           "bundles", "estimators", "family", "origins", "pedigree_vars", "site", "transmission",
           "is_reserved_name", "reserved_name"]
