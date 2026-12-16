"""Family sizes of ever-mated women against the 1946 Family Census (Great Britain): a check, not a fit.

The Family Census tables (Glass and Grebenik 1954, Tables B and C; transcribed under
``profiles/data/mating_targets/sources/``) give the live births of married women by year of first
marriage (and by age at marriage). This module reads the same quantities off a simulated
population at the population level (whole generations, women pooled by the year of their first
mate pair; never a recruited cohort) and tabulates them beside the census rows. Nothing is
fitted and no conversion is applied.

Caveats (printed with every table): the census covers married women in Group A (understood to be
women married once with the marriage unbroken at the census), live births not survivors, Great
Britain; marriages after about 1925 were still bearing children in 1946; a first mate pair is
taken as a first marriage; the simulation has no death, so a union never ends in widowhood.

Used by the ``famcensus`` and ``famcensus_report`` stages of ``run.py``; the functions take any
population with a mate-pair history, so any fit record or arm can be checked.
"""

from __future__ import annotations

import os

import numpy as np
import yaml

CENSUS_YEAR = 1946
TOP = 5                                        # shares 0, 1, 2, 3, 4, 5+
SHARE_KEYS = [str(k) for k in range(TOP)] + [f"{TOP}+"]
AGE_BANDS = (("under20", 0.0, 20.0), ("20-22.5", 20.0, 22.5), ("22.5-25", 22.5, 25.0),
             ("25-27.5", 25.0, 27.5), ("27.5-30", 27.5, 30.0), ("30-32.5", 30.0, 32.5),
             ("32.5-35", 32.5, 35.0), ("35-40", 35.0, 40.0), ("40-45", 40.0, 45.0))
# groups of years of first marriage with age-at-marriage tables (Tables C): [lo, hi) and the label
AGE_GROUPS = (("1900-09", 1900, 1910), ("1910-14", 1910, 1915), ("1915-19", 1915, 1920),
              ("1920-24", 1920, 1925))
WINDOWS = ((1900, 1910), (1910, 1915), (1915, 1920), (1920, 1925), (1925, 1930), (1930, 1935),
           (1935, 1940), (1940, 1946))
VARIANTS = ("ever", "once_intact")

CAVEATS = (
    "Census: married women only (Group A, understood to be women married once with the marriage "
    "unbroken at the census; not verified), live births not survivors, Great Britain, by year of "
    "first marriage. Simulation: women whose first mate pair formed in the window (a mate pair is "
    "taken as a marriage), all generations pooled, no recruitment; 'ever' includes women who "
    "separated or re-mated, 'once' is exactly one pair, not separated; the simulation has no "
    "death, so no union ends in widowhood. Families of marriages after about 1925 were incomplete "
    "at the census; 'to 1946' counts the simulated births recorded by the census year. The "
    "simulated generations are discrete clusters (about 30 years apart), so a window far from a "
    "generation's center holds that generation's early or late marriers only (for example 1940-45 "
    "is the youngest marriers of the baby-boom generation). Calendar "
    "years are the mating model's (the first anchor of the fit: generation 7 centered on 1955.5).")


# -- the census --------------------------------------------------------------------------------

def sources_dir() -> str:
    import popstatgensim.profiles as P

    return os.path.join(os.path.dirname(os.path.abspath(P.__file__)), "data", "mating_targets",
                        "sources")


def _load(name: str):
    with open(os.path.join(sources_dir(), name)) as f:
        return yaml.safe_load(f)


def _row_summary(row: dict) -> dict | None:
    """Pooled-ready summary of one census-date row: counts for 0..4 and 5+ (the 15+ cell is
    ``'15+'``), total, printed mean."""
    if row is None:
        return None
    cnt = {k: (row.get(k) or 0) for k in [str(j) for j in range(15)] + ["15+"]}
    total = row.get("total")
    if not total:
        return None
    shares = [cnt[str(j)] for j in range(TOP)] + [sum(cnt[str(j)] for j in range(TOP, 15)) + cnt["15+"]]
    return {"n": float(total), "counts": shares, "mean_sum": float(row["mean"]) * float(total)}


def _pool(rows: list[dict]) -> dict | None:
    rows = [r for r in rows if r]
    if not rows:
        return None
    n = sum(r["n"] for r in rows)
    counts = [sum(r["counts"][i] for r in rows) for i in range(TOP + 1)]
    return {"women": int(n), "mean": sum(r["mean_sum"] for r in rows) / n,
            "shares": [c / n for c in counts], "childless": counts[0] / n}


def census_by_window(windows=WINDOWS) -> dict:
    """``{"lo-hi": pooled census-date summary}``: women, mean live births, shares of 0..4 and 5+
    children (``childless`` is the first), pooled over the years of first marriage of each window
    (Tables B.1, B.2, ...; 1900-09 is one table, the window ``[1900, 1910)``)."""
    d = _load("glassgrebenik1954_tables_B_by_marriage_year.yaml")
    by_year: dict = {}
    for t in d["tables"]:
        y = str(t["year_of_first_marriage"])
        key = 1900 if y == "1900-09" else int(y)
        by_year[key] = _row_summary(t.get("census_date"))
    out = {}
    for lo, hi in windows:
        years = [1900] if (lo, hi) == (1900, 1910) else list(range(lo, hi))
        out[f"{lo}-{hi}"] = _pool([by_year.get(y) for y in years])
    return out


def census_by_age(groups=AGE_GROUPS) -> dict:
    """``{group: {band: summary}}`` from Tables C (age at marriage within a group of years of
    first marriage)."""
    d = _load("glassgrebenik1954_tables_C_by_age_at_marriage.yaml")
    out: dict = {g: {} for g, _, _ in groups}
    for r in d["rows"]:
        g, band = str(r["year_of_first_marriage"]), str(r["age_at_marriage"])
        if g in out and r.get("row") == "census_date" and band in {b for b, _, _ in AGE_BANDS}:
            out[g][band] = _pool([_row_summary(r)])
    return out


# -- the simulation ----------------------------------------------------------------------------

def _measure(pop, cohort, text: str) -> dict:
    from popstatgensim import quantities as Q

    m = Q.measure(pop, text, cohort)
    v = {str(k): (None if x is None or not np.isfinite(x) else float(x))
         for k, x in zip(m.index["labels"], m.value)}
    n = {str(k): int(x) for k, x in zip(m.index["labels"], m.n_units)}
    return {"values": v, "n": n.get("0", 0)}


def _summary(d: dict) -> dict:
    v = d["values"]
    return {"women": d["n"], "mean": v.get("mean"), "childless": v.get("0"),
            "shares": [v.get(k) for k in SHARE_KEYS], "first_union_year": v.get("first_union_year"),
            "first_union_age": v.get("first_union_age"), "ever_share": v.get("ever_share")}


def _opts(variant: str, lo, hi, until, age=None) -> str:
    o = f"sex=female, top={TOP}, mated={variant}, first_union=[{lo}, {hi}]"
    if age is not None:
        o += f", first_union_age=[{age[0]}, {age[1]}]"
    if until is not None:
        o += f", until={until}"
    return f"offspring_distribution(; {o}, se=none)"


def read_population(pop, windows=WINDOWS, age_groups=AGE_GROUPS, census_year=CENSUS_YEAR) -> dict:
    """Aggregates of one population: per adults' generation (``generations``: ever-mated
    women, and all women), per window of first-union years (``windows``) and per age at first
    union within a group of years (``ages``). Without a mate-pair history only the all-women
    rows by generation are given."""
    G = int(pop.generation)
    has_history = getattr(pop, "mate_history", None) is not None
    out: dict = {"has_history": has_history, "generations": {}, "windows": {}, "ages": {}}
    for g in range(G):                    # the latest generation has no offspring yet
        c = pop.cohort(generation=g)
        row = {"all": _summary(_measure(pop, c, f"offspring_distribution(; sex=female, top={TOP}, se=none)"))}
        if has_history:
            row["ever"] = _summary(_measure(pop, c, f"offspring_distribution(; sex=female, top={TOP}, "
                                                    "mated=ever, se=none)"))
        out["generations"][str(g)] = row
    if not has_history:
        return out
    everyone = pop.cohort(generations=list(range(G + 1)))
    for lo, hi in windows:
        w = {}
        for var in VARIANTS:
            w[var] = _summary(_measure(pop, everyone, _opts(var, lo, hi, None)))
            w[f"{var}_to_{census_year}"] = _summary(_measure(pop, everyone, _opts(var, lo, hi, census_year)))
        out["windows"][f"{lo}-{hi}"] = w
    for name, lo, hi in age_groups:
        out["ages"][name] = {band: {var: _summary(_measure(pop, everyone, _opts(var, lo, hi, None, (a, b))))
                                    for var in VARIANTS}
                             for band, a, b in AGE_BANDS}
    return out


# -- tables ------------------------------------------------------------------------------------

def mean_readings(readings: list[dict]) -> tuple[dict, dict]:
    """Elementwise mean and SD over seeds of nested summaries (leaves are numbers, lists of
    numbers or None); a leaf missing in any seed is None."""
    def go(items):
        a = items[0]
        if isinstance(a, dict):
            ks = [k for k in a if all(isinstance(i, dict) and k in i for i in items)]
            res = [go([i[k] for i in items]) for k in ks]
            return {k: r[0] for k, r in zip(ks, res)}, {k: r[1] for k, r in zip(ks, res)}
        if isinstance(a, list):
            res = [go([i[j] for i in items]) for j in range(len(a))]
            return [r[0] for r in res], [r[1] for r in res]
        if isinstance(a, bool) or any(i is None for i in items):
            return None, None
        x = np.asarray(items, dtype=float)
        return float(x.mean()), (float(x.std(ddof=1)) if x.size > 1 else None)
    return go(readings)


def years_label(w: str) -> str:
    """``"1900-1910"`` (``[lo, hi)``) as the census prints it: ``1900-09``, ``1910-14``."""
    lo, hi = (int(x) for x in w.split("-"))
    return f"{lo}-{str(hi - 1)[-2:]}"


def _f(x, d=2, scale=1.0):
    return "" if x is None else f"{x * scale:.{d}f}"


def _shares(sh):
    return " / ".join("" if s is None else f"{100 * s:.0f}" for s in sh)


def window_table(census: dict, fits: dict[str, dict], to_year: bool = True,
                 sds: dict[str, dict] | None = None) -> list[str]:
    """Markdown: per window of first-marriage years, the census row and each fit's simulated
    values (``fits``: label to mean reading). Columns: mean live births, childless %, shares
    0/1/2/3/4/5+ %, women; ``sds`` (label to the seed SDs from `mean_readings`) adds the SD of the
    mean over seeds in brackets."""
    sds = sds or {}
    L = ["| years of first marriage | source | women | mean live births | childless % | shares 0 / 1 / 2 / 3 / 4 / 5+ % |",
         "|---|---|---|---|---|---|"]
    for w, c in census.items():
        lo, name_w = int(w.split("-")[0]), years_label(w)
        if c:
            L.append(f"| {name_w} | census (Great Britain, Group A) | {c['women']} | {_f(c['mean'])} | "
                     f"{_f(c['childless'], 1, 100)} | {_shares(c['shares'])} |")
        for label, r in fits.items():
            for var, name in (("ever", "ever-mated"), ("once_intact", "once, unbroken")):
                keys = [(var, "")] + ([(f"{var}_to_{CENSUS_YEAR}", f" to {CENSUS_YEAR}")]
                                      if to_year and lo >= 1925 else [])
                for key, suffix in keys:
                    s = (r.get("windows") or {}).get(w, {}).get(key)
                    if s:
                        sd = ((sds.get(label, {}).get("windows") or {}).get(w, {}).get(key) or {}).get("mean")
                        mean = _f(s["mean"]) + (f" ({_f(sd)})" if sd is not None else "")
                        L.append(f"| {name_w} | {label}: {name}{suffix} | {int(round(s['women']))} | {mean} | "
                                 f"{_f(s['childless'], 1, 100)} | {_shares(s['shares'])} |")
    return L


def age_table(census_ages: dict, fits: dict[str, dict]) -> list[str]:
    """Markdown: per group of marriage years and age band at first marriage, census against each
    fit (once-married-unbroken variant and ever), childless % and mean."""
    L = ["| marriages | age at first marriage | source | women | mean | childless % |", "|---|---|---|---|---|---|"]
    for g, bands in census_ages.items():
        for band, _, _ in AGE_BANDS:
            c = bands.get(band)
            if c:
                L.append(f"| {g} | {band} | census | {c['women']} | {_f(c['mean'])} | {_f(c['childless'], 1, 100)} |")
            for label, r in fits.items():
                for var in VARIANTS:
                    s = ((r.get("ages") or {}).get(g, {}).get(band) or {}).get(var)
                    if s:
                        L.append(f"| {g} | {band} | {label}: {var} | {int(round(s['women']))} | {_f(s['mean'])} | "
                                 f"{_f(s['childless'], 1, 100)} |")
    return L


def generation_table(fits: dict[str, dict]) -> list[str]:
    L = ["| source | generation | women who ever mated (share of women) | mean year of first mate pair | "
         "age at first mate pair | ever-mated: mean offspring | ever-mated: childless % | all women: childless % |",
         "|---|---|---|---|---|---|---|---|"]
    for label, r in fits.items():
        for g, row in sorted((r.get("generations") or {}).items(), key=lambda kv: int(kv[0])):
            e, a = row.get("ever") or {}, row.get("all") or {}
            L.append(f"| {label} | {g} | {_f(e.get('ever_share'), 3)} | {_f(e.get('first_union_year'), 1)} | "
                     f"{_f(e.get('first_union_age'), 1)} | {_f(e.get('mean'))} | {_f(e.get('childless'), 1, 100)} | "
                     f"{_f(a.get('childless'), 1, 100)} |")
    return L
