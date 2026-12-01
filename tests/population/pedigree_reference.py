"""Reference (enumerating) implementations of the pedigree kinship, MRCA and coalescence-path
quantities, kept as the oracle for the bounded algorithms in `Pedigree`.

These are the implementations `Pedigree` used before the bounded rewrite, as plain functions of
a pedigree (the ancestor sets without their memo, the chains without their guard): the kinship recursion over (query, ancestor, ancestor) triples, the
memoized ancestor sets, and the coalescence paths enumerated as pairs of transmission chains.
They are exponential in the number of generations and meant for small pedigrees only.

Not a test module: imported by test_pedigree_bounded.py.
"""

from __future__ import annotations

import numpy as np

_SIDES = ("m", "p")


def base_of(ped, base_generation):
    if base_generation is not None:
        return int(base_generation)
    return int(ped.generation.min()) - 1 if ped.n else -1


def kinship(ped, a, b, base_generation=None):
    """The kinship recursion, expanding the later member of each pair into its parents."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
    shape = a.shape
    a, b = a.ravel(), b.ravel()
    base = base_of(ped, base_generation)
    out = np.zeros(a.size, dtype=np.float64)
    q = np.arange(a.size, dtype=np.int64)
    w = np.ones(a.size, dtype=np.float64)
    gen, mo, fa = ped.generation, ped.mother, ped.father
    while q.size:
        ga, gb = gen[a], gen[b]
        swap = gb > ga
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        ga = np.maximum(ga, gb)
        level = ga.max()
        act = ga == level
        if level <= base:
            same = a == b
            np.add.at(out, q[same], 0.5 * w[same])
            break
        qa, aa, ba, wa = q[act], a[act], b[act], w[act]
        q, a, b, w = q[~act], a[~act], b[~act], w[~act]
        same = aa == ba
        np.add.at(out, qa[same], 0.5 * wa[same])
        s_ok = same & (mo[aa] >= 0) & (fa[aa] >= 0)
        new_q, new_a, new_b, new_w = [qa[s_ok]], [mo[aa[s_ok]]], [fa[aa[s_ok]]], [0.5 * wa[s_ok]]
        for par in (mo, fa):
            ok = ~same & (par[aa] >= 0)
            new_q.append(qa[ok])
            new_a.append(par[aa[ok]])
            new_b.append(ba[ok])
            new_w.append(0.5 * wa[ok])
        q = np.concatenate([q, *new_q])
        a = np.concatenate([a, *new_a])
        b = np.concatenate([b, *new_b])
        w = np.concatenate([w, *new_w])
        if q.size:
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            order = np.lexsort((hi, lo, q))
            q, lo, hi, w = q[order], lo[order], hi[order], w[order]
            first = np.ones(q.size, dtype=bool)
            first[1:] = (q[1:] != q[:-1]) | (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])
            starts = np.flatnonzero(first)
            w = np.add.reduceat(w, starts)
            q, a, b = q[starts], lo[starts], hi[starts]
    return out.reshape(shape)


def ancestors_or_self(ped, i, base_generation=None):
    base = base_of(ped, base_generation)
    out = {int(i)}
    stack = [int(i)]
    while stack:
        x = stack.pop()
        if ped.generation[x] <= base:
            continue
        for p in (int(ped.mother[x]), int(ped.father[x])):
            if p >= 0 and p not in out:
                out.add(p)
                stack.append(p)
    return frozenset(out)


def common_ancestors(ped, a, b, base_generation=None):
    return ancestors_or_self(ped, a, base_generation) & ancestors_or_self(ped, b, base_generation)


def mrca(ped, a, b, base_generation=None):
    common = common_ancestors(ped, a, b, base_generation)
    if not common:
        return None, ()
    t_hat = max(int(ped.generation[c]) for c in common)
    return t_hat, tuple(sorted(c for c in common if ped.generation[c] == t_hat))


def max_mrcas(ped, a, b, base_generation=None):
    common = common_ancestors(ped, a, b, base_generation)
    _, mrcas = mrca(ped, a, b, base_generation)
    n = len(mrcas)
    no_child = False
    if n == 2:
        couple = {int(mrcas[0]), int(mrcas[1])}
        for p in (a, b):
            anc = ancestors_or_self(ped, p, base_generation)
            if not any({int(ped.mother[x]), int(ped.father[x])} == couple for x in anc):
                no_child = True
    covered: set = set()
    for m in mrcas:
        covered |= ancestors_or_self(ped, m, base_generation)
    stray = bool(common - covered)
    out = {"n_mrca": n, "more_than_two": n > 2, "no_shared_child": no_child,
           "stray_ancestor": stray}
    out["violated"] = out["more_than_two"] or no_child or stray
    return out


def unrelated_mates(ped, a, b, base_generation=None):
    a, b = int(a), int(b)
    base = base_of(ped, base_generation)
    t_hat, _ = mrca(ped, a, b, base_generation)
    if t_hat is None:
        return {"n_couples": 0, "n_related": 0, "violated": False}
    window = ancestors_or_self(ped, a, base_generation) | ancestors_or_self(ped, b, base_generation)
    couples: set = set()
    for x in window:
        if ped.generation[x] < t_hat or ped.generation[x] <= base:
            continue
        m, f = int(ped.mother[x]), int(ped.father[x])
        if m >= 0 and f >= 0:
            couples.add((min(m, f), max(m, f)))
    n_related = sum(1 for m, f in couples if common_ancestors(ped, m, f, base_generation))
    return {"n_couples": len(couples), "n_related": n_related, "violated": n_related > 0}


def _transmission_chains(ped, i, side, base):
    gen, mo, fa = ped.generation, ped.mother, ped.father
    out: dict = {}
    stack = [((int(i), side),)]
    while stack:
        up = stack.pop()
        src = up[-1]
        out.setdefault(src, []).append(tuple(reversed(up)))
        x, s = src
        if gen[x] <= base:
            continue
        par = int(mo[x] if s == "m" else fa[x])
        if par >= 0:
            for s2 in _SIDES:
                stack.append(up + ((par, s2),))
    return out


def coalescence_tally(ped, a, b, base_generation=None):
    """Per side pair, (number of coalescence paths, sum of 2^-|C|), by enumerating the paths."""
    a, b = int(a), int(b)
    base = base_of(ped, base_generation)
    tally = {}
    for x in _SIDES:
        for y in _SIDES:
            if (a, x) == (b, y):
                tally[(x, y)] = (1, 1.0)
                continue
            ca = _transmission_chains(ped, a, x, base)
            cb = _transmission_chains(ped, b, y, base)
            n, w = 0, 0.0
            for src in ca.keys() & cb.keys():
                for t1 in ca[src]:
                    rest = set(t1[1:])
                    for t2 in cb[src]:
                        if rest.isdisjoint(t2[1:]):
                            n += 1
                            w += 2.0 ** -(len(t1) + len(t2) - 2)
            tally[(x, y)] = (n, w)
    return tally
