"""Numba kernels of the yearly mating model: matching, candidate sets, relatedness, reproduction.

Notation follows mating_model.tex. A matching of ``nf`` females and ``nm`` males is drawn from
``Pr(M) ∝ prod_{(i,j) in M} w_ij / n`` by heat-bath updates of the conditional law of one
individual (eq:conditional-mate): release the individual's pair, then draw a free mate ``j``
with weight ``w_ij / n`` against weight one for staying unmated.

Two samplers:

* exact (``_hb_exact``): every free member of the other sex is a possible mate, cost
  ``O(nf nm)`` per sweep; for small pools and for validation;
* candidate graph (``_hb_graph``): each individual proposes ``K`` candidate mates from a
  proposal ``q`` (``_grid_candidates``); an edge joins every proposed pair and carries
  ``w / (n pi)``, ``pi`` the probability that the edge is in the graph (``_edge_weights``), so
  each individual's sum over its edges estimates ``(1/n) sum_j w_ij`` over free mates without
  bias; cost ``O(n K)`` per sweep.

Relatedness ``pi_ij`` (expected relatedness, twice the kinship) is Henderson's
``sum_s T_is T_js D_s`` over common ancestors up to a base generation; each individual carries
its ancestors as a sorted id row with values ``T_is sqrt(D_s)`` (see ``yearly.relatedness``).
"""

from __future__ import annotations

import numpy as np
from numba import njit

_PAD = np.iinfo(np.int64).max


@njit(cache=True, inline="always")
def _rel(ids_a, u_a, ids_b, u_b):
    """Sum of u_a u_b over common ids of two sorted rows (padded with the int64 maximum)."""
    la, lb = ids_a.shape[0], ids_b.shape[0]
    p, q = 0, 0
    s = 0.0
    while p < la and q < lb:
        x, y = ids_a[p], ids_b[q]
        if x == _PAD or y == _PAD:
            break
        if x == y:
            s += u_a[p] * u_b[q]
            p += 1
            q += 1
        elif x < y:
            p += 1
        else:
            q += 1
    return s


@njit(cache=True)
def relatedness_pairs(ids, u, a, b):
    """Relatedness of pairs (a[k], b[k]) of rows of the ancestor tables."""
    out = np.empty(a.shape[0])
    for k in range(a.shape[0]):
        out[k] = _rel(ids[a[k]], u[a[k]], ids[b[k]], u[b[k]])
    return out


@njit(cache=True, inline="always")
def _log_pair(i, j, af, am, Zf, BZm, use_rel, rel_f, rel_m, ids, u, lam_f, lam_m, thr):
    """Log weight of female i and male j (local indices); -inf when the pair is forbidden."""
    lw = af[i] + am[j]
    for d in range(Zf.shape[1]):
        lw += Zf[i, d] * BZm[j, d]
    if use_rel:
        a, b = rel_f[i], rel_m[j]
        pi = _rel(ids[a], u[a], ids[b], u[b])
        if pi >= thr:
            return -np.inf
        lw -= 0.5 * (lam_f[i] + lam_m[j]) * pi
    return lw


@njit(cache=True)
def _hb_exact(af, am, Zf, BZm, use_rel, rel_f, rel_m, ids, u, lam_f, lam_m, thr, n_norm,
              sweeps, seed):
    """Exact heat-bath sampling of a matching. Returns the male of each female (-1: none)."""
    np.random.seed(seed)
    nf, nm = af.shape[0], am.shape[0]
    mf = -np.ones(nf, np.int64)
    mm = -np.ones(nm, np.int64)
    buf = np.empty(max(nf, nm))
    lnn = np.log(n_norm)
    for _ in range(sweeps):
        for i in np.random.permutation(nf):
            if mf[i] >= 0:
                mm[mf[i]] = -1
                mf[i] = -1
            tot = 1.0
            for j in range(nm):
                if mm[j] < 0:
                    tot += np.exp(_log_pair(i, j, af, am, Zf, BZm, use_rel, rel_f, rel_m, ids, u,
                                            lam_f, lam_m, thr) - lnn)
                buf[j] = tot
            r = np.random.random() * tot
            if r >= 1.0:
                j = np.searchsorted(buf[:nm], r, side="right")
                if j < nm and mm[j] < 0:
                    mf[i] = j
                    mm[j] = i
        for j in np.random.permutation(nm):
            if mm[j] >= 0:
                mf[mm[j]] = -1
                mm[j] = -1
            tot = 1.0
            for i in range(nf):
                if mf[i] < 0:
                    tot += np.exp(_log_pair(i, j, af, am, Zf, BZm, use_rel, rel_f, rel_m, ids, u,
                                            lam_f, lam_m, thr) - lnn)
                buf[i] = tot
            r = np.random.random() * tot
            if r >= 1.0:
                i = np.searchsorted(buf[:nf], r, side="right")
                if i < nf and mf[i] < 0:
                    mf[i] = j
                    mm[j] = i
    return mf


@njit(cache=True)
def _grid_candidates(cell_from, cell_to, ncell, K, eps, seed):
    """K candidates per individual of ``cell_from`` among the rows of ``cell_to``.

    With probability ``eps`` a candidate is uniform over all of ``cell_to``; otherwise uniform
    over the members in the same or a neighboring cell (every coordinate within one cell). The
    proposal of member ``j`` for individual ``i`` is ``q = eps/m + (1-eps) [j near i] / P_i``
    (``P_i`` members near ``i``; ``q = 1/m`` when none is near). Returns the candidates and
    ``log(K q)``. ``cell_*`` are (n, d) integer cells in ``0..ncell[k]-1``; ``d = 0`` gives
    uniform candidates.
    """
    np.random.seed(seed)
    n, d = cell_from.shape
    m = cell_to.shape[0]
    cand = -np.ones((n, K), np.int64)
    lq = np.zeros((n, K))
    pool = np.zeros(n, np.int64)
    if m == 0:
        return cand, lq, pool
    if d == 0:
        for i in range(n):
            pool[i] = m
            for c in range(K):
                cand[i, c] = np.random.randint(0, m)
                lq[i, c] = np.log(K) - np.log(m)
        return cand, lq, pool
    stride = np.ones(d, np.int64)
    for k in range(d - 2, -1, -1):
        stride[k] = stride[k + 1] * ncell[k + 1]
    total = stride[0] * ncell[0]
    key = np.zeros(m, np.int64)
    for j in range(m):
        for k in range(d):
            key[j] += cell_to[j, k] * stride[k]
    order = np.argsort(key, kind="mergesort")
    start = np.zeros(total + 1, np.int64)
    for j in range(m):
        start[key[j] + 1] += 1
    for c in range(total):
        start[c + 1] += start[c]
    n_nb = 1
    for k in range(d):
        n_nb *= 3
    nb_cells = np.empty(n_nb, np.int64)
    nb_cum = np.empty(n_nb + 1, np.int64)
    off = np.empty(d, np.int64)
    for i in range(n):
        # the neighboring cells of i and their cumulative member counts
        cnt = 0
        nb_cum[0] = 0
        for t in range(n_nb):
            r = t
            ok = True
            lin = 0
            for k in range(d):
                off[k] = r % 3 - 1
                r //= 3
                ck = cell_from[i, k] + off[k]
                if ck < 0 or ck >= ncell[k]:
                    ok = False
                    break
                lin += ck * stride[k]
            if ok and start[lin + 1] > start[lin]:
                nb_cells[cnt] = lin
                nb_cum[cnt + 1] = nb_cum[cnt] + start[lin + 1] - start[lin]
                cnt += 1
        P = nb_cum[cnt]
        pool[i] = P
        # log(K q) for a far and a near member: two values per individual
        q = eps / m if P > 0 else 1.0 / m
        lq_far = np.log(K * q)
        lq_near = np.log(K * (q + (1.0 - eps) / P)) if P > 0 else lq_far
        for c in range(K):
            if P == 0 or np.random.random() < eps:
                j = np.random.randint(0, m)
            else:
                x = np.random.randint(0, P)
                t = np.searchsorted(nb_cum[1:cnt + 1], x, side="right")
                j = order[start[nb_cells[t]] + x - nb_cum[t]]
            cand[i, c] = j
            near = P > 0
            if near:
                for k in range(d):
                    if abs(cell_to[j, k] - cell_from[i, k]) > 1:
                        near = False
                        break
            lq[i, c] = lq_near if near else lq_far
    return cand, lq, pool


@njit(cache=True, inline="always")
def _sort_in_place(x, a, b):
    """Sort ``x[a:b]`` ascending in place: insertion sort for the short lists of the candidate
    graph (about ``2 K`` entries), the library sort for long ones."""
    if b - a > 64:
        x[a:b].sort()
        return
    for p in range(a + 1, b):
        v = x[p]
        q = p - 1
        while q >= a and x[q] > v:
            x[q + 1] = x[q]
            q -= 1
        x[q + 1] = v


@njit(cache=True)
def _build_graph(cand_f, cand_m, nm):
    """The candidate graph in CSR form: an edge wherever a female proposed a male or a male
    proposed a female, each pair once. Returns (ptr_f, nbr_f) by female and (ptr_m, nbr_m,
    eid_m) by male, ``eid_m`` the edge's position in the female order."""
    nf, K = cand_f.shape
    Km = cand_m.shape[1]
    cnt = np.zeros(nf + 1, np.int64)
    for i in range(nf):
        for c in range(K):
            if cand_f[i, c] >= 0:
                cnt[i + 1] += 1
    for j in range(nm):
        for c in range(Km):
            i = cand_m[j, c]
            if i >= 0:
                cnt[i + 1] += 1
    for i in range(nf):
        cnt[i + 1] += cnt[i]
    raw = np.empty(cnt[nf], np.int64)
    fill = cnt[:nf].copy()
    for i in range(nf):
        for c in range(K):
            j = cand_f[i, c]
            if j >= 0:
                raw[fill[i]] = j
                fill[i] += 1
    for j in range(nm):
        for c in range(Km):
            i = cand_m[j, c]
            if i >= 0:
                raw[fill[i]] = j
                fill[i] += 1
    # sort and deduplicate each female's list in place
    ptr_f = np.zeros(nf + 1, np.int64)
    out = 0
    for i in range(nf):
        a, b = cnt[i], cnt[i + 1]
        _sort_in_place(raw, a, b)
        last = -1
        for p in range(a, b):      # compaction: out <= p, so nothing unread is overwritten
            x = raw[p]
            if x != last:
                raw[out] = x
                out += 1
                last = x
        ptr_f[i + 1] = out
    nbr_f = raw[:out].copy()
    # by male: counting sort of the edges
    ptr_m = np.zeros(nm + 1, np.int64)
    for e in range(out):
        ptr_m[nbr_f[e] + 1] += 1
    for j in range(nm):
        ptr_m[j + 1] += ptr_m[j]
    pos = ptr_m[:nm].copy()
    nbr_m = np.empty(out, np.int64)
    eid_m = np.empty(out, np.int64)
    for i in range(nf):
        for e in range(ptr_f[i], ptr_f[i + 1]):
            j = nbr_f[e]
            nbr_m[pos[j]] = i
            eid_m[pos[j]] = e
            pos[j] += 1
    return ptr_f, nbr_f, ptr_m, nbr_m, eid_m


@njit(cache=True)
def _edge_rows(ptr_f):
    """Female of every edge of a CSR graph."""
    nf = ptr_f.shape[0] - 1
    ei = np.empty(ptr_f[nf], np.int64)
    for i in range(nf):
        for e in range(ptr_f[i], ptr_f[i + 1]):
            ei[e] = i
    return ei


@njit(cache=True)
def _edge_weights(ei, ej, af, am, Zf, BZm, use_rel, rel_f, rel_m, ids, u, lam_f, lam_m, thr,
                  n_norm, cf, cm, Pf, Pm, eps, K):
    """Weights ``w_ij / (n pi_ij)`` of the edges of the candidate graph, ``pi_ij`` the
    probability that the edge is in the graph (proposed by either side in ``K`` draws each)."""
    E = ei.shape[0]
    nf, nm = af.shape[0], am.shape[0]
    w = np.zeros(E)
    lnn = np.log(n_norm)
    # K log(1 - q) of each individual for a near and a far member (`_q` takes two values per
    # individual), computed once instead of per edge; the same arithmetic, so the same weights
    lf_near, lf_far = _log_miss(cf.shape[0], Pf, eps, nm, K)
    lm_near, lm_far = _log_miss(cm.shape[0], Pm, eps, nf, K)
    d = cf.shape[1]
    for e in range(E):
        i, j = ei[e], ej[e]
        lw = _log_pair(i, j, af, am, Zf, BZm, use_rel, rel_f, rel_m, ids, u, lam_f, lam_m, thr)
        if lw == -np.inf:
            continue
        near = True
        for k in range(d):
            if abs(cf[i, k] - cm[j, k]) > 1:
                near = False
                break
        if near:
            pi = -np.expm1(lf_near[i] + lm_near[j])
        else:
            pi = -np.expm1(lf_far[i] + lm_far[j])
        w[e] = np.exp(lw - lnn) / pi
    return w


@njit(cache=True)
def _log_miss(n, P, eps, m, K):
    """``K log(1 - q)`` (`_q`, ``q`` capped below one) for a near and a far member, per
    individual."""
    near = np.empty(n)
    far = np.empty(n)
    for i in range(n):
        if P[i] == 0:
            q = 1.0 / m
            near[i] = far[i] = K * np.log1p(-min(q, 1.0 - 1e-15))
            continue
        q = eps / m
        far[i] = K * np.log1p(-min(q, 1.0 - 1e-15))
        q += (1.0 - eps) / P[i]
        near[i] = K * np.log1p(-min(q, 1.0 - 1e-15))
    return near, far


@njit(cache=True)
def _hb_graph(ptr_f, nbr_f, w_f, ptr_m, nbr_m, w_m, sweeps, seed):
    """Heat-bath sampling of a matching on a bipartite graph with edge weights (CSR by female
    and by male)."""
    np.random.seed(seed)
    nf = ptr_f.shape[0] - 1
    nm = ptr_m.shape[0] - 1
    mf = -np.ones(nf, np.int64)
    mm = -np.ones(nm, np.int64)
    dmax = 1
    for i in range(nf):
        dmax = max(dmax, ptr_f[i + 1] - ptr_f[i])
    for j in range(nm):
        dmax = max(dmax, ptr_m[j + 1] - ptr_m[j])
    buf = np.empty(dmax)
    for _ in range(sweeps):
        for i in np.random.permutation(nf):
            if mf[i] >= 0:
                mm[mf[i]] = -1
                mf[i] = -1
            a, b = ptr_f[i], ptr_f[i + 1]
            tot = 1.0
            for e in range(a, b):
                if mm[nbr_f[e]] < 0:
                    tot += w_f[e]
                buf[e - a] = tot
            r = np.random.random() * tot
            if r >= 1.0 and b > a:
                c = np.searchsorted(buf[: b - a], r, side="right")
                if c < b - a:
                    j = nbr_f[a + c]
                    if mm[j] < 0:
                        mf[i] = j
                        mm[j] = i
        for j in np.random.permutation(nm):
            if mm[j] >= 0:
                mf[mm[j]] = -1
                mm[j] = -1
            a, b = ptr_m[j], ptr_m[j + 1]
            tot = 1.0
            for e in range(a, b):
                if mf[nbr_m[e]] < 0:
                    tot += w_m[e]
                buf[e - a] = tot
            r = np.random.random() * tot
            if r >= 1.0 and b > a:
                c = np.searchsorted(buf[: b - a], r, side="right")
                if c < b - a:
                    i = nbr_m[a + c]
                    if mf[i] < 0:
                        mf[i] = j
                        mm[j] = i
    return mf


@njit(cache=True)
def _scale_cand(Zf, BZm, qf, qm, cand, lq, nm):
    """Log of an estimate of the mean of exp(pair term) over the female-male pairs, from the
    females' candidates (pair term: ``z_i'B z_j - quad_i - quad_j``); computed with the largest
    term factored out, so far-apart pools do not underflow."""
    n, K = cand.shape
    gmax = -np.inf
    for i in range(n):
        for c in range(K):
            j = cand[i, c]
            if j < 0:
                continue
            g = -qf[i] - qm[j] - lq[i, c]
            for d in range(Zf.shape[1]):
                g += Zf[i, d] * BZm[j, d]
            if g > gmax:
                gmax = g
    if gmax == -np.inf:
        return 0.0
    tot = 0.0
    for i in range(n):
        for c in range(K):
            j = cand[i, c]
            if j < 0:
                continue
            g = -qf[i] - qm[j] - lq[i, c]
            for d in range(Zf.shape[1]):
                g += Zf[i, d] * BZm[j, d]
            tot += np.exp(g - gmax)
    return gmax + np.log(tot / (n * nm))


@njit(cache=True)
def _scale_pairs(Zf, BZm, qf, qm, a, b):
    """Log of the mean of exp(pair term) over the listed pairs (a[k], b[k]), with the largest
    term factored out."""
    m = a.shape[0]
    g = np.empty(m)
    gmax = -np.inf
    for k in range(m):
        i, j = a[k], b[k]
        v = -qf[i] - qm[j]
        for d in range(Zf.shape[1]):
            v += Zf[i, d] * BZm[j, d]
        g[k] = v
        if v > gmax:
            gmax = v
    tot = 0.0
    for k in range(m):
        tot += np.exp(g[k] - gmax)
    return gmax + np.log(tot / m)


@njit(cache=True)
def _reproduce(e_pair, e_year, pf, pm, pstart, birth, phi, nu, fa, amin, fd, fn, fs, n_ind,
               seed, collect=True):
    """Reproduction over the pair-years (sorted by year), eq:birth-prob.

    ``fs`` is the factor by whole calendar years ``tau`` since the mother's last birth
    (``fs[tau]``, the last entry continuing; ``tau = 1`` is the calendar year right after it); a
    mother without an earlier birth has factor one. A factor of zero skips the pair-year (the
    hard minimum spacing), exactly as a gap test would.

    Returns the pair and year of each birth (first ``nb`` entries), ``nb``, and the sum of the
    yearly birth probabilities along the drawn path (an unbiased estimate of the expected number
    of births, of lower variance than the count). ``collect=False`` (the size solve) draws the
    same path with the same random numbers but records no births: the pair and year arrays are
    then empty, and ``nb`` and the expected number are those of the collecting call.
    """
    np.random.seed(seed)
    E = e_pair.shape[0]
    kids = np.zeros(n_ind, np.int64)
    last = np.full(n_ind, -(1 << 40), np.int64)
    pk = np.zeros(pf.shape[0], np.int64)
    out_p = np.empty(E if collect else 0, np.int64)
    out_y = np.empty(E if collect else 0, np.int64)
    nb = 0
    expected = 0.0
    La, Ld, Ln, Ls = fa.shape[0], fd.shape[0], fn.shape[0], fs.shape[0]
    for e in range(E):
        p = e_pair[e]
        y = e_year[e]
        f = pf[p]
        m = pm[p]
        u = np.random.random()
        s = 1.0
        if last[f] > -(1 << 39):
            s = fs[min(y - last[f], Ls - 1)]
            if s <= 0.0:
                continue
        ai = y - birth[f] - amin
        if ai < 0 or ai >= La:
            continue
        di = min(y - pstart[p], Ld - 1)
        ni = min(kids[f] + kids[m] - pk[p], Ln - 1)
        b = nu * phi[f] * phi[m] * fa[ai] * fd[di] * fn[ni] * s
        if b > 1.0:
            b = 1.0
        expected += b
        if u < b:
            if collect:
                out_p[nb] = p
                out_y[nb] = y
            nb += 1
            kids[f] += 1
            kids[m] += 1
            pk[p] += 1
            last[f] = y
    if not collect:
        return out_p, out_y, nb, expected
    return out_p[:nb], out_y[:nb], nb, expected
