"""Numba kernels for `population.pedigree`: O(N) CSR counting sort, local bidirectional BFS
mating distance, and Meuwissen-Luo inbreeding."""

from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(cache=True)
def _heapsort_i64(a, lo, hi):
    """In-place heapsort of ``a[lo:hi]``."""
    n = hi - lo
    for start in range(n // 2 - 1, -1, -1):
        root = start
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            if child + 1 < n and a[lo + child] < a[lo + child + 1]:
                child += 1
            if a[lo + root] < a[lo + child]:
                tmp = a[lo + root]
                a[lo + root] = a[lo + child]
                a[lo + child] = tmp
                root = child
            else:
                break
    for end in range(n - 1, 0, -1):
        tmp = a[lo + end]
        a[lo + end] = a[lo]
        a[lo] = tmp
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            if child + 1 < end and a[lo + child] < a[lo + child + 1]:
                child += 1
            if a[lo + root] < a[lo + child]:
                tmp = a[lo + root]
                a[lo + root] = a[lo + child]
                a[lo + child] = tmp
                root = child
            else:
                break


@njit(cache=True)
def _heapsort_pair_i64(a, b, lo, hi):
    """In-place heapsort of ``(a[lo:hi], b[lo:hi])`` ordered by ``a``."""
    n = hi - lo
    for start in range(n // 2 - 1, -1, -1):
        root = start
        while True:
            child = 2 * root + 1
            if child >= n:
                break
            if child + 1 < n and a[lo + child] < a[lo + child + 1]:
                child += 1
            if a[lo + root] < a[lo + child]:
                ta, tb = a[lo + root], b[lo + root]
                a[lo + root], b[lo + root] = a[lo + child], b[lo + child]
                a[lo + child], b[lo + child] = ta, tb
                root = child
            else:
                break
    for end in range(n - 1, 0, -1):
        ta, tb = a[lo + end], b[lo + end]
        a[lo + end], b[lo + end] = a[lo], b[lo]
        a[lo], b[lo] = ta, tb
        root = 0
        while True:
            child = 2 * root + 1
            if child >= end:
                break
            if child + 1 < end and a[lo + child] < a[lo + child + 1]:
                child += 1
            if a[lo + root] < a[lo + child]:
                ta, tb = a[lo + root], b[lo + root]
                a[lo + root], b[lo + root] = a[lo + child], b[lo + child]
                a[lo + child], b[lo + child] = ta, tb
                root = child
            else:
                break


@njit(cache=True)
def csr_counting_sort(src, dst, n):
    """O(n + E) CSR adjacency ``(indptr, indices)`` for ``src -> dst`` with sorted rows."""
    m = src.shape[0]
    counts = np.zeros(n, dtype=np.int64)
    for k in range(m):
        counts[src[k]] += 1
    indptr = np.zeros(n + 1, dtype=np.int64)
    acc = np.int64(0)
    for i in range(n):
        acc += counts[i]
        indptr[i + 1] = acc
    cursor = indptr[:-1].copy()
    indices = np.empty(m, dtype=np.int64)
    for k in range(m):
        u = src[k]
        p = cursor[u]
        indices[p] = dst[k]
        cursor[u] = p + 1
    for i in range(n):
        lo = indptr[i]
        hi = indptr[i + 1]
        deg = hi - lo
        if deg <= 1:
            continue
        if deg == 2:
            if indices[lo] > indices[lo + 1]:
                tmp = indices[lo]
                indices[lo] = indices[lo + 1]
                indices[lo + 1] = tmp
        elif deg <= 32:
            for p in range(lo + 1, hi):
                v = indices[p]
                q = p - 1
                while q >= lo and indices[q] > v:
                    indices[q + 1] = indices[q]
                    q -= 1
                indices[q + 1] = v
        else:
            _heapsort_i64(indices, lo, hi)
    return indptr, indices


@njit(cache=True)
def csr_counting_sort_mates(u_arr, v_arr, n):
    """O(n + E) undirected mate CSR ``(indptr, nbr, eid)`` from edge endpoints ``u_arr, v_arr``."""
    e = u_arr.shape[0]
    counts = np.zeros(n, dtype=np.int64)
    for k in range(e):
        counts[u_arr[k]] += 1
        counts[v_arr[k]] += 1
    indptr = np.zeros(n + 1, dtype=np.int64)
    acc = np.int64(0)
    for i in range(n):
        acc += counts[i]
        indptr[i + 1] = acc
    cursor = indptr[:-1].copy()
    nbr = np.empty(2 * e, dtype=np.int64)
    eid = np.empty(2 * e, dtype=np.int64)
    for k in range(e):
        u = u_arr[k]
        v = v_arr[k]
        pu = cursor[u]
        nbr[pu] = v
        eid[pu] = k
        cursor[u] = pu + 1
        pv = cursor[v]
        nbr[pv] = u
        eid[pv] = k
        cursor[v] = pv + 1
    for i in range(n):
        lo = indptr[i]
        hi = indptr[i + 1]
        deg = hi - lo
        if deg <= 1:
            continue
        if deg == 2:
            if nbr[lo] > nbr[lo + 1]:
                tn, te = nbr[lo], eid[lo]
                nbr[lo], eid[lo] = nbr[lo + 1], eid[lo + 1]
                nbr[lo + 1], eid[lo + 1] = tn, te
        elif deg <= 32:
            for p in range(lo + 1, hi):
                vn, ve = nbr[p], eid[p]
                q = p - 1
                while q >= lo and nbr[q] > vn:
                    nbr[q + 1] = nbr[q]
                    eid[q + 1] = eid[q]
                    q -= 1
                nbr[q + 1] = vn
                eid[q + 1] = ve
        else:
            _heapsort_pair_i64(nbr, eid, lo, hi)
    return indptr, nbr, eid


# -- Local bidirectional BFS for mating_distance ----------------------------------------------

@njit(cache=True, inline="always")
def _ht_hash(key, mask):
    x = np.uint64(key) * np.uint64(11400714819323198485)
    return np.int64((x ^ (x >> np.uint64(32))) & np.uint64(mask))


@njit(cache=True)
def _ht_get(keys, vals, key):
    mask = keys.shape[0] - 1
    idx = _ht_hash(key, mask)
    while True:
        k = keys[idx]
        if k == key:
            return vals[idx]
        if k == -1:
            return np.int32(-1)
        idx = (idx + 1) & mask


@njit(cache=True)
def _ht_put(keys, vals, sz, key, val):
    cap = keys.shape[0]
    if 2 * (sz + 1) >= cap:
        new_cap = cap * 2
        nkeys = np.full(new_cap, -1, dtype=np.int64)
        nvals = np.empty(new_cap, dtype=np.int32)
        nmask = new_cap - 1
        for i in range(cap):
            ok = keys[i]
            if ok != -1:
                idx = _ht_hash(ok, nmask)
                while nkeys[idx] != -1:
                    idx = (idx + 1) & nmask
                nkeys[idx] = ok
                nvals[idx] = vals[i]
        keys = nkeys
        vals = nvals
        cap = new_cap
    mask = cap - 1
    idx = _ht_hash(key, mask)
    while True:
        k = keys[idx]
        if k == -1:
            keys[idx] = key
            vals[idx] = val
            return keys, vals, sz + 1, True
        if k == key:
            return keys, vals, sz, False
        idx = (idx + 1) & mask


@njit(cache=True)
def _bfs_pair_distance(indptr, nbr, u, v):
    """Exact unweighted shortest-path length between ``u`` and ``v`` via bidirectional BFS."""
    if u == v:
        return 0.0
    lu0, lu1 = indptr[u], indptr[u + 1]
    lv0, lv1 = indptr[v], indptr[v + 1]
    du = lu1 - lu0
    dv = lv1 - lv0
    if du == 0 or dv == 0:
        return np.inf
    # 1-hop fast path (scan smaller adjacency list; sorted rows allow early exit)
    if du <= dv:
        for p in range(lu0, lu1):
            w = nbr[p]
            if w == v:
                return 1.0
            if w > v:
                break
    else:
        for p in range(lv0, lv1):
            w = nbr[p]
            if w == u:
                return 1.0
            if w > u:
                break
    # Bidirectional BFS over local mate component
    ku = np.full(16, -1, dtype=np.int64)
    vu = np.empty(16, dtype=np.int32)
    kv = np.full(16, -1, dtype=np.int64)
    vv = np.empty(16, dtype=np.int32)
    ku, vu, su, _ = _ht_put(ku, vu, 0, u, np.int32(0))
    kv, vv, sv, _ = _ht_put(kv, vv, 0, v, np.int32(0))
    qu = np.empty(16, dtype=np.int64)
    qv = np.empty(16, dtype=np.int64)
    qu[0] = u
    qv[0] = v
    nu = 1
    nv = 1
    dist_u = np.int32(0)
    dist_v = np.int32(0)
    while nu > 0 and nv > 0:
        if nu <= nv:
            nd = dist_u + np.int32(1)
            nxt = np.empty(max(16, nu * 2), dtype=np.int64)
            nn = 0
            for i in range(nu):
                x = qu[i]
                for p in range(indptr[x], indptr[x + 1]):
                    w = nbr[p]
                    other = _ht_get(kv, vv, w)
                    if other >= 0:
                        return float(nd + other)
                    ku, vu, su, added = _ht_put(ku, vu, su, w, nd)
                    if added:
                        if nn == nxt.shape[0]:
                            bigger = np.empty(nn * 2, dtype=np.int64)
                            bigger[:nn] = nxt
                            nxt = bigger
                        nxt[nn] = w
                        nn += 1
            qu = nxt
            nu = nn
            dist_u = nd
        else:
            nd = dist_v + np.int32(1)
            nxt = np.empty(max(16, nv * 2), dtype=np.int64)
            nn = 0
            for i in range(nv):
                x = qv[i]
                for p in range(indptr[x], indptr[x + 1]):
                    w = nbr[p]
                    other = _ht_get(ku, vu, w)
                    if other >= 0:
                        return float(nd + other)
                    kv, vv, sv, added = _ht_put(kv, vv, sv, w, nd)
                    if added:
                        if nn == nxt.shape[0]:
                            bigger = np.empty(nn * 2, dtype=np.int64)
                            bigger[:nn] = nxt
                            nxt = bigger
                        nxt[nn] = w
                        nn += 1
            qv = nxt
            nv = nn
            dist_v = nd
    return np.inf


@njit(cache=True)
def connected_components_uf(u_arr, v_arr, n):
    """Connected component id ``0..C-1`` (int32) of each node via union-find."""
    parent = np.arange(n, dtype=np.int32)
    for k in range(u_arr.shape[0]):
        ru = np.int32(u_arr[k])
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]
        rv = np.int32(v_arr[k])
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]
        if ru != rv:
            if ru < rv:
                parent[rv] = ru
            else:
                parent[ru] = rv
    comp = np.empty(n, dtype=np.int32)
    root_id = np.full(n, -1, dtype=np.int32)
    cid = np.int32(0)
    for i in range(n):
        r = np.int32(i)
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
        lab = root_id[r]
        if lab < 0:
            lab = cid
            root_id[r] = lab
            cid += 1
        comp[i] = lab
    return comp


@njit(cache=True, parallel=True)
def mating_distance_bfs(indptr, nbr, comp, a, b, out):
    """Mating distance for each pair ``(a[k], b[k])`` via component filter + bidirectional BFS."""
    for k in prange(a.shape[0]):
        u = a[k]
        v = b[k]
        if u == v:
            out[k] = 0.0
        elif comp[u] != comp[v]:
            out[k] = np.inf
        else:
            out[k] = _bfs_pair_distance(indptr, nbr, u, v)


# -- Meuwissen-Luo inbreeding (generation-bucketed exact two-vector sweep) --------------------

@njit(cache=True)
def collect_inbreeding_need(starts, mo, fa, raw_gen, gen_bucket, n_buckets, base, F):
    """Collect every ancestor-or-self of ``starts`` (above ``base``) with NaN ``F``,
    ordered by increasing generation bucket."""
    n = F.shape[0]
    visited = np.zeros(n, dtype=np.uint8)
    stack = np.empty(max(64, starts.shape[0] * 2), dtype=np.int64)
    sp = 0
    for i in range(starts.shape[0]):
        x = starts[i]
        if x >= 0 and raw_gen[x] > base and visited[x] == 0:
            visited[x] = 1
            if sp == stack.shape[0]:
                bigger = np.empty(sp * 2, dtype=np.int64)
                bigger[:sp] = stack
                stack = bigger
            stack[sp] = x
            sp += 1
    need = np.empty(max(64, sp), dtype=np.int64)
    nn = 0
    bcounts = np.zeros(n_buckets, dtype=np.int64)
    while sp > 0:
        sp -= 1
        x = stack[sp]
        if np.isnan(F[x]):
            if nn == need.shape[0]:
                bigger = np.empty(nn * 2, dtype=np.int64)
                bigger[:nn] = need
                need = bigger
            need[nn] = x
            nn += 1
            bcounts[gen_bucket[x]] += 1
        m = mo[x]
        if m >= 0 and raw_gen[m] > base and visited[m] == 0:
            visited[m] = 1
            if sp == stack.shape[0]:
                bigger = np.empty(sp * 2, dtype=np.int64)
                bigger[:sp] = stack
                stack = bigger
            stack[sp] = m
            sp += 1
        f = fa[x]
        if f >= 0 and raw_gen[f] > base and visited[f] == 0:
            visited[f] = 1
            if sp == stack.shape[0]:
                bigger = np.empty(sp * 2, dtype=np.int64)
                bigger[:sp] = stack
                stack = bigger
            stack[sp] = f
            sp += 1
    if nn == 0:
        return np.empty(0, dtype=np.int64)
    # Counting sort need by generation bucket (oldest first)
    boff = np.zeros(n_buckets, dtype=np.int64)
    acc = np.int64(0)
    for b in range(n_buckets):
        boff[b] = acc
        acc += bcounts[b]
    ordered = np.empty(nn, dtype=np.int64)
    for i in range(nn):
        x = need[i]
        b = gen_bucket[x]
        ordered[boff[b]] = x
        boff[b] += 1
    return ordered


@njit(cache=True)
def compute_inbreeding_ml(ordered, mo, fa, raw_gen, gen_bucket, n_buckets, base, F):
    """Fill ``F[x]`` for ``x`` in ``ordered`` (non-decreasing generation order) via exact
    generation-bucketed Meuwissen-Luo / Henderson decomposition ``F_i = sum_j L_{s,j} L_{d,j} D_j / 2``."""
    n = F.shape[0]
    Ls = np.zeros(n, dtype=np.float64)
    Ld = np.zeros(n, dtype=np.float64)
    nxt = np.empty(n, dtype=np.int64)
    head = np.full(n_buckets, -1, dtype=np.int64)
    prev_s = np.int64(-1)
    prev_d = np.int64(-1)
    prev_f = 0.0
    for idx in range(ordered.shape[0]):
        x = ordered[idx]
        s = mo[x]
        d = fa[x]
        if s < 0 or d < 0 or raw_gen[x] <= base:
            F[x] = 0.0
            continue
        if s > d:
            tmp = s
            s = d
            d = tmp
        if s == prev_s and d == prev_d:
            F[x] = prev_f
            continue
        if s == d:
            val = 0.5 * (1.0 + F[s])
            F[x] = val
            prev_s = s
            prev_d = d
            prev_f = val
            continue
        bs = gen_bucket[s]
        bd = gen_bucket[d]
        Ls[s] = 1.0
        nxt[s] = head[bs]
        head[bs] = s
        Ld[d] = 1.0
        nxt[d] = head[bd]
        head[bd] = d
        cnt_s = 1
        cnt_d = 1
        top_b = bs if bs >= bd else bd
        min_b = bs if bs <= bd else bd
        acc = 0.0
        b = top_b
        while b >= min_b:
            j = head[b]
            head[b] = -1
            while j != -1:
                jn = nxt[j]
                vs = Ls[j]
                vd = Ld[j]
                Ls[j] = 0.0
                Ld[j] = 0.0
                if vs > 0.0:
                    cnt_s -= 1
                if vd > 0.0:
                    cnt_d -= 1
                if vs > 0.0 and vd > 0.0:
                    dj = 1.0
                    if raw_gen[j] > base:
                        mj = mo[j]
                        fj = fa[j]
                        if mj >= 0:
                            dj -= 0.25 * (1.0 + F[mj])
                        if fj >= 0:
                            dj -= 0.25 * (1.0 + F[fj])
                    acc += vs * vd * dj
                if raw_gen[j] > base:
                    hs = 0.5 * vs
                    hd = 0.5 * vd
                    mj = mo[j]
                    if mj >= 0:
                        ps = Ls[mj]
                        pd = Ld[mj]
                        if ps == 0.0 and pd == 0.0:
                            bm = gen_bucket[mj]
                            nxt[mj] = head[bm]
                            head[bm] = mj
                            if bm < min_b:
                                min_b = bm
                        if hs > 0.0:
                            if ps == 0.0:
                                cnt_s += 1
                            Ls[mj] = ps + hs
                        if hd > 0.0:
                            if pd == 0.0:
                                cnt_d += 1
                            Ld[mj] = pd + hd
                    fj = fa[j]
                    if fj >= 0:
                        ps = Ls[fj]
                        pd = Ld[fj]
                        if ps == 0.0 and pd == 0.0:
                            bf = gen_bucket[fj]
                            nxt[fj] = head[bf]
                            head[bf] = fj
                            if bf < min_b:
                                min_b = bf
                        if hs > 0.0:
                            if ps == 0.0:
                                cnt_s += 1
                            Ls[fj] = ps + hs
                        if hd > 0.0:
                            if pd == 0.0:
                                cnt_d += 1
                            Ld[fj] = pd + hd
                j = jn
            if cnt_s == 0 or cnt_d == 0:
                for cb in range(b - 1, min_b - 1, -1):
                    j = head[cb]
                    head[cb] = -1
                    while j != -1:
                        jn = nxt[j]
                        Ls[j] = 0.0
                        Ld[j] = 0.0
                        j = jn
                break
            b -= 1
        val = 0.5 * acc
        F[x] = val
        prev_s = s
        prev_d = d
        prev_f = val
