"""numpy's PCG64 and PCG64DXSM in Numba: step, output, jump ahead, and founder allele pieces.

Reproduces numpy's bit generators bit for bit (tested against numpy in
``tests/founders/test_pcg.py``), so that compiled code can jump to any point of a numpy stream
and read it there. Nothing in the package calls this module yet; it is the generator the
on-demand founders of ``notes/genomes_on_demand_design.md`` (part A) are to be built on.

**Representation.** A generator state is a ``(4,)`` uint64 array ``[state_hi, state_lo,
inc_hi, inc_lo]``: the 128-bit LCG state and increment as two 64-bit halves each (numpy's
``bit_generator.state["state"]``). The 32-bit buffer numpy keeps for ``next_uint32``
(``has_uint32``, ``uinteger``) is not part of it: ``random_raw`` and ``advance`` neither read nor
keep that buffer (``advance`` clears it), and the founder stream is read through ``random_raw``.

**The two generators.** Both are a 128-bit LCG, ``s <- s * mult + inc (mod 2**128)``:

- PCG64 (``dxsm=False``, numpy's default): ``mult`` is the 128-bit PCG multiplier; each draw
  steps first, then outputs XSL-RR of the new state: ``rotr64(hi ^ lo, hi >> 58)``.
- PCG64DXSM (``dxsm=True``): ``mult`` is the 64-bit "cheap" multiplier; each draw outputs DXSM of
  the old state (``hi ^= hi >> 32; hi *= cheap; hi ^= hi >> 48; hi *= lo | 1``), then steps.

**Jumping.** Advancing by ``d`` steps is an affine map ``s <- A_d s + C_d`` whose coefficients
depend only on ``d``, ``mult`` and ``inc`` (`jump_coeffs`, about 2 log2(d) 128-bit products).
numpy's ``advance(d)`` is this map with ``d`` taken mod 2**128; ``jumped(j)`` is ``advance(j *
0x9e3779b97f4a7c15f39cc0605cedc835)``. Where many states are jumped by the same ``d`` (every
stream block jumped to one haplotype's offset), the coefficients are computed once and each
jump costs one 128-bit multiply-add, about the cost of one draw.

**The founder allele stream** (see `founders.base`): stream block ``i`` covers sites
``a_i : a_i + w_i``; its 32-bit uniforms are the ``random_raw`` draws from the block's start
state viewed as little-endian uint32 (low half first), row-major, so haplotype ``r``'s uniform at
site ``a_i + j`` is uniform number ``r * w_i + j`` of the block. Allele 1 is drawn when that
uniform is below the site's threshold ``floor(p 2**32)`` or the frequency is 1. `block_states`
gives the start state of every block (the layout pass), and `draw_pieces` draws any set of
(haplotype, block) pieces from them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from llvmlite import ir
from numba import njit, prange, types
from numba.extending import intrinsic

__all__ = [
    "PCG64_MULT",
    "CHEAP_MULT",
    "JUMP_STEP",
    "state_of",
    "set_state",
    "advance",
    "jumped",
    "jump_coeffs",
    "random_raw",
    "random",
    "block_states",
    "draw_pieces",
    "draw_scattered",
    "FounderStream",
    "founder_stream",
]

#: PCG64's 128-bit LCG multiplier.
PCG64_MULT = 0x2360ED051FC65DA44385DF649FCCF645
#: PCG64DXSM's 64-bit ("cheap") multiplier, used both by its LCG step and its output function.
CHEAP_MULT = 0xDA942042E4DD58B5
#: numpy's ``jumped`` advances by ``jumps * JUMP_STEP`` (the golden ratio times 2**128).
JUMP_STEP = 0x9E3779B97F4A7C15F39CC0605CEDC835

_MASK64 = (1 << 64) - 1
_MASK128 = (1 << 128) - 1

# Compiled code spells its uint64 constants as ``np.uint64(...)`` calls: numpy scalar globals
# are frozen as int64 literals, and mixing int64 with uint64 gives float64 in Numba.


# ---------------------------------------------------------------------------------------------
# 128-bit arithmetic on two uint64 halves
# ---------------------------------------------------------------------------------------------

@intrinsic
def _mulhi(typingctx, a, b):
    """High 64 bits of the 128-bit product of uint64 ``a`` and ``b`` (one native multiply)."""
    if a != types.uint64 or b != types.uint64:
        return None
    sig = types.uint64(types.uint64, types.uint64)

    def codegen(context, builder, signature, args):
        i128 = ir.IntType(128)
        p = builder.mul(builder.zext(args[0], i128), builder.zext(args[1], i128))
        return builder.trunc(builder.lshr(p, ir.Constant(i128, 64)), ir.IntType(64))

    return sig, codegen


@njit(cache=True, inline="always")
def _mul128(ah, al, bh, bl):
    """``a * b mod 2**128``, as (hi, lo)."""
    return _mulhi(al, bl) + ah * bl + al * bh, al * bl


@njit(cache=True, inline="always")
def _add128(ah, al, bh, bl):
    lo = al + bl
    return ah + bh + np.uint64(lo < al), lo


@njit(cache=True, inline="always")
def _muladd128(sh, sl, ah, al, ch, cl):
    """``a * s + c mod 2**128``, as (hi, lo)."""
    ph, pl = _mul128(sh, sl, ah, al)
    return _add128(ph, pl, ch, cl)


@njit(cache=True, inline="always")
def _mult(dxsm):
    if dxsm:
        return np.uint64(0), np.uint64(0xDA942042E4DD58B5)
    return np.uint64(0x2360ED051FC65DA4), np.uint64(0x4385DF649FCCF645)


@njit(cache=True)
def _coeffs(d_hi, d_lo, m_hi, m_lo, inc_hi, inc_lo):
    """(A, C) with ``advance by d = s -> A s + C`` for the LCG ``s -> m s + inc`` (numpy's
    ``pcg_advance_lcg_128``: square-and-multiply over the bits of ``d``)."""
    acc_mh, acc_ml = np.uint64(0), np.uint64(1)
    acc_ph, acc_pl = np.uint64(0), np.uint64(0)
    cur_mh, cur_ml = m_hi, m_lo
    cur_ph, cur_pl = inc_hi, inc_lo
    while d_hi != np.uint64(0) or d_lo != np.uint64(0):
        if d_lo & np.uint64(1):
            acc_mh, acc_ml = _mul128(acc_mh, acc_ml, cur_mh, cur_ml)
            acc_ph, acc_pl = _muladd128(acc_ph, acc_pl, cur_mh, cur_ml, cur_ph, cur_pl)
        # cur_plus *= cur_mult + 1; cur_mult *= cur_mult
        m1h, m1l = _add128(cur_mh, cur_ml, np.uint64(0), np.uint64(1))
        cur_ph, cur_pl = _mul128(m1h, m1l, cur_ph, cur_pl)
        cur_mh, cur_ml = _mul128(cur_mh, cur_ml, cur_mh, cur_ml)
        d_lo = (d_lo >> np.uint64(1)) | (d_hi << np.uint64(63))
        d_hi = d_hi >> np.uint64(1)
    return acc_mh, acc_ml, acc_ph, acc_pl


# ---------------------------------------------------------------------------------------------
# One draw
# ---------------------------------------------------------------------------------------------

@njit(cache=True, inline="always")
def _xsl_rr(hi, lo):
    v = hi ^ lo
    rot = hi >> np.uint64(58)
    return (v >> rot) | (v << ((np.uint64(64) - rot) & np.uint64(63)))


@njit(cache=True, inline="always")
def _dxsm(hi, lo):
    lo = lo | np.uint64(1)
    hi = hi ^ (hi >> np.uint64(32))
    hi = hi * np.uint64(0xDA942042E4DD58B5)
    hi = hi ^ (hi >> np.uint64(48))
    return hi * lo


@njit(cache=True, inline="always")
def _next(sh, sl, ih, il, dxsm):
    """One ``random_raw`` draw: (output, new state hi, new state lo)."""
    mh, ml = _mult(dxsm)
    if dxsm:                                     # output of the old state, then step
        out = _dxsm(sh, sl)
        sh, sl = _muladd128(sh, sl, mh, ml, ih, il)
        return out, sh, sl
    sh, sl = _muladd128(sh, sl, mh, ml, ih, il)  # step, then output of the new state
    return _xsl_rr(sh, sl), sh, sl


@njit(cache=True)
def _fill_raw(s, out, dxsm):
    sh, sl, ih, il = s[0], s[1], s[2], s[3]
    for k in range(out.shape[0]):
        out[k], sh, sl = _next(sh, sl, ih, il, dxsm)
    s[0], s[1] = sh, sl


@njit(cache=True)
def _fill_double(s, out, dxsm):
    sh, sl, ih, il = s[0], s[1], s[2], s[3]
    for k in range(out.shape[0]):
        x, sh, sl = _next(sh, sl, ih, il, dxsm)
        out[k] = np.float64(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    s[0], s[1] = sh, sl


# ---------------------------------------------------------------------------------------------
# Python-level interface
# ---------------------------------------------------------------------------------------------

def _is_dxsm(bg: np.random.BitGenerator) -> bool:
    if type(bg) is np.random.PCG64DXSM:
        return True
    if type(bg) is np.random.PCG64:
        return False
    raise TypeError(f"expected numpy PCG64 or PCG64DXSM, got {type(bg).__name__}")


def _split(x: int) -> tuple[np.uint64, np.uint64]:
    x &= _MASK128
    return np.uint64(x >> 64), np.uint64(x & _MASK64)


def _join(hi, lo) -> int:
    return (int(hi) << 64) | int(lo)


def state_of(bg: np.random.BitGenerator | np.random.Generator) -> tuple[np.ndarray, bool]:
    """A numpy PCG64 or PCG64DXSM bit generator's state: (``(4,)`` uint64 state, ``dxsm``)."""
    if isinstance(bg, np.random.Generator):
        bg = bg.bit_generator
    dxsm = _is_dxsm(bg)
    st = bg.state["state"]
    s = np.empty(4, dtype=np.uint64)
    s[0], s[1] = _split(st["state"])
    s[2], s[3] = _split(st["inc"])
    return s, dxsm


def set_state(bg: np.random.BitGenerator | np.random.Generator, s: np.ndarray) -> None:
    """Put state ``s`` into a numpy PCG64 or PCG64DXSM bit generator (clearing its 32-bit
    buffer, as numpy's ``advance`` does)."""
    if isinstance(bg, np.random.Generator):
        bg = bg.bit_generator
    _is_dxsm(bg)
    bg.state = {"bit_generator": type(bg).__name__,
                "state": {"state": _join(s[0], s[1]), "inc": _join(s[2], s[3])},
                "has_uint32": 0, "uinteger": 0}


def jump_coeffs(delta: int, s: np.ndarray, dxsm: bool = False) -> np.ndarray:
    """``(4,)`` uint64 ``[A_hi, A_lo, C_hi, C_lo]``: advancing by ``delta`` (mod 2**128) maps a
    state ``x`` with the increment of ``s`` to ``A x + C`` (mod 2**128)."""
    d_hi, d_lo = _split(int(delta))
    m = CHEAP_MULT if dxsm else PCG64_MULT
    return np.array(_coeffs(d_hi, d_lo, np.uint64(m >> 64), np.uint64(m & _MASK64),
                            np.uint64(s[2]), np.uint64(s[3])), dtype=np.uint64)


def advance(s: np.ndarray, delta: int, dxsm: bool = False) -> np.ndarray:
    """The state ``delta`` draws after ``s`` (numpy's ``advance``; ``delta`` mod 2**128, so a
    negative ``delta`` steps back). Returns a new array."""
    c = jump_coeffs(delta, s, dxsm)
    out = s.copy()
    out[0], out[1] = _muladd128(np.uint64(s[0]), np.uint64(s[1]), c[0], c[1], c[2], c[3])
    return out


def jumped(s: np.ndarray, jumps: int = 1, dxsm: bool = False) -> np.ndarray:
    """The state of numpy's ``bit_generator.jumped(jumps)``."""
    return advance(s, int(jumps) * JUMP_STEP, dxsm)


def random_raw(s: np.ndarray, n: int, dxsm: bool = False) -> np.ndarray:
    """``n`` draws of numpy's ``random_raw`` from state ``s``, which is advanced in place."""
    out = np.empty(int(n), dtype=np.uint64)
    _fill_raw(s, out, dxsm)
    return out


def random(s: np.ndarray, n: int, dxsm: bool = False) -> np.ndarray:
    """``n`` uniforms on [0, 1) as numpy's ``Generator.random`` draws them (``next_double``:
    the top 53 bits of a draw over 2**53); ``s`` is advanced in place."""
    out = np.empty(int(n), dtype=np.float64)
    _fill_double(s, out, dxsm)
    return out


# ---------------------------------------------------------------------------------------------
# The founder allele stream
# ---------------------------------------------------------------------------------------------

@njit(cache=True)
def _block_states(s, widths, rows, dxsm, out):
    m_hi, m_lo = _mult(dxsm)
    sh, sl, ih, il = s[0], s[1], s[2], s[3]
    last_d = np.int64(-1)
    ah = al = ch = cl = np.uint64(0)
    out[0, 0], out[0, 1] = sh, sl
    for i in range(widths.shape[0]):
        d = (rows * widths[i] + 1) >> 1
        if d != last_d:
            ah, al, ch, cl = _coeffs(np.uint64(0), np.uint64(d), m_hi, m_lo, ih, il)
            last_d = d
        sh, sl = _muladd128(sh, sl, ah, al, ch, cl)
        out[i + 1, 0], out[i + 1, 1] = sh, sl
    for i in range(out.shape[0]):
        out[i, 2], out[i, 3] = ih, il


def block_states(s: np.ndarray, widths, rows: int, dxsm: bool = False) -> np.ndarray:
    """Start states of consecutive stream blocks: ``(B + 1, 4)`` uint64.

    Row ``i`` is the state at the start of block ``i`` when block 0 starts at ``s`` and block
    ``i`` takes ``ceil(rows * widths[i] / 2)`` draws; row ``B`` is the state after the last
    block (where the full draw leaves the generator). In the founder stream ``rows * w`` is
    even for every block (the row count is twice the founder count).
    """
    widths = np.ascontiguousarray(widths, dtype=np.int64)
    out = np.empty((widths.shape[0] + 1, 4), dtype=np.uint64)
    _block_states(np.asarray(s, dtype=np.uint64), widths, np.int64(rows), dxsm, out)
    return out


@njit(cache=True)
def _row_coeffs(rows, ws, ih, il, dxsm, out):
    m_hi, m_lo = _mult(dxsm)
    for c in range(ws.shape[0]):
        for k in range(rows.shape[0]):
            d = (rows[k] * ws[c]) >> 1
            out[c, k, 0], out[c, k, 1], out[c, k, 2], out[c, k, 3] = _coeffs(
                np.uint64(0), np.uint64(d), m_hi, m_lo, ih, il)


@njit(cache=True, inline="always")
def _piece(sh, sl, ih, il, r, w, a, t, thr, full, out, k, col, dxsm):
    """Alleles of row ``r`` in a block of ``w`` sites from ``a``, starting at the row's state
    ``(sh, sl)``, into ``out[k, col:col + w]``."""
    j = 0
    if (r * w) & 1:                              # the row starts on the high half of a draw
        x, sh, sl = _next(sh, sl, ih, il, dxsm)
        out[k, col] = np.uint8(np.uint32(x >> np.uint64(32)) < thr[t, a]) | full[t, a]
        j = 1
    while j < w:
        x, sh, sl = _next(sh, sl, ih, il, dxsm)
        lo = np.uint32(x & np.uint64(0xFFFFFFFF))
        out[k, col + j] = np.uint8(lo < thr[t, a + j]) | full[t, a + j]
        if j + 1 < w:
            hi = np.uint32(x >> np.uint64(32))
            out[k, col + j + 1] = np.uint8(hi < thr[t, a + j + 1]) | full[t, a + j + 1]
        j += 2


@njit(cache=True, parallel=True)
def _draw_pieces(states, starts, widths, rows, blocks, wclass, coef, row_thr, thr, full, dxsm,
                 out):
    ih, il = states[0, 2], states[0, 3]
    for k in prange(rows.shape[0]):
        r = rows[k]
        t = row_thr[r]
        col = 0
        for b in range(blocks.shape[0]):
            i = blocks[b]
            w = widths[i]
            c = coef[wclass[b], k]
            sh, sl = _muladd128(states[i, 0], states[i, 1], c[0], c[1], c[2], c[3])
            _piece(sh, sl, ih, il, r, w, starts[i], t, thr, full, out, k, col, dxsm)
            col += w


def draw_pieces(states: np.ndarray, starts, widths, rows, blocks, row_thr, thr, full,
                dxsm: bool = False) -> np.ndarray:
    """Founder alleles of haplotypes ``rows`` in stream blocks ``blocks``, drawn on demand.

    Parameters
    ----------
    states : (B, 4) or (B + 1, 4) uint64
        Start state of every stream block (`block_states`).
    starts, widths : (B,) int
        First site and width of every stream block.
    rows : (R,) int
        Haplotype rows to draw.
    blocks : (S,) int
        Stream blocks to draw, in the order their columns appear in the result.
    row_thr : (K,) int
        Row of ``thr`` and ``full`` used by each haplotype row.
    thr : (T, M) uint32
        Allele 1 is drawn when the uniform is below ``thr`` (`founders.base._thresholds`) ...
    full : (T, M) uint8
        ... or when ``full`` is 1 (frequency 1).

    Returns
    -------
    (R, sum of widths[blocks]) uint8
        The alleles, block after block: exactly ``alleles[rows][:, a_i:a_i + w_i]`` of the full
        draw, concatenated over ``blocks``.
    """
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    widths = np.ascontiguousarray(widths, dtype=np.int64)
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    blocks = np.ascontiguousarray(blocks, dtype=np.int64)
    ws, wclass = np.unique(widths[blocks], return_inverse=True)
    coef = np.empty((ws.shape[0], rows.shape[0], 4), dtype=np.uint64)
    _row_coeffs(rows, ws.astype(np.int64), states[0, 2], states[0, 3], dxsm, coef)
    out = np.empty((rows.shape[0], int(widths[blocks].sum())), dtype=np.uint8)
    _draw_pieces(np.ascontiguousarray(states, dtype=np.uint64), starts, widths, rows, blocks,
                 wclass.astype(np.int64).ravel(), coef,
                 np.ascontiguousarray(row_thr, dtype=np.int64),
                 np.ascontiguousarray(thr, dtype=np.uint32),
                 np.ascontiguousarray(full, dtype=np.uint8), dxsm, out)
    return out


_RADIX = 1024


@njit(cache=True)
def _radix_tables(ws, ih, il, dxsm, lo_tab, hi_tab):
    """Jump coefficients by ``j * w / 2`` (``lo_tab[c, j]``, ``j < _RADIX``) and by
    ``q * _RADIX * w / 2`` (``hi_tab[c, q]``) for each even width ``w = ws[c]``."""
    m_hi, m_lo = _mult(dxsm)
    for c in range(ws.shape[0]):
        h = ws[c] >> 1
        for j in range(lo_tab.shape[1]):
            lo_tab[c, j, 0], lo_tab[c, j, 1], lo_tab[c, j, 2], lo_tab[c, j, 3] = _coeffs(
                np.uint64(0), np.uint64(j * h), m_hi, m_lo, ih, il)
        for q in range(hi_tab.shape[1]):
            hi_tab[c, q, 0], hi_tab[c, q, 1], hi_tab[c, q, 2], hi_tab[c, q, 3] = _coeffs(
                np.uint64(0), np.uint64(q * _RADIX * h), m_hi, m_lo, ih, il)


@njit(cache=True, parallel=True)
def _draw_scattered(states, starts, widths, rows, blocks, wclass, lo_tab, hi_tab, row_thr, thr,
                    full, dxsm, out):
    ih, il = states[0, 2], states[0, 3]
    m_hi, m_lo = _mult(dxsm)
    for k in prange(rows.shape[0]):
        r = rows[k]
        i = blocks[k]
        w = widths[i]
        sh, sl = states[i, 0], states[i, 1]
        c = wclass[k]
        if c >= 0:                               # even width: two table jumps
            e = lo_tab[c, r % _RADIX]
            sh, sl = _muladd128(sh, sl, e[0], e[1], e[2], e[3])
            e = hi_tab[c, r // _RADIX]
            sh, sl = _muladd128(sh, sl, e[0], e[1], e[2], e[3])
        else:                                    # odd width (a partial last block): direct
            ah, al, ch, cl = _coeffs(np.uint64(0), np.uint64((r * w) >> 1), m_hi, m_lo, ih, il)
            sh, sl = _muladd128(sh, sl, ah, al, ch, cl)
        _piece(sh, sl, ih, il, r, w, starts[i], row_thr[r], thr, full, out, k, 0, dxsm)


def draw_scattered(states: np.ndarray, starts, widths, rows, blocks, row_thr, thr, full,
                   dxsm: bool = False) -> np.ndarray:
    """Founder alleles of single (haplotype, stream block) pieces, drawn on demand.

    Piece ``k`` is haplotype ``rows[k]`` in stream block ``blocks[k]``; other arguments as in
    `draw_pieces`. Each piece costs two table jumps (coefficients by ``j * w / 2`` for ``j <
    1024`` and by multiples of ``1024 * w / 2``, computed once per call) and its ``w / 2``
    draws, so pieces need not share rows or blocks.

    Returns
    -------
    (P, max width) uint8
        Row ``k`` holds the alleles of piece ``k`` in its first ``widths[blocks[k]]`` columns
        (the rest are 0).
    """
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    widths = np.ascontiguousarray(widths, dtype=np.int64)
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    blocks = np.ascontiguousarray(blocks, dtype=np.int64)
    if rows.shape != blocks.shape:
        raise ValueError("rows and blocks must have the same length")
    pw = widths[blocks]
    even = np.unique(pw[pw % 2 == 0])
    wclass = np.full(rows.shape[0], -1, dtype=np.int64)
    m = pw % 2 == 0
    wclass[m] = np.searchsorted(even, pw[m])
    n_rows = int(rows.max()) + 1 if rows.size else 1
    lo_tab = np.empty((even.shape[0], _RADIX, 4), dtype=np.uint64)
    hi_tab = np.empty((even.shape[0], (n_rows + _RADIX - 1) // _RADIX, 4), dtype=np.uint64)
    _radix_tables(even.astype(np.int64), states[0, 2], states[0, 3], dxsm, lo_tab, hi_tab)
    out = np.zeros((rows.shape[0], int(pw.max()) if pw.size else 0), dtype=np.uint8)
    _draw_scattered(np.ascontiguousarray(states, dtype=np.uint64), starts, widths, rows, blocks,
                    wclass, lo_tab, hi_tab, np.ascontiguousarray(row_thr, dtype=np.int64),
                    np.ascontiguousarray(thr, dtype=np.uint32),
                    np.ascontiguousarray(full, dtype=np.uint8), dxsm, out)
    return out


@dataclass
class FounderStream:
    """Everything needed to draw any piece of a frequency model's founder alleles.

    ``states[i]`` is the allele stream's state at the start of stream block ``i`` (sites
    ``starts[i]:starts[i] + widths[i]``) and ``states[-1]`` its state after the full draw;
    haplotype row ``r`` uses row ``row_thr[r]`` of ``thr`` and ``full`` (leaf rows share their
    leaf's; each admixed row has its own). See `draw_pieces`.
    """

    states: np.ndarray
    starts: np.ndarray
    widths: np.ndarray
    row_thr: np.ndarray
    thr: np.ndarray
    full: np.ndarray
    dxsm: bool
    root_freq: np.ndarray | None = None     # (M,) root frequencies of the model (``p0``)

    @property
    def n_haplotypes(self) -> int:
        return int(self.row_thr.shape[0])

    @property
    def n_sites(self) -> int:
        return int(self.starts[-1] + self.widths[-1])

    def pieces(self, rows, blocks) -> np.ndarray:
        """Alleles of haplotypes ``rows`` in stream blocks ``blocks`` (see `draw_pieces`)."""
        return draw_pieces(self.states, self.starts, self.widths, rows, blocks, self.row_thr,
                           self.thr, self.full, self.dxsm)

    def scattered(self, rows, blocks) -> np.ndarray:
        """Alleles of the single pieces ``(rows[k], blocks[k])`` (see `draw_scattered`)."""
        return draw_scattered(self.states, self.starts, self.widths, rows, blocks, self.row_thr,
                              self.thr, self.full, self.dxsm)


def founder_stream(spec, n_sites: int, rng: np.random.Generator) -> FounderStream:
    """The layout pass for a frequency-model founder spec (`founders.base._FrequencyModel`).

    Takes ``rng`` in the state ``spec.generate`` would get it, spawns the same substreams,
    draws the layout and the leaf frequencies, and jumps over every stream block of the allele
    stream (no allele is drawn). ``rng``'s allele substream must be PCG64 or PCG64DXSM, as for
    a default ``Generator``.
    """
    r_layout, r_freq, r_alleles = rng.spawn(3)
    return _stream_from(spec, n_sites, spec._layout(r_layout), r_freq, r_alleles)


def _stream_from(spec, n_sites: int, layout, r_freq: np.random.Generator,
                 r_alleles: np.random.Generator) -> FounderStream:
    """`founder_stream` from the layout and the frequency and allele substreams."""
    from .base import _block_width, _freq_blocks, _thresholds

    rows = 2 * layout.n
    w = _block_width(rows)
    groups, adm = layout.hap_groups(), layout.hap_ancestry()
    roots: list[np.ndarray] = []
    blocks = list(_freq_blocks(spec._leaf_freq(int(n_sites), r_freq, roots), w))
    starts = np.array([a for a, _ in blocks], dtype=np.int64)
    widths = np.array([q.shape[1] for _, q in blocks], dtype=np.int64)
    s0, dxsm = state_of(r_alleles)
    states = block_states(s0, widths, rows, dxsm)

    n_leaves = layout.n_leaves
    n_leaf_rows = rows if adm is None else adm[0]
    n_thr = n_leaves + (rows - n_leaf_rows)
    p_all = np.concatenate([q for _, q in blocks], axis=1)
    thr = np.empty((n_thr, int(n_sites)), dtype=np.uint32)
    full = np.empty((n_thr, int(n_sites)), dtype=np.uint8)
    thr[:n_leaves] = _thresholds(p_all)
    full[:n_leaves] = p_all >= 1.0
    row_thr = np.empty(rows, dtype=np.int64)
    for r0, r1, leaf in groups:
        row_thr[r0:r1] = leaf
    if adm is not None:
        row_thr[n_leaf_rows:] = n_leaves + np.arange(rows - n_leaf_rows)
        for a, q in blocks:                     # mixtures per block, exactly as the full draw
            pi = np.clip(adm[1] @ q, 0.0, 1.0)
            thr[n_leaves:, a:a + q.shape[1]] = _thresholds(pi)
            full[n_leaves:, a:a + q.shape[1]] = pi >= 1.0
    return FounderStream(states, starts, widths, row_thr, thr, full, dxsm,
                         np.clip(np.concatenate(roots).astype(np.float64), 0.0, 1.0))
