"""Population structure after the founders: demes, migration between them, and their positions.

A :class:`Structure` says how many offspring each deme produces per generation (so the population
size is constant, deme by deme) and how adults move between their birth deme and the deme they
mate in. Each generation (design section 6.2):

1. every adult draws a **mating deme** from its birth deme's row of ``migration``
   (:meth:`Structure.migrate`, one categorical draw per adult from the stream
   ``("migration", g)``);
2. mating happens within mating demes (:mod:`popstatgensim.mating`);
3. a child's ``deme`` is the deme its parents mated in, and deme ``k`` produces exactly
   ``sizes[k]`` offspring (``births="fixed"``, the default), or its share of the generation's
   ``sum(sizes)`` offspring in proportion to the adults mating there (``births="adults"``:
   `Structure.births_for`), so a deme that gains adults by migration has more children and the
   children per adult do not vary between demes; or as many as its unions draw
   (``births="unions"``): adults pair within their mating deme, those left single there (the
   sexes are unbalanced by chance in a small deme) pair among themselves across all demes, and
   the generation's ``sum(sizes)`` offspring are allocated over all unions at once, as in one
   population, each child born in its parents' deme (`Mating.pair`).

   With fixed births, or births following the adults, small demes enlarge sibships: a few
   percent of adults find no partner in their deme, and the fixed births crowd into the unions
   that do form (on the version-3 UK Biobank-like map, cells of about 700 adults gave 2.39-2.41
   full siblings per person against 2.32 in one population; ``"unions"`` gives 2.32).

**Families that move between births.** With ``family_moves`` (a `Dispersal`), a union's
children are not all born in the deme its parents mated in: the first child is, and between
one birth and the next the family moves by the kernel (it stays with probability
``family_moves.stay``), so later children are born where the family then lives
(`Structure.move_families`). Twins are born together. The parents' home (``"home_deme"``)
becomes the deme of their last child's birth. Children are taken in their order within the
union, which is not tied to their birth years (drawn afterwards); no statistic of a pair
depends on which sibling came first. The births per deme then no longer equal ``sizes`` in the
children's birth demes (the adults' mating demes still produce them).

Merging, splitting and admixing populations are changes of ``sizes`` and ``migration`` between
runs; a structure is a spec, so it can be replaced at any time.

**Later moves.** With ``later_move`` (a `LaterMove`), people also move after their children are
born: each person moves with probability ``prob``, a distance drawn from an exponential
distribution with mean ``mean``, in a uniform direction, from where it lives as an adult
(``"home"``). The genealogy is unchanged, but relatives are spread apart by the time they are
recruited: `Population.positions` with ``at="residence"`` gives these positions. The draws are a
function of the population's seed and the person's global index only, so they are a fixed
property of the population's people: every design drawn from one population sees the same
residences. The structure in force (the latest) says whether and how people move.

**A map with dispersal by distance.** `Structure.map` lays demes out as square cells of a grid
with positions in kilometers and replaces the migration matrix with a `Dispersal` kernel: an adult
stays in its birth deme, moves locally with a chance that falls exponentially with distance, or
moves anywhere on the map. The matrix is computed from the kernel when first needed (it is not
part of the spec, which stays small at thousands of demes). Under a structure with a kernel the
population records each adult's mating deme as the individual attribute ``"home_deme"``: where
the adult lives, which recruitment by distance reads (`Population.positions`).

**Group tables.** ``groups`` carries group-level variables of the population, by grouping
(``community`` or ``deme``, or an integer-coded attribute) -> variable -> level -> value, e.g. a
community's cohesion. An ascertainment design reads them as ``<grouping>.<variable>`` when its own
``groups`` does not define the variable, so a quantity that also shapes the population is written
once (`cohort.ascertainment`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from typing import Literal

from ..core.spec import Spec, field

__all__ = ["Structure", "Dispersal", "LaterMove", "HOME_DEME_ATTR"]

#: Individual attribute: the deme an adult mated in (where it lives), recorded under a structure
#: with a `Dispersal` kernel; -1 for people who never mated (the latest generation).
HOME_DEME_ATTR = "home_deme"


class Dispersal(Spec):
    """Where an adult lives relative to its birth deme, by distance on the map.

    An adult stays in its birth deme with probability ``stay``; moves locally with probability
    ``1 - stay - long``, to another deme ``l`` with chance proportional to ``exp(-d / scale)``
    (``d`` the distance between the demes' positions); and moves anywhere with probability
    ``long``, to deme ``l`` with chance proportional to its size (a move that can land at home).

    A local move never lands in a deme of size 0 (nobody is born there, so an adult moving in
    could only stay childless); a long move already goes by size.

    With ``balance=True`` local moves go by distance and by the size of the destination, scaled
    so that every deme keeps its people: the local part of the matrix is
    ``a_k a_l w_l exp(-d_kl / scale)`` (``w`` the sizes), with the factors ``a`` chosen
    (symmetric Sinkhorn scaling) so each row's local moves add up to ``1 - stay - long``. Then
    ``w_k M_kl = w_l M_lk``: as many people move from ``k`` to ``l`` as from ``l`` to ``k``, and
    deme sizes are kept in expectation however uneven they are (a map with a real population
    density). Without it (the default) a large deme sends more local movers to a small
    neighbor than it receives from it.

    Parameters
    ----------
    stay, long : float
        Probabilities, with ``stay + long <= 1``.
    scale : float
        Length scale of local moves, in the units of the structure's coordinates (> 0).
    balance : bool
        Local moves weighted by destination size and balanced (above).
    """

    stay: float = 0.5
    scale: float = 10.0
    long: float = 0.1
    balance: bool = False

    def validate(self):
        if not (0.0 <= self.stay <= 1.0 and 0.0 <= self.long <= 1.0
                and self.stay + self.long <= 1.0 + 1e-12):
            raise ValueError(f"stay and long must be probabilities with stay + long <= 1, got "
                             f"{self.stay}, {self.long}")
        if not (np.isfinite(self.scale) and self.scale > 0):
            raise ValueError(f"scale must be > 0, got {self.scale}")

    def matrix(self, coords: np.ndarray, sizes) -> np.ndarray:
        """(D, D) migration matrix on demes at ``coords`` with ``sizes``."""
        xy = np.asarray(coords, dtype=np.float64)
        D = xy.shape[0]
        w = np.asarray(sizes, dtype=np.float64)
        M = np.zeros((D, D))
        if w.sum() > 0:
            M += self.long * (w / w.sum())[None, :]
        local = 1.0 - self.stay - self.long
        live = w > 0 if w.sum() > 0 else np.ones(D, bool)
        if D > 1 and local > 0 and live.sum() > 1:
            K = np.empty((D, D))
            for a in range(0, D, 512):
                d = np.sqrt(((xy[a:a + 512, None, :] - xy[None, :, :]) ** 2).sum(-1))
                K[a:a + 512] = np.exp(-d / self.scale)
            K[np.arange(D), np.arange(D)] = 0.0
            K[:, ~live] = 0.0                 # no local move into a deme of size 0
            if self.balance:
                M += local * _balanced_local(K, np.where(live, w, 0.0))
            else:
                rs = K.sum(axis=1, keepdims=True)
                M += local * np.divide(K, rs, out=np.zeros_like(K), where=rs > 0)
                M[np.arange(D), np.arange(D)] += local * (rs[:, 0] <= 0)
        else:
            M[np.arange(D), np.arange(D)] += local
        M[np.arange(D), np.arange(D)] += self.stay
        if w.sum() <= 0:
            M[np.arange(D), np.arange(D)] += self.long
        return M


def _balanced_local(K: np.ndarray, w: np.ndarray, iters: int = 2000,
                    tol: float = 1e-12) -> np.ndarray:
    """Row-stochastic (D, D) matrix ``P_kl = a_k a_l w_l K_kl`` (rows of demes with ``w_k > 0``
    sum to 1; ``w_k P_kl`` symmetric), by damped symmetric Sinkhorn steps; rows of empty demes
    (and of demes with no neighbor) stay home."""
    D = K.shape[0]
    live = w > 0
    G = K * w[None, :]
    a = np.where(live, 1.0, 0.0)
    for _ in range(iters):
        r = a * (G @ a)
        ok = live & (r > 0)
        if np.max(np.abs(r[ok] - 1.0), initial=0.0) < tol:
            break
        a[ok] = a[ok] / np.sqrt(r[ok])
    P = a[:, None] * G * a[None, :]
    rs = P.sum(axis=1)
    stuck = rs <= 0
    P[stuck] = 0.0
    P[np.flatnonzero(stuck), np.flatnonzero(stuck)] = 1.0
    P[~stuck] /= rs[~stuck, None]       # remove the last rounding of the iteration
    return P


class LaterMove(Spec):
    """A move after the children are born (module notes): with probability ``prob``, a distance
    drawn from an exponential distribution with mean ``mean`` (in the units of the structure's
    coordinates), in a uniform direction."""

    prob: float
    mean: float

    def validate(self):
        if not 0.0 <= self.prob <= 1.0:
            raise ValueError(f"prob must be a probability, got {self.prob}")
        if not (np.isfinite(self.mean) and self.mean > 0):
            raise ValueError(f"mean must be > 0, got {self.mean}")

    def apply(self, xy: np.ndarray, idx: np.ndarray, seed: int) -> np.ndarray:
        """The positions ``xy`` of the people ``idx`` (global indices) after their later moves,
        keyed by ``seed`` and the indices only."""
        from ..cohort.ascertainment import _keyed_uniform, _root

        xy = np.array(xy, dtype=np.float64)
        if not self.prob or not len(idx):
            return xy
        ids = np.column_stack([np.asarray(idx, dtype=np.int64),
                               np.zeros((len(idx), 2), dtype=np.int64)])
        u = [_keyed_uniform(_root(int(seed), "later_move", str(j)), ids) for j in range(3)]
        go = u[0] < self.prob
        r = -self.mean * np.log(u[1][go])
        th = 2.0 * np.pi * u[2][go]
        xy[go, 0] += r * np.cos(th)
        xy[go, 1] += r * np.sin(th)
        return xy


class Structure(Spec):
    """Demes with migration.

    Parameters
    ----------
    sizes : tuple of int
        Offspring per deme per generation, ``(D,)``. Each must be >= 0 and their sum > 0. A deme
        of size 0 produces no offspring (its adults still mate; their unions are childless).
    migration : (D, D) float64 array or None
        ``migration[k, l]`` is the probability that an adult born in deme ``k`` mates in deme
        ``l``; rows sum to 1. None means no migration (the identity).
    coords : (D, 2) float64 array or None
        Deme positions, for ``Field`` components, plots and a `Dispersal` kernel.
    names : tuple of str or None
        Deme names (unique). None means no names are given (`deme_names` then reports
        ``"deme0", "deme1", ...``). The presets name their demes as the founder generators do:
        ``"deme<k>"`` (`panmictic`, `islands`) and ``"x<ix>y<iy>"`` (`grid`), so founder deme ``k``
        and structure deme ``k`` carry the same name; a `Population` refuses a structure whose
        names differ from the founders' (or the previous structure's) unless given a ``deme_map``.
    dispersal : Dispersal or None
        A kernel that makes the migration matrix from ``coords`` and ``sizes`` (instead of
        ``migration``, which must then be None). See the module notes.
    groups : dict, optional
        Group-level tables of the population (module notes): grouping -> variable -> level ->
        value.
    births : {"fixed", "adults", "unions"}
        How many offspring each deme produces. ``"fixed"`` (default): exactly ``sizes[k]``.
        ``"adults"``: the generation's total ``sum(sizes)`` is split over the demes in
        proportion to the number of adults mating in each (`births_for`), so births follow
        the adults that migration brings or takes away, and the population size stays constant.
        ``"unions"``: ``sum(sizes)`` is allocated over the unions of all demes at once, after
        the adults left single in their deme pair across demes (module notes); each deme has
        the children its unions draw.
    family_moves : Dispersal or None
        Moves of a family between the births of its children (module notes); None (default):
        every child is born in its parents' mating deme. Needs ``coords``.
    later_move : LaterMove or None
        Moves after the children are born (module notes); None (default): people live where
        they mated (``"home"``). Needs ``coords``.

    Examples
    --------
    >>> Structure.panmictic(1000)                      # one deme, no structure
    >>> Structure.islands(4, n=250, m=0.01)             # island model
    >>> Structure.grid(8, 8, n=100, m=0.05)             # stepping stone on an 8 x 8 grid
    >>> Structure.map(40, 60, n=250, cell=10.0, dispersal=Dispersal(stay=0.5, scale=8, long=0.15))
    """

    sizes: tuple[int, ...]
    migration: NDArray[np.float64] | None = None
    coords: NDArray[np.float64] | None = None
    names: tuple[str, ...] | None = None
    dispersal: Dispersal | None = None
    groups: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    births: Literal["fixed", "adults", "unions"] = "fixed"
    family_moves: Dispersal | None = None
    later_move: LaterMove | None = None

    @classmethod
    def from_dict(cls, data, *, _loc=None):
        if isinstance(data, dict) and isinstance(data.get("groups"), dict):
            data = {**data, "groups": {g: {v: {str(k): x for k, x in lv.items()}
                                           for v, lv in tab.items()}
                                       for g, tab in data["groups"].items()}}
        return super().from_dict(data, _loc=_loc)

    def _dump(self, loc: str) -> dict:
        out = super()._dump(loc)
        for k, empty in (("dispersal", None), ("groups", {}), ("births", "fixed"),
                         ("family_moves", None), ("later_move", None)):
            if out.get(k) == empty:       # a structure without them keeps the dict it had
                del out[k]
        return out

    def validate(self):
        D = len(self.sizes)
        if D == 0:
            raise ValueError("sizes must name at least one deme")
        if any(s < 0 for s in self.sizes) or sum(self.sizes) <= 0:
            raise ValueError(f"sizes must be >= 0 with a positive total, got {self.sizes}")
        if self.migration is not None:
            M = self.migration
            if M.shape != (D, D):
                raise ValueError(f"migration must have shape ({D}, {D}), got {M.shape}")
            if not np.all(np.isfinite(M)) or (M < 0).any():
                raise ValueError("migration probabilities must be finite and >= 0")
            if not np.allclose(M.sum(axis=1), 1.0, rtol=0, atol=1e-9):
                raise ValueError("every row of migration must sum to 1")
        if self.coords is not None:
            if self.coords.shape != (D, 2):
                raise ValueError(f"coords must have shape ({D}, 2), got {self.coords.shape}")
            if not np.all(np.isfinite(self.coords)):
                raise ValueError("coords must be finite")
        if self.names is not None:
            if len(self.names) != D:
                raise ValueError(f"names must have {D} entries, got {len(self.names)}")
            if len(set(self.names)) != D:
                raise ValueError("names must be unique")
        if self.births not in ("fixed", "adults", "unions"):
            raise ValueError(f"births must be 'fixed', 'adults' or 'unions', got {self.births!r}")
        if self.dispersal is not None:
            if self.migration is not None:
                raise ValueError("give migration or a dispersal kernel, not both")
            if self.coords is None:
                raise ValueError("a dispersal kernel needs coords")
        if self.family_moves is not None and self.coords is None:
            raise ValueError("family_moves needs coords")
        if self.later_move is not None and self.coords is None:
            raise ValueError("later_move needs coords")
        for g, tab in self.groups.items():
            for var, lv in tab.items():
                for k, v in lv.items():
                    float(k)
                    if not np.isfinite(float(v)):
                        raise ValueError(f"groups[{g!r}][{var!r}][{k!r}] must be finite")

    # --- constructors ------------------------------------------------------------------------

    @classmethod
    def panmictic(cls, n: int) -> "Structure":
        """One deme of ``n`` individuals, named ``"deme0"``: no structure."""
        return cls(sizes=(int(n),), names=("deme0",))

    @classmethod
    def islands(cls, k: int, n, m: float) -> "Structure":
        """Island model: ``k`` demes named ``"deme<i>"``, each adult mates outside its birth deme
        with probability ``m``.

        Migrants go to each of the other ``k - 1`` islands with probability ``m / (k - 1)``.

        Parameters
        ----------
        k : int
            Number of islands.
        n : int or sequence of int
            Offspring per island (one value for all, or one per island).
        m : float
            Migration probability per adult per generation, in [0, 1].
        """
        k = int(k)
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if not 0.0 <= m <= 1.0:
            raise ValueError(f"m must be in [0, 1], got {m}")
        sizes = _sizes(n, k)
        names = tuple(f"deme{i}" for i in range(k))
        if k == 1:
            return cls(sizes=sizes, migration=np.ones((1, 1)), names=names)
        M = np.full((k, k), m / (k - 1))
        np.fill_diagonal(M, 1.0 - m)
        return cls(sizes=sizes, migration=M, names=names)

    @classmethod
    def grid(cls, nx: int, ny: int, n, m: float) -> "Structure":
        """Stepping-stone model on an ``nx`` by ``ny`` grid with nearest-neighbor migration rate ``m``.

        Demes are numbered row-major, ``deme = iy * nx + ix``, with ``coords[deme] = (ix, iy)``
        and names ``"x<ix>y<iy>"`` (as `founders.Structured.grid`).
        An adult moves to each of its four nearest neighbors with probability ``m / 4``; at the
        edges a missing neighbor's share stays home (reflecting boundary). The matrix is then
        symmetric and doubly stochastic, so with equal deme sizes every deme expects as many
        immigrants as emigrants and the number of adults mating in each deme stays balanced in
        expectation.

        Parameters
        ----------
        nx, ny : int
            Grid dimensions.
        n : int or sequence of int
            Offspring per deme (one value for all, or one per deme in deme order).
        m : float
            Total emigration probability of an interior deme, in [0, 1].
        """
        nx, ny = int(nx), int(ny)
        if nx < 1 or ny < 1:
            raise ValueError(f"grid dimensions must be >= 1, got {nx} x {ny}")
        if not 0.0 <= m <= 1.0:
            raise ValueError(f"m must be in [0, 1], got {m}")
        D = nx * ny
        ix, iy = np.arange(D) % nx, np.arange(D) // nx
        M = np.zeros((D, D))
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            jx, jy = ix + dx, iy + dy
            ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
            M[np.flatnonzero(ok), (jy * nx + jx)[ok]] = m / 4.0
        M[np.arange(D), np.arange(D)] = 1.0 - M.sum(axis=1)
        coords = np.column_stack([ix, iy]).astype(np.float64)
        names = tuple(f"x{a}y{b}" for a, b in zip(ix.tolist(), iy.tolist()))
        return cls(sizes=_sizes(n, D), migration=M, coords=coords, names=names)

    @classmethod
    def map(cls, nx: int, ny: int, n, cell: float, dispersal: Dispersal,
            origin=(0.0, 0.0), groups=None,
            births: Literal["fixed", "adults", "unions"] = "fixed",
            family_moves: Dispersal | None = None, drop_empty: bool = False,
            later_move: LaterMove | None = None) -> "Structure":
        """Demes as the square cells of an ``nx`` by ``ny`` grid with side ``cell`` (kilometers,
        say), migration by a `Dispersal` kernel.

        Demes are numbered row-major (``deme = iy * nx + ix``) and named ``"x<ix>y<iy>"``, as
        `grid`; ``coords[deme]`` is the center of the cell, ``origin + cell * (ix + 1/2, iy +
        1/2)``.

        Parameters
        ----------
        nx, ny : int
            Grid dimensions.
        n : int or sequence of int
            Offspring per deme (one value for all, or one per deme), or, as a float, the
            total per generation spread as evenly as possible over the demes.
        cell : float
            Side of a cell.
        dispersal : Dispersal
        origin : (float, float)
            Corner of the map.
        groups : dict, optional
            Group-level tables (module notes).
        births : {"fixed", "adults", "unions"}
            Offspring per deme fixed at the sizes, following the adults, or drawn by the unions
            (class notes).
        family_moves : Dispersal, optional
            Moves of a family between births (module notes).
        drop_empty : bool
            Leave out the cells of size 0 (the sea, on a map with a real population density,
            `population.maps`): the demes are then the other cells, in row-major order, each
            keeping its name and position.
        later_move : LaterMove, optional
            Moves after the children are born (module notes).
        """
        nx, ny = int(nx), int(ny)
        if nx < 1 or ny < 1:
            raise ValueError(f"grid dimensions must be >= 1, got {nx} x {ny}")
        if not (np.isfinite(cell) and cell > 0):
            raise ValueError(f"cell must be > 0, got {cell}")
        D = nx * ny
        ix, iy = np.arange(D) % nx, np.arange(D) // nx
        coords = np.column_stack([origin[0] + cell * (ix + 0.5),
                                  origin[1] + cell * (iy + 0.5)]).astype(np.float64)
        if isinstance(n, float):
            total = int(round(n))
            base = total // D
            sizes = np.full(D, base, dtype=np.int64)
            sizes[:total - base * D] += 1
            n = sizes.tolist()
        names = tuple(f"x{a}y{b}" for a, b in zip(ix.tolist(), iy.tolist()))
        sizes = _sizes(n, D)
        if drop_empty:
            keep = np.flatnonzero(np.asarray(sizes) > 0)
            sizes = tuple(sizes[k] for k in keep)
            coords, names = coords[keep], tuple(names[k] for k in keep)
        return cls(sizes=sizes, coords=coords, names=names, dispersal=dispersal,
                   groups=dict(groups or {}), births=births, family_moves=family_moves,
                   later_move=later_move)

    # --- derived -----------------------------------------------------------------------------

    @property
    def n_demes(self) -> int:
        return len(self.sizes)

    @property
    def n(self) -> int:
        """Total offspring per generation."""
        return int(sum(self.sizes))

    @property
    def deme_names(self) -> tuple[str, ...]:
        return self.names if self.names is not None else tuple(f"deme{k}" for k in range(self.n_demes))

    def births_for(self, mating_deme) -> np.ndarray:
        """(D,) int64 offspring each deme produces this generation, given each adult's mating
        deme: ``sizes`` under ``births="fixed"`` (and ``"unions"``, where only their total is
        used); under ``"adults"``, ``sum(sizes)`` split in proportion to the adults mating in
        each deme, rounded by largest remainder (ties to the lower deme index), so the total
        is exact and the split deterministic."""
        sizes = np.asarray(self.sizes, dtype=np.int64)
        if self.births in ("fixed", "unions"):
            return sizes
        a = np.bincount(np.asarray(mating_deme, dtype=np.int64),
                        minlength=self.n_demes).astype(np.float64)
        total = int(sizes.sum())
        if a.sum() <= 0:
            return sizes
        exact = total * a / a.sum()
        out = np.floor(exact).astype(np.int64)
        short = total - int(out.sum())
        if short > 0:
            order = np.lexsort((np.arange(a.size), -(exact - out)))
            out[order[:short]] += 1
        return out

    def migration_matrix(self) -> np.ndarray:
        """(D, D) float64 migration matrix (from the `Dispersal` kernel when there is one; the
        identity when there is neither)."""
        if self.dispersal is not None:
            return np.array(self._kernel_matrix())
        if self.migration is None:
            return np.eye(self.n_demes)
        return np.array(self.migration)

    def _kernel_matrix(self) -> np.ndarray:
        M = self.__dict__.get("_kernel_cache")
        if M is None:
            M = self.dispersal.matrix(self.coords, self.sizes)
            object.__setattr__(self, "_kernel_cache", M)
        return M

    def _migration_cum(self) -> np.ndarray:
        C = self.__dict__.get("_migration_cum_cache")
        if C is None:
            M = self._kernel_matrix() if self.dispersal is not None else self.migration
            C = np.cumsum(M, axis=1)
            C[:, -1] = np.inf  # rows sum to 1 up to rounding; never fall off the end
            C = np.ascontiguousarray(C, dtype=np.float64)
            object.__setattr__(self, "_migration_cum_cache", C)
        return C

    def _family_cum(self) -> np.ndarray:
        C = self.__dict__.get("_family_cum_cache")
        if C is None:
            C = np.cumsum(self._family_matrix(), axis=1)
            C[:, -1] = np.inf
            C = np.ascontiguousarray(C, dtype=np.float64)
            object.__setattr__(self, "_family_cum_cache", C)
        return C

    def move_families(self, union, deme, co_twin, rng: np.random.Generator):
        """Birth demes of a generation's children when families move between births.

        Parameters
        ----------
        union : (n,) int
            Each child's union (any labels; children of one union are taken in their order in
            the arrays).
        deme : (n,) int
            Each child's union deme (where its parents mated).
        co_twin : (n,) int or None
            Position of each child's co-twin (-1 for none); a twin born after its co-twin is
            born in the same deme, with no move between.
        rng : numpy.random.Generator
            Normally ``streams.get("family_moves", g)``. One uniform is drawn per child, in
            order.

        Returns
        -------
        (n,) int32
            Birth deme of each child. Unchanged when ``family_moves`` is None.
        """
        from . import _structure_kernels as _sk

        deme = np.ascontiguousarray(deme, dtype=np.int32)
        if self.family_moves is None or deme.size == 0:
            return deme.copy()
        union = np.asarray(union, dtype=np.int64)
        u = rng.random(deme.size)
        order = np.ascontiguousarray(np.argsort(union, kind="stable"), dtype=np.int64)
        su = union[order]
        cuts = np.flatnonzero(su[1:] != su[:-1]) + 1
        starts = np.empty(cuts.size + 2, dtype=np.int64)
        starts[0] = 0
        starts[1:-1] = cuts
        starts[-1] = su.size
        cum = self._family_cum()
        has_twins = co_twin is not None
        if has_twins:
            co = np.ascontiguousarray(co_twin, dtype=np.int64)
            start = starts[:-1]
            rank = np.arange(su.size) - np.repeat(start, np.diff(starts))
            pos_rank = np.empty_like(rank)
            pos_rank[order] = rank
            twin_follow = (co >= 0) & (pos_rank > np.where(co >= 0, pos_rank[np.maximum(co, 0)],
                                                           np.iinfo(np.int64).max))
            same_union = (not twin_follow.any()
                          or bool(np.all(union[co[twin_follow]] == union[twin_follow])))
        else:
            co = np.zeros(0, dtype=np.int64)
            twin_follow = np.zeros(0, dtype=np.bool_)
            same_union = True
        if same_union:
            out = np.empty(deme.size, dtype=np.int32)
            _sk.move_families_by_union(cum, order, starts, deme, u, has_twins, twin_follow, co, out)
            return out
        # Fallback when a synthetic co_twin links across unions
        out = deme.copy()
        for r in range(1, int(rank.max()) + 1 if rank.size else 0):
            idx_r = np.flatnonzero(rank == r)
            cur = order[idx_r]
            prev = order[idx_r - 1]
            src = out[prev]
            new = src.copy()
            mv = ~twin_follow[cur]
            if (~mv).any():
                new[~mv] = out[co[cur[~mv]]]
            _sk.move_families_step(cum, src, u, cur, mv, new)
            out[cur] = new
        return out

    def _family_matrix(self) -> np.ndarray:
        M = self.__dict__.get("_family_cache")
        if M is None:
            M = self.family_moves.matrix(self.coords, self.sizes)
            object.__setattr__(self, "_family_cache", M)
        return M

    def migrate(self, birth_deme, rng: np.random.Generator) -> np.ndarray:
        """Draw each adult's mating deme from its birth deme's migration row.

        Parameters
        ----------
        birth_deme : (n,) int
            Birth deme of each adult, in ``0..D-1``.
        rng : numpy.random.Generator
            Normally ``streams.get("migration", g)``. Exactly one uniform is drawn per adult, in
            order, so the result for one adult does not depend on the demes of the others.

        Returns
        -------
        (n,) int32
            Mating deme of each adult.
        """
        from . import _structure_kernels as _sk

        birth = np.asarray(birth_deme)
        if birth.ndim != 1 or (birth.size and birth.dtype.kind not in "iu"):
            raise ValueError("birth_deme must be a 1-d integer array")
        D = self.n_demes
        if birth.size and (birth.min() < 0 or birth.max() >= D):
            raise ValueError(f"birth_deme values must be in 0..{D - 1} for this structure")
        u = rng.random(birth.size)
        if self.migration is None and self.dispersal is None:
            return birth.astype(np.int32)
        if birth.size == 0:
            return np.zeros(0, dtype=np.int32)
        cum = self._migration_cum()
        out = np.empty(birth.size, np.int32)
        _sk.migrate_searchsorted(cum, np.ascontiguousarray(birth, dtype=np.int64), u, out)
        return out


def _sizes(n, D: int) -> tuple[int, ...]:
    if np.ndim(n) == 0:
        return (int(n),) * D
    s = tuple(int(x) for x in n)
    if len(s) != D:
        raise ValueError(f"expected {D} deme sizes, got {len(s)}")
    return s
