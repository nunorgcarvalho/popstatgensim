"""Family structure of a cohort as a biobank relatedness pipeline reports it, beside UK Biobank's.

`family_structure` tabulates a cohort the way UK Biobank's family structure is usually
summarized from KING (Bycroft et al. 2018's relatedness file, assembled into families by the
user's IRI pipeline): related pairs by class up to third degree (MZ, PO, FS, deg2, deg3),
full-sibling groups by size, and families (a full-sibling group, or a single offspring with a
genotyped parent) by number of genotyped parents and offspring. `UKB_FAMILY_COUNTS` holds UK
Biobank's aggregate counts, and `FamilyStructure.compare` puts the two side by side per 10,000
participants and at UK Biobank's size.

**Pair classes.** With ``classify="king"`` (the default when the population has a mosaic store)
the degree of a pair comes from its exact IBD: kinship ``IBD1/4 + IBD2/2`` (IBD fractions of
the genetic map) against KING's lower bounds 0.354 (MZ), 0.177 (first degree), 0.0884 (second)
and 0.0442 (third), and a first-degree pair is PO when it has almost no IBD0
(``IBD1 + IBD2 > 0.9``; KING uses IBS0). This is what KING's kinship estimates would be with no
estimation noise, so realized-kinship spread moves pairs across degrees as in the real file:
some first cousins fall below the third-degree bound and some fourth-degree pairs rise above
it. With ``classify="pedigree"`` the true pedigree degree is used (``pair_types``; complex
relationships by their pedigree kinship). Both are reported (``pairs`` and ``pairs_pedigree``)
when IBD is available, with the pedigree relationships behind each KING class in
``king_by_truth``. KING separates second from third degree poorly in real data, so compare
those classes pooled as well (``deg2+3``).

**Families.** Full-sibling groups are the connected sets of FS pairs (UK Biobank's assembly
also resolves the rare inconsistent groups, which do not arise from pedigree truth here).
A PO pair is oriented by the pedigree (the parent is the child's mother or father). A family
is a full-sibling group, or an offspring in no group with at least one genotyped parent; its
genotyped parents are the distinct parents of its members in the cohort. ``rdr_offspring`` is
the number of offspring in families (offspring whose mean parental genotype can be estimated
from a genotyped parent or a sibling, the RDR sample of the IRI notebook) and
``family_members`` the distinct offspring and parents.

Identical twins (`mating.Twins`) have one genome, so KING calls them MZ (kinship 1/2) and the
pedigree truth labels them MZ. Like UK Biobank's assembly, an MZ pair is not a full-sibling pair:
two twins without another sibling in the cohort form no full-sibling group. A population without
twins has no MZ pairs (UK Biobank: 179 pairs, 3.7 per 10,000).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["FamilyStructure", "family_structure", "UKB_FAMILY_COUNTS", "UKB_N", "KING_BOUNDS",
           "PAIR_CLASSES"]

#: UK Biobank participants the counts refer to: 488,377 genotyped minus 716 withdrawals (all
#: withdrawals counted, so a lower bound; ancestry not restricted).
UKB_N = 487_661

#: KING's lower kinship bounds of degrees 0 (MZ/duplicate) to 3.
KING_BOUNDS = (0.354, 0.177, 0.0884, 0.0442)

#: The pair classes, in the order the tables use.
PAIR_CLASSES = ("MZ", "PO", "FS", "deg2", "deg3")

#: UK Biobank's family structure, aggregate counts only: KING relatedness up to third degree
#: (Bycroft et al. 2018) after removing withdrawn participants, assembled into families by the
#: user's IRI pipeline (IRI notebook, 2026-01-06; thesisMgr notes/ukb_family_structure_counts.md).
UKB_FAMILY_COUNTS: dict = {
    "n": UKB_N,
    "pairs": {"MZ": 179, "PO": 6249, "FS": 22616, "deg2": 11081, "deg3": 66798},
    "related_individuals": 147_428,
    "fs_group_sizes": {2: 19010, 3: 1016, 4: 64, 5: 10, 6: 2},
    "families": {(0, 2): 18806, (0, 3): 1007, (0, 4): 64, (0, 5): 10, (0, 6): 2,
                 (1, 1): 3757, (1, 2): 168, (1, 3): 9, (2, 1): 988, (2, 2): 36},
    "rdr_offspring": 46_131,
    "family_members": 51_596,
}


@dataclass
class FamilyStructure:
    """A cohort's family structure (`family_structure`); counts, not rates.

    Attributes
    ----------
    n : int
        Cohort size.
    pairs : dict
        Pairs by class (`PAIR_CLASSES`), by the classification asked for.
    pairs_pedigree : dict
        Pairs by true pedigree class (same classes, from ``pair_types``).
    fs_group_sizes : dict
        Number of full-sibling groups by size.
    families : dict
        Number of families by ``(genotyped parents, offspring)``.
    related_individuals : int
        Members with at least one relative up to third degree (by ``pairs``' classification).
    rdr_offspring, family_members : int
        See the module notes.
    classify : str
        ``"king"`` or ``"pedigree"``.
    king_by_truth : dict
        For ``classify="king"``: ``{king class: {true label: pairs}}`` (true labels from
        ``pair_types``: ``PO``, ``FS``, ``HS``, ``GP``, ``AV``, ``1C``, ``deg4``, ...).
    extra : dict
        Anything else the caller records (design, seeds, sizes).
    pair_index, pair_class : ndarray
        The classified pairs ((m, 2) global indices, smaller first) and their classes (""
        for a pair outside `PAIR_CLASSES`), for statistics on pairs (not saved by `to_dict`).
    """

    n: int
    pairs: dict
    pairs_pedigree: dict
    fs_group_sizes: dict
    families: dict
    related_individuals: int
    rdr_offspring: int
    family_members: int
    classify: str = "pedigree"
    king_by_truth: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    pair_index: np.ndarray | None = field(default=None, repr=False, compare=False)
    pair_class: np.ndarray | None = field(default=None, repr=False, compare=False)

    # -- summaries ------------------------------------------------------------------------------

    def as_counts(self) -> dict:
        """The counts in the layout of `UKB_FAMILY_COUNTS` (plus ``deg2+3``)."""
        pairs = dict(self.pairs)
        pairs["deg2+3"] = pairs["deg2"] + pairs["deg3"]
        return {"n": self.n, "pairs": pairs, "related_individuals": self.related_individuals,
                "fs_group_sizes": dict(self.fs_group_sizes), "families": dict(self.families),
                "rdr_offspring": self.rdr_offspring, "family_members": self.family_members}

    def rows(self, target: dict | None = None) -> list[tuple[str, float, float | None]]:
        """``(quantity, simulated count, target count)`` rows of every compared quantity, with
        the target (default `UKB_FAMILY_COUNTS`) at its own size."""
        target = UKB_FAMILY_COUNTS if target is None else target
        return _rows(self.as_counts(), target)

    def compare(self, target: dict | None = None, *, scale: int = 10_000) -> str:
        """A markdown table of simulated vs target counts per ``scale`` participants, and the
        simulated counts scaled to the target's size."""
        target = UKB_FAMILY_COUNTS if target is None else target
        return compare_table([self.as_counts()], target, scale=scale)

    def to_dict(self) -> dict:
        d = self.as_counts()
        d["families"] = {f"{k[0]}x{k[1]}": v for k, v in d["families"].items()}
        d["pairs_pedigree"] = dict(self.pairs_pedigree)
        d["classify"] = self.classify
        d["king_by_truth"] = self.king_by_truth
        d["extra"] = self.extra
        return d


def _target_counts(target: dict) -> dict:
    t = {k: (dict(v) if isinstance(v, dict) else v) for k, v in target.items()}
    t["pairs"] = dict(t["pairs"])
    t["pairs"]["deg2+3"] = t["pairs"]["deg2"] + t["pairs"]["deg3"]
    return t


def _rows(sim: dict, target: dict):
    t = _target_counts(target)
    out = []
    for c in PAIR_CLASSES + ("deg2+3",):
        out.append((f"pairs {c}", sim["pairs"].get(c, 0), t["pairs"].get(c)))
    out.append(("related individuals (deg <= 3)", sim["related_individuals"],
                t["related_individuals"]))
    sizes = sorted(set(sim["fs_group_sizes"]) | set(t["fs_group_sizes"]))
    out.append(("FS groups", sum(sim["fs_group_sizes"].values()),
                sum(t["fs_group_sizes"].values())))
    for s in sizes:
        out.append((f"FS groups of {s}", sim["fs_group_sizes"].get(s, 0),
                    t["fs_group_sizes"].get(s, 0)))
    for npar in (0, 1, 2):
        fam_s = {k: v for k, v in sim["families"].items() if k[0] == npar}
        fam_t = {k: v for k, v in t["families"].items() if k[0] == npar}
        out.append((f"families, {npar} parents", sum(fam_s.values()), sum(fam_t.values())))
        out.append((f"  offspring in them", sum(k[1] * v for k, v in fam_s.items()),
                    sum(k[1] * v for k, v in fam_t.items())))
        for k in sorted(set(fam_s) | set(fam_t)):
            out.append((f"  {npar} parents x {k[1]} offspring", fam_s.get(k, 0),
                        fam_t.get(k, 0)))
    out.append(("RDR offspring (families' offspring)", sim["rdr_offspring"],
                t["rdr_offspring"]))
    out.append(("family members (offspring + parents)", sim["family_members"],
                t["family_members"]))
    return out


def compare_table(sims: list[dict], target: dict | None = None, *, scale: int = 10_000) -> str:
    """Markdown table of one or more simulated count dicts (`FamilyStructure.as_counts`;
    replicates are pooled: counts summed over sizes summed) against ``target`` per ``scale``
    participants and at the target's size. With several replicates the per-``scale`` column
    adds the replicate SD of the rate."""
    target = UKB_FAMILY_COUNTS if target is None else target
    t_n = target["n"]
    # every replicate gets every family and group key (0 where absent), so rows align by name
    fam_keys = set().union(*(s["families"] for s in sims))
    size_keys = set().union(*(s["fs_group_sizes"] for s in sims))
    sims = [{**s, "families": {k: s["families"].get(k, 0) for k in fam_keys},
             "fs_group_sizes": {k: s["fs_group_sizes"].get(k, 0) for k in size_keys}}
            for s in sims]
    per = [_rows(s, target) for s in sims]
    assert all([r[0] for r in p] == [r[0] for r in per[0]] for p in per)
    n_tot = sum(s["n"] for s in sims)
    lines = [f"| quantity | target per {scale:,} | simulated per {scale:,} | ratio | "
             f"target count | simulated at {t_n:,} |",
             "|---|---|---|---|---|---|"]
    for r in range(len(per[0])):
        name, _, tgt = per[0][r]
        tot = sum(p[r][1] for p in per)
        rate = tot / n_tot * scale
        sd = ""
        if len(sims) > 1:
            rates = np.array([p[r][1] / s["n"] * scale for p, s in zip(per, sims)])
            sd = f" ± {rates.std(ddof=1):.1f}"
        trate = tgt / t_n * scale if tgt is not None else float("nan")
        ratio = rate / trate if tgt else float("nan")
        lines.append(f"| {name} | {trate:.2f} | {rate:.2f}{sd} | "
                     f"{ratio:.2f} | {tgt if tgt is not None else '-':,} | "
                     f"{tot / n_tot * t_n:,.0f} |")
    return "\n".join(lines)


# -- computation ---------------------------------------------------------------------------------

def _classes_from_kinship(kin, ibd0_ok_po):
    """Pair class by KING's bounds from kinship values, PO/FS split by ``ibd0_ok_po``."""
    out = np.full(kin.shape, "", dtype=object)
    b0, b1, b2, b3 = KING_BOUNDS
    out[(kin >= b3) & (kin < b2)] = "deg3"
    out[(kin >= b2) & (kin < b1)] = "deg2"
    first = (kin >= b1) & (kin < b0)
    out[first & ibd0_ok_po] = "PO"
    out[first & ~ibd0_ok_po] = "FS"
    out[kin >= b0] = "MZ"
    return out


def _pedigree_classes(pt) -> np.ndarray:
    label, degree, kin = pt["label"], pt["degree"], pt["kinship"]
    out = np.full(label.shape, "", dtype=object)
    out[label == "MZ"] = "MZ"
    out[label == "PO"] = "PO"
    out[label == "FS"] = "FS"
    simple = degree >= 0
    out[simple & (degree == 2)] = "deg2"
    out[simple & (degree == 3)] = "deg3"
    # complex relationships (double relatives, inbred lines): by pedigree kinship
    cx = (degree < 0) & (kin > 0)
    if cx.any():
        cls = _classes_from_kinship(kin[cx], np.zeros(int(cx.sum()), dtype=bool))
        cls[cls == "MZ"] = "FS"
        out[cx] = cls
    return out


def _count(cls) -> dict:
    return {c: int(np.sum(cls == c)) for c in PAIR_CLASSES}


def family_structure(cohort, *, classify: str | None = None, base_generation: int | None = None,
                     ) -> FamilyStructure:
    """Tabulate ``cohort``'s family structure as UK Biobank's is reported (module notes).

    Parameters
    ----------
    cohort : Cohort
        Its population must keep the pedigree (every `Population` does).
    classify : {"king", "pedigree"}, optional
        How pairs get their class (module notes); default ``"king"`` when the population has a
        mosaic store (exact IBD), else ``"pedigree"``.
    base_generation : int, optional
        Pedigree truth relative to this generation (`relatedness.pair_types`). Default: five
        generations above the cohort's earliest, which holds every common ancestor of a pair up
        to fourth degree (the classes only need those) and keeps the kinship computation
        local in deep pedigrees (the true founders when that is before generation 0).
    """
    from .relatedness import ibd_segments_among, pair_ibd_summary, pair_types

    pop = cohort.pop
    idx = np.asarray(cohort.idx, dtype=np.int64)
    has_ibd = hasattr(pop.genome, "mosaics")
    if classify is None:
        classify = "king" if has_ibd else "pedigree"
    if classify not in ("king", "pedigree"):
        raise ValueError(f"classify must be 'king' or 'pedigree', got {classify!r}")
    if classify == "king" and not has_ibd:
        raise ValueError("classify='king' needs exact IBD (a mosaic store)")
    ped = pop.pedigree
    if base_generation is None and idx.size:
        base_generation = int(np.asarray(pop.individuals.generation)[idx].min()) - 5
    if base_generation is not None and base_generation < 0:
        base_generation = None

    # pedigree relatives with kinship of at least half the third-degree bound (fourth degree
    # and closer): the candidates of every class, truth and KING alike; filtered before
    # pair_types, which is slow on the many distant relatives of a deep pedigree
    phi = ped.kinship_matrix(idx, base_generation).tocoo()
    keep = (phi.row < phi.col) & (phi.data >= KING_BOUNDS[3] / 2)
    pr = np.column_stack([idx[phi.row[keep]], idx[phi.col[keep]]]).astype(np.int64)
    pt = pair_types(ped, pr[:, 0], pr[:, 1], base_generation=base_generation)
    truth = _pedigree_classes(pt)
    n_all = pop.individuals.n
    key = np.minimum(pr[:, 0], pr[:, 1]) * n_all + np.maximum(pr[:, 0], pr[:, 1])

    king_by_truth: dict = {}
    if classify == "king":
        seg = ibd_segments_among(pop, idx)
        summ = pair_ibd_summary(pop, seg)
        k_key = np.minimum(summ.i, summ.j) * n_all + np.maximum(summ.i, summ.j)
        k_cls = _classes_from_kinship(summ.kinship, (summ.ibd1 + summ.ibd2) > 0.9)
        called = k_cls != ""
        k_key, cls = k_key[called], k_cls[called]
        pairs_arr = np.column_stack([k_key // n_all, k_key % n_all])
        # true labels of the KING-called pairs (UN: not a pedigree relative of degree <= 4)
        order = np.argsort(key)
        skey, slab = key[order], pt["label"][order]
        lab = np.full(k_key.size, "UN", dtype=object)
        if skey.size:
            pos = np.minimum(np.searchsorted(skey, k_key), skey.size - 1)
            hit = skey[pos] == k_key
            lab[hit] = slab[pos[hit]]
        for c in PAIR_CLASSES:
            sel = cls == c
            if sel.any():
                u, cnt = np.unique(lab[sel].astype(str), return_counts=True)
                king_by_truth[c] = dict(zip(u.tolist(), [int(x) for x in cnt]))
    else:
        sel = truth != ""
        pairs_arr = np.column_stack([np.minimum(pr[sel, 0], pr[sel, 1]),
                                     np.maximum(pr[sel, 0], pr[sel, 1])])
        cls = truth[sel]

    pairs = _count(cls)
    related = np.unique(pairs_arr[cls != ""]) if cls.size else np.zeros(0, np.int64)

    fs_sizes, families, rdr, members = _families(pop, idx, pairs_arr, cls)
    return FamilyStructure(n=int(idx.size), pairs=pairs, pairs_pedigree=_count(truth),
                           fs_group_sizes=fs_sizes, families=families,
                           related_individuals=int(related.size), rdr_offspring=rdr,
                           family_members=members, classify=classify,
                           king_by_truth=king_by_truth,
                           pair_index=pairs_arr, pair_class=cls)


def _families(pop, idx, pairs_arr, cls):
    """Full-sibling groups and families from the FS and PO pairs (module notes)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ind = pop.individuals
    mo, fa = np.asarray(ind.mother), np.asarray(ind.father)
    pos = {int(g): k for k, g in enumerate(idx.tolist())}
    n = idx.size

    fs = pairs_arr[cls == "FS"]
    fs_sizes: dict = {}
    group = np.full(n, -1, dtype=np.int64)
    if fs.size:
        r = np.array([pos[int(x)] for x in fs[:, 0]])
        c = np.array([pos[int(x)] for x in fs[:, 1]])
        g = coo_matrix((np.ones(r.size), (r, c)), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        inv = np.zeros(n, dtype=bool)
        inv[r] = True
        inv[c] = True
        lab = np.where(inv, lab, -1)
        _, group_lab = np.unique(lab[inv], return_inverse=True)
        group[inv] = group_lab
        sizes = np.bincount(group_lab)
        s, cnt = np.unique(sizes, return_counts=True)
        fs_sizes = {int(a): int(b) for a, b in zip(s, cnt)}

    # parents in the cohort of each member, from the PO pairs
    po = pairs_arr[cls == "PO"]
    mother_in = np.full(n, -1, dtype=np.int64)
    father_in = np.full(n, -1, dtype=np.int64)
    for a, b in po.tolist():
        for child, par in ((a, b), (b, a)):
            if mo[child] == par:
                mother_in[pos[child]] = par
            elif fa[child] == par:
                father_in[pos[child]] = par
    has_par = (mother_in >= 0) | (father_in >= 0)
    # families: FS groups, then single offspring with a parent
    n_groups = int(group.max()) + 1 if (group >= 0).any() else 0
    fam = group.copy()
    single = (group < 0) & has_par
    fam[single] = n_groups + np.arange(int(single.sum()))
    in_fam = fam >= 0
    families: dict = {}
    rdr = int(in_fam.sum())
    member_set = set(idx[in_fam].tolist())
    if in_fam.any():
        f = fam[in_fam]
        nf = int(f.max()) + 1
        off = np.bincount(f, minlength=nf)
        has_m = np.zeros(nf, dtype=bool)
        has_f = np.zeros(nf, dtype=bool)
        np.logical_or.at(has_m, f, mother_in[in_fam] >= 0)
        np.logical_or.at(has_f, f, father_in[in_fam] >= 0)
        npar = has_m.astype(int) + has_f.astype(int)
        keys, cnt = np.unique(np.column_stack([npar, off]), axis=0, return_counts=True)
        families = {(int(a), int(b)): int(c) for (a, b), c in zip(keys, cnt)}
        member_set |= set(mother_in[in_fam][mother_in[in_fam] >= 0].tolist())
        member_set |= set(father_in[in_fam][father_in[in_fam] >= 0].tolist())
    return fs_sizes, families, rdr, len(member_set)
