"""Hand-encoded identity steps of ``relative_covariance.tex``, Sections 1.1 to 1.2.2.

Until the psgw extractor exists, the premises and steps are written here in SymPy, keyed by the
document's ids: equation labels (``eq:allele-freq``), box ids (``Biallelic``) and the claim ids
of the categorized rewrite (``genotype-mean``). Ids marked *provisional* below have no name in
the document yet; the user-facing psgw session settles them (see
``docs/architecture/symbolic_checks.md``).

Run ``python -m popstatgensim.checks.symbolic.relative_covariance`` to print the report.
"""

from __future__ import annotations

import sympy as sp

from .operators import INDIVIDUALS, VARIANTS, E, Var
from .premises import Registry
from .steps import Checker, Display, Line, Step
from .vocabulary import Family, Vocabulary

__all__ = ["vocabulary", "registry", "worked_items", "failure_demos", "warning_demos", "report",
           "PROVISIONAL_IDS"]

IND, VAR = frozenset({"individuals"}), frozenset({"variants"})
BOTH = IND | VAR

#: Ids this module invents because the document has no name for the item yet.
PROVISIONAL_IDS = {
    "def:q": "the definition q_k := 1 - p_k (a \\definition block in the rewrite)",
    "def:delta": "the definition of the sign delta_k, with its domain {-1, 1}",
    "Effects-sign": "the new box before Effects-first-moment-zero: delta_k is a fair sign "
                    "independent of B_k (the handoff's 'new assumption on delta_k')",
    "allele-var": "Var[G^(u)_ik] = p_k q_k (inline claim)",
    "centered-mean": "E[x^(u)_ik] = E[x_ik] = 0 (inline claim)",
    "centered-var": "Var[x^(u)_ik] = p_k q_k (inline claim)",
    "standardized-allele-var": "Var[tilde x^(u)_ik] = 1/2 (inline claim)",
    "effect-size-square": "beta_k^2 = f_beta(B_k) (unlabeled display)",
}


def vocabulary() -> Vocabulary:
    """The symbols of Sections 1.1 to 1.2.2, named by the shared vocabulary's ids."""
    I, K, U = ("i", "individual"), ("k", "site"), ("u", "origin")
    H = ("h", "origin")         # the parent's own allele, in a gamete copy
    J = ("j", "individual")     # the second member of a pair
    V = ("v", "origin")         # the second allele of a pair (G^{(v)}_{jk})
    TINFO, PINFO = frozenset({"T_info"}), frozenset({"P_info"})
    fams = [
        Family("y", (I,), IND, latex="y_{%(i)s}"),
        Family("g", (I,), IND, latex="g_{%(i)s}"),
        Family("e", (I,), IND, latex="e_{%(i)s}"),
        Family("G_info", (I,), IND, latex=r"\mathcal{G}_{%(i)s}"),
        Family("E_info", (I,), IND, latex=r"\mathcal{E}_{%(i)s}"),
        Family("G", (I, K), BOTH, latex="G_{%(i)s%(k)s}"),
        Family("G_allele", (U, I, K), BOTH, "binary", latex="G^{(%(u)s)}_{%(i)s%(k)s}"),
        Family("x", (I, K), BOTH, latex="x_{%(i)s%(k)s}"),
        Family("x_allele", (U, I, K), BOTH, latex="x^{(%(u)s)}_{%(i)s%(k)s}"),
        Family("x_std", (I, K), BOTH, latex=r"\tilde{x}_{%(i)s%(k)s}"),
        Family("x_allele_std", (U, I, K), BOTH, latex=r"\tilde{x}^{(%(u)s)}_{%(i)s%(k)s}"),
        # Residuals: a \perp in a superscript is part of the symbol's name (glossary ids
        # segregation-residual, genotype-segregation-residual, genetic-value-residual).
        Family("x_perp_allele", (U, I, K), BOTH, latex=r"x^{\perp(%(u)s)}_{%(i)s%(k)s}"),
        Family("x_perp", (I, K), BOTH, latex=r"x^{\perp}_{%(i)s%(k)s}"),
        Family("g_perp", (I,), IND, latex=r"g^{\perp}_{%(i)s}"),
        Family("T", (U, I, K), BOTH, "binary", latex="T^{(%(u)s)}_{%(i)s%(k)s}",
               determined_by=TINFO),
        # Gamete formation (box Gamete-formation, approved 2026-12-09): the gamete copy of a
        # parent's allele h (glossary gamete-allele; forms: centered and as a count), the
        # mutation indicator (mutation-indicator) and the mutation rate (mutation-rate, which
        # the No-mutation box sets to 0). The copy is indexed by the parent: x_{u(i),k}.
        Family("x_gamete", (H, I, K), BOTH, latex=r"\breve{x}^{(%(h)s)}_{%(i)s%(k)s}"),
        Family("G_gamete", (H, I, K), BOTH, "binary", latex=r"\breve{G}^{(%(h)s)}_{%(i)s%(k)s}"),
        Family("Delta", (H, I, K), BOTH, "binary", latex=r"\Delta^{(%(h)s)}_{%(i)s%(k)s}"),
        Family("nu", (), frozenset(), "unit", latex=r"\nu"),
        # Section 1.5, identity by state and genotypic similarity (glossary ids
        # genotypic-similarity, genotypic-similarity-hat, grm, number-of-genotyped-variants,
        # ibs-proportion). The pair (i, j) is two individual slots.
        Family("A", (I, J), IND, latex="A_{%(i)s%(j)s}"),
        Family("A_hat", (I, J), IND, latex=r"\widehat{A}_{%(i)s%(j)s}"),
        Family("GRM", (), IND, latex=r"\mathbf{A}"),
        Family("M_T", (), frozenset(), "positive", latex="M_T"),
        Family("IBS_bar", (I, J), IND, "unit", latex=r"\overline{\mathrm{IBS}}_{%(i)s%(j)s}"),
        # Section 1.6, identity by descent and measures of relatedness (glossary ids ibs, ibd,
        # ibd-state, coefficient-of-kinship, coefficient-of-relatedness,
        # coefficient-of-inbreeding, variant-inbreeding-coefficient, effective-population-size,
        # founding-generation, generation). IBS and IBD are {0,1} functions of an unordered
        # pair of alleles.
        Family("IBS", function=True, symmetric=True, latex=r"\mathrm{IBS}(%(0)s, %(1)s)",
               heads=(r"\IBS",)),
        Family("IBD", function=True, symmetric=True, latex=r"\mathrm{IBD}(%(0)s, %(1)s)",
               heads=(r"\IBD",)),
        Family("Theta_uv", (U, V, I, J, K), BOTH, "binary",
               latex=r"\Theta^{(%(u)s%(v)s)}_{%(i)s%(j)s%(k)s}", determined_by=TINFO),
        Family("Theta", (I, J), IND, "unit", latex=r"\Theta_{%(i)s%(j)s}", determined_by=TINFO),
        Family("pi", (I, J), IND, latex=r"\pi_{%(i)s%(j)s}", determined_by=TINFO),
        Family("f", (I,), IND, "unit", latex="f_{%(i)s}", determined_by=TINFO),
        Family("f_site", (I, K), BOTH, "binary", latex="f_{%(i)s%(k)s}", determined_by=TINFO),
        # Sections 1.6.3-1.6.4, transmission of IBD states (glossary ids transmission-information,
        # pedigree-information, founder-allele, founder-segregation-residual, expected-ibd-state,
        # expected-kinship, expected-inbreeding). The information sets are what a conditional
        # moment conditions on; the IBD states above are functions of the transmissions (given
        # T_info they are constants), the expected ones functions of the pedigree.
        Family("T_info", information=True, latex=r"\mathcal{T}"),
        Family("P_info", information=True, latex=r"\mathcal{P}"),
        Family("x_founder", (U, I, K), BOTH, latex=r"\mathring{x}^{(%(u)s)}_{%(i)s%(k)s}"),
        Family("x_founder_perp", (U, I, K), BOTH,
               latex=r"\mathring{x}^{\perp(%(u)s)}_{%(i)s%(k)s}"),
        Family("Theta_uv_hat", (U, V, I, J), IND, "unit",
               latex=r"\widehat{\Theta}^{(%(u)s%(v)s)}_{%(i)s%(j)s}", determined_by=PINFO),
        Family("Theta_hat", (I, J), IND, "unit", latex=r"\widehat{\Theta}_{%(i)s%(j)s}",
               determined_by=PINFO),
        Family("f_hat", (I,), IND, "unit", latex=r"\widehat{f}_{%(i)s}", determined_by=PINFO),
        Family("N_e", (), frozenset(), "positive", latex="N_e"),
        Family("t_F", (), frozenset(), latex="t_F"),
        Family("t", (), frozenset(), latex="t"),
        Family("p", (K,), VAR, "unit", latex="p_{%(k)s}"),
        Family("q", (K,), VAR, "unit", latex="q_{%(k)s}"),
        Family("beta", (K,), VAR, latex=r"\beta_{%(k)s}"),
        Family("beta_std", (K,), VAR, latex=r"\tilde{\beta}_{%(k)s}"),
        Family("delta", (K,), VAR, "sign", latex=r"\delta_{%(k)s}"),
        Family("B_info", (K,), VAR, latex=r"\mathcal{B}_{%(k)s}"),
        Family("M", (), frozenset(), "positive", latex="M"),
        Family("f_y", function=True, latex=r"f_y(%(0)s, %(1)s)", heads=("f_y",)),
        Family("f_g", function=True, latex=r"f_g(%(0)s)", heads=("f_g",)),
        Family("f_e", function=True, latex=r"f_e(%(0)s)", heads=("f_e",)),
        Family("f_g_site", (K,), function=True, latex=r"f^{(%(0)s)}_g(%(1)s, %(2)s)",
               heads=("f_g^{(k)}",)),
        Family("f_beta", function=True, latex=r"f^{(y)}_{\beta}(%(0)s)", heads=(r"\fbeta",)),
        # Sections 1.3 to 1.7, symbols the macros file (psgw tex/macros.sty) spells with a macro or
        # that appear in more than one item. The variances are those of glossary ids
        # additive-variance, environmental-variance and phenotypic-variance (each defined as a
        # conditional variance; here they are named scalars), heritability is
        # heritability; \bbeta, the effect size vector, is what those variances condition on, with
        # the unsubscripted \Ginfo and \Einfo (the bare forms of G_info and E_info).
        Family("V_A", (), frozenset(), latex="V_{A}"),
        Family("V_E", (), frozenset(), latex="V_{E}"),
        Family("V_Y", (), frozenset(), latex="V_{Y}"),
        Family("h2", (), frozenset(), latex="h^{2}"),
        # The generation-specific forms \VAt, \VAo, \VAeq (and \VY.., \hsq..) the definitions list:
        # base population (0), generation t, equilibrium (eq).
        *[Family(f"{name}_{tag}", (), frozenset(), latex=tex % sup)
          for name, tex in (("V_A", "V_{A}^{%s}"), ("V_Y", "V_{Y}^{%s}"), ("h2", "h^{2}_{%s}"))
          for tag, sup in (("0", "(0)"), ("t", "(t)"), ("eq", r"(\mathrm{eq})"))],
        Family("beta_vec", (), frozenset(), latex=r"\pmb{\beta}"),
        # Pedigree structure (glossary ids out-degree, coalescence-generation, generation,
        # lineal-distance): N_o is a count, t_i the generation of i (\dlin_{ij} = |t_i - t_j|).
        Family("N_o", (), frozenset(), latex="N_{o}"),
        Family("t_gen", (I,), IND, latex="t_{%(i)s}"),
        Family("t_c", function=True, symmetric=True, latex=r"t_c(%(0)s, %(1)s)", heads=("t_c",)),
        Family("d_lin", (I, J), IND, latex=r"d^{(\mathcal{L})}_{%(i)s%(j)s}"),
        Family("d_mu", (I, J), IND, latex=r"d^{(\mathcal{M})}_{%(i)s%(j)s}"),
    ]
    # Conditioning on the transmissions conditions on the pedigree (definition
    # transmission-information; claim tinfo-contains-pinfo).
    return Vocabulary(fams, literals={"origin": ["m", "p"]}, sizes={"site": "M"},
                      refines={"T_info": ["P_info"]})


def _sum_k(V: Vocabulary, body_of_k, dummy: bool = False) -> sp.Sum:
    """``\\sum_{k=1}^M body(k)``; a rule's template sums over a ``Dummy`` so that applying it
    inside another sum over ``k`` cannot capture that ``k``."""
    k = sp.Dummy("k") if dummy else V.index("k")
    return sp.Sum(body_of_k(k), (k, 1, V("M")))


def registry(V: Vocabulary | None = None, results: bool = True) -> Registry:
    """The premises of Sections 1.1 to 1.2.2, keyed by document id.

    With ``results`` (default), the identities of :func:`worked_items` are also registered as
    ``result`` premises, so that later steps can cite them (``genotype-mean`` is cited by the
    first line of ``eq:genetic-value``).
    """
    V = V or vocabulary()
    R = Registry(V)
    i, k, u = V.index("i"), V.index("k"), V.index("u")
    m, pp = V.literal("origin", "m"), V.literal("origin", "p")
    G, Ga, x, xa = (lambda *a, n=n: V(n, *a) for n in ("G", "G_allele", "x", "x_allele"))
    p, q, beta = (lambda *a, n=n: V(n, *a) for n in ("p", "q", "beta"))
    fg, fe, fgk, fbeta = (V.obj(n) for n in ("f_g", "f_e", "f_g_site", "f_beta"))
    sd = sp.sqrt(2 * p(k) * q(k))

    # -- Section 1.1 ------------------------------------------------------------------------
    R.premise("eq:additive-pheno-y", "structural", equations=[(V("y", i), V("g", i) + V("e", i))],
              statement=r"y_i := g_i + e_i")
    R.premise("eq:additive-pheno-g", "structural",
              equations=[(V("g", i), fg(V("G_info", i)) - E(fg(V("G_info", i)), INDIVIDUALS))],
              statement=r"g_i := f_g(\Ginfo_i) - \E[f_g(\Ginfo_i)]")
    R.premise("eq:additive-pheno-e", "structural",
              equations=[(V("e", i), fe(V("E_info", i)) - E(fe(V("E_info", i)), INDIVIDUALS))],
              statement=r"e_i := f_e(\Einfo_i) - \E[f_e(\Einfo_i)]")
    R.alias("eq:additive-pheno",
            ["eq:additive-pheno-y", "eq:additive-pheno-g", "eq:additive-pheno-e"])
    R.alias("Additive-phenotype", "eq:additive-pheno")
    R.premise("Biallelic", "assumption", domains={"G_allele": r"\{0, 1\}"},
              statement=r"G^{(u)}_{ik} \in \{0, 1\} for the variants the document indexes",
              note="the scoped Biallelic box of the rewrite (a domain restriction)")
    R.premise("eq:additivity", "structural",
              equations=[(fg(V("G_info", i)),
                          _sum_k(V, lambda kk: fgk(kk, Ga(m, i, kk), Ga(pp, i, kk)), dummy=True))],
              statement=r"f_g(\Ginfo_i) = \sum_k f^{(k)}_g(G^{(m)}_{ik}, G^{(p)}_{ik})")
    R.alias("Additivity", "eq:additivity")
    R.premise("eq:genotype", "definition", equations=[(G(i, k), Ga(m, i, k) + Ga(pp, i, k))],
              statement=r"G_{ik} := G^{(m)}_{ik} + G^{(p)}_{ik}")
    R.premise("eq:linearity", "structural",
              equations=[(fgk(k, Ga(m, i, k), Ga(pp, i, k)), beta(k) * G(i, k))],
              statement=r"f^{(k)}_g(G^{(m)}_{ik}, G^{(p)}_{ik}) = \beta_k G_{ik}")
    R.alias("Linearity", "eq:linearity")

    # -- Section 1.2.1 ----------------------------------------------------------------------
    R.premise("eq:allele-freq", "assumption",
              equations=[(E(Ga(u, i, k), INDIVIDUALS), p(k))],
              statement=r"\E[G^{(u)}_{ik}] = p_k",
              note="p_k is an input; this constrains the alleles' distribution")
    R.premise("def:q", "definition", equations=[(q(k), 1 - p(k))], statement="q_k := 1 - p_k")
    R.premise("eq:centered-allele", "definition", equations=[(xa(u, i, k), Ga(u, i, k) - p(k))],
              statement=r"x^{(u)}_{ik} := G^{(u)}_{ik} - p_k")
    R.premise("eq:centered-genotype", "definition",
              equations=[(x(i, k), xa(m, i, k) + xa(pp, i, k))],
              statement=r"x_{ik} := x^{(m)}_{ik} + x^{(p)}_{ik}")
    R.alias("eq:centered", ["eq:centered-allele", "eq:centered-genotype"])
    R.premise("eq:standardized", "definition",
              equations=[(V("x_allele_std", u, i, k), xa(u, i, k) / sd),
                         (V("x_std", i, k), x(i, k) / sd)],
              statement=r"\tilde{x}^{(u)}_{ik} := x^{(u)}_{ik} / \sqrt{2 p_k q_k}, "
                        r"\tilde{x}_{ik} := x_{ik} / \sqrt{2 p_k q_k}")
    R.premise("eq:standardized-effect", "definition",
              equations=[(V("beta_std", k), beta(k) * sd)],
              statement=r"\tilde\beta_k := \beta_k \sqrt{2 p_k q_k}")

    # -- Section 1.2.2 ----------------------------------------------------------------------
    R.premise("def:delta", "definition", domains={"delta": r"\{-1, 1\}"},
              statement=r"\delta_k \in \{-1, 1\}")
    R.premise("eq:effect-size-function", "structural",
              equations=[(beta(k), V("delta", k) * sp.sqrt(fbeta(V("B_info", k))))],
              statement=r"\beta_k := \delta_k \sqrt{\fbeta(\Binfo_k)}")
    R.premise("Effects-sign", "assumption",
              equations=[(E(V("delta", k), VARIANTS), 0)],
              independent=[([["delta"], ["B_info"]], "variants")],
              statement=r"\delta_k is a fair sign independent of \Binfo_k (over variants)",
              note="strong form; the checked weak form is E[delta_k | B_k] = 0")

    if results:
        for item in worked_items(V):
            equations = _results_of(item)
            if equations:
                R.premise(item.id, "result", equations=equations,
                          statement="; ".join(f"{l} = {r}" for l, r in equations))
    return R


def _results_of(item) -> list[tuple[sp.Basic, sp.Basic]]:
    """The equations an item establishes, to register as a result premise: (lhs, rhs)."""
    if item.id not in _RESULT_IDS:
        return []
    if isinstance(item, Step):
        return [(item.lhs, item.rhs)]
    steps, _ = item.steps()         # a chain a = b = 0: every side equals the last
    last = steps[-1].rhs
    sides = [item.start] + [r for line in item.lines for _, r in line.relations][:-1]
    return [(s, last) for s in sides if not s.is_Number]


_RESULT_IDS = {"genotype-mean", "allele-var", "centered-mean", "centered-var",
               "standardized-allele-var", "effect-size-square"}


def worked_items(V: Vocabulary | None = None) -> list[Step | Display]:
    """The identity steps of Sections 1.1 to 1.2.2, as the rewrite types them."""
    V = V or vocabulary()
    i, k, u = V.index("i"), V.index("k"), V.index("u")
    m, pp = V.literal("origin", "m"), V.literal("origin", "p")
    G, Ga, x, xa = (lambda *a, n=n: V(n, *a) for n in ("G", "G_allele", "x", "x_allele"))
    p, q, beta = (lambda *a, n=n: V(n, *a) for n in ("p", "q", "beta"))
    fg, fbeta = V.obj("f_g"), V.obj("f_beta")
    return [
        Step("genotype-mean", E(G(i, k), INDIVIDUALS), 2 * p(k),
             cites=("eq:genotype", "eq:allele-freq"), tex=r"\E[G_{ik}] = 2 p_k"),
        Step("allele-var", Var(Ga(u, i, k), INDIVIDUALS), p(k) * q(k),
             cites=("Biallelic", "eq:allele-freq"), tex=r"\Var[G^{(u)}_{ik}] = p_k q_k"),
        Display("centered-mean", E(xa(u, i, k), INDIVIDUALS),
                [Line([("=", E(x(i, k), INDIVIDUALS)), ("=", sp.S.Zero)],
                      via=("eq:centered", "eq:allele-freq"),
                      tex=r"\E[x^{(u)}_{ik}] = \E[x_{ik}] = 0")]),
        Display("eq:centered-genotype", x(i, k),
                [Line([(":=", xa(m, i, k) + xa(pp, i, k)), ("=", G(i, k) - 2 * p(k))],
                      via=("eq:centered-allele", "eq:genotype"),
                      tex=r"x_{ik} := x^{(m)}_{ik} + x^{(p)}_{ik} = G_{ik} - 2 p_k")]),
        Step("centered-var", Var(xa(u, i, k), INDIVIDUALS), p(k) * q(k),
             cites=("eq:centered-allele", "allele-var"), tex=r"\Var[x^{(u)}_{ik}] = p_k q_k"),
        Step("standardized-allele-var", Var(V("x_allele_std", u, i, k), INDIVIDUALS),
             sp.Rational(1, 2), cites=("eq:standardized", "centered-var"),
             tex=r"\Var[\tilde{x}^{(u)}_{ik}] = \tfrac12"),
        Display("eq:genetic-value", V("g", i), [
            Line([("=", fg(V("G_info", i)) - E(fg(V("G_info", i)), INDIVIDUALS)),
                  ("=", _sum_k(V, lambda kk: beta(kk) * (G(i, kk) - 2 * p(kk))))],
                 via=("eq:additive-pheno-g", "Additivity", "Linearity", "genotype-mean")),
            Line([("=", _sum_k(V, lambda kk: beta(kk) * x(i, kk)))],
                 via=("eq:centered-genotype",)),
            Line([("=", _sum_k(V, lambda kk: V("beta_std", kk) * V("x_std", i, kk)))],
                 via=("eq:standardized", "eq:standardized-effect")),
        ]),
        Step("Effects-first-moment-zero", E(beta(k), VARIANTS), sp.S.Zero,
             cites=("Effects-sign", "eq:effect-size-function"),
             tex=r"\E[\beta_k] = 0 \quad (\text{over variants})"),
        Step("effect-size-square", beta(k) ** 2, fbeta(V("B_info", k)),
             cites=("eq:effect-size-function",), tex=r"\beta^2_k = \fbeta(\Binfo_k)"),
    ]


def failure_demos(V: Vocabulary | None = None) -> list[Step | Display]:
    """Steps that must not verify: a wrong constant, a wrong line in a display, a step that
    needs a premise it does not cite (two kinds), and an approximation (not checkable)."""
    V = V or vocabulary()
    i, k, u = V.index("i"), V.index("k"), V.index("u")
    G, Ga, x, xa = (lambda *a, n=n: V(n, *a) for n in ("G", "G_allele", "x", "x_allele"))
    p, q, beta = (lambda *a, n=n: V(n, *a) for n in ("p", "q", "beta"))
    return [
        Step("demo:wrong-constant", Var(V("x_allele_std", u, i, k), INDIVIDUALS), sp.S.One,
             cites=("eq:standardized", "centered-var"),
             tex=r"\Var[\tilde{x}^{(u)}_{ik}] = 1 \quad (\text{wrong: it is } \tfrac12)"),
        Display("demo:wrong-line", _sum_k(V, lambda kk: beta(kk) * x(i, kk)), [
            Line([("=", _sum_k(V, lambda kk: V("beta_std", kk) * x(i, kk)))],
                 via=("eq:standardized", "eq:standardized-effect"),
                 tex=r"\sum_k \beta_k x_{ik} = \sum_k \tilde\beta_k x_{ik} "
                     r"\quad (\text{wrong: } x \text{ not standardized})"),
        ]),
        Step("demo:var-genotype", Var(x(i, k), INDIVIDUALS), 2 * p(k) * q(k),
             cites=("eq:centered", "Biallelic", "eq:allele-freq"),
             tex=r"\Var[x_{ik}] = 2 p_k q_k \quad (\text{needs } "
                 r"\Cov[x^{(m)}_{ik}, x^{(p)}_{ik}] = 0)"),
        Step("demo:uncited-Biallelic", Var(Ga(u, i, k), INDIVIDUALS), p(k) * q(k),
             cites=("eq:allele-freq",),
             tex=r"\Var[G^{(u)}_{ik}] = p_k q_k \quad (\text{Biallelic not cited})"),
        Step("demo:approximation", Var(x(i, k), INDIVIDUALS), 2 * p(k) * q(k),
             relation="approx", cites=("eq:centered",),
             tex=r"\Var[x_{ik}] \approx 2 p_k q_k \quad (\text{eq:var-x, random mating})"),
    ]


def warning_demos(V: Vocabulary | None = None) -> list[Step | Display]:
    """Steps that verify but warn: an over-cited step (the user's ruling of 2026-12-07 that
    "cited but not needed" warns) and a citation the registry does not encode."""
    V = V or vocabulary()
    i, k = V.index("i"), V.index("k")
    return [
        Step("demo:over-cited", E(V("G", i, k), INDIVIDUALS), 2 * V("p", k),
             cites=("eq:genotype", "eq:allele-freq", "Biallelic"),
             tex=r"\E[G_{ik}] = 2 p_k \quad (\text{Biallelic cited, not needed})"),
        Step("demo:not-encoded", E(V("G", i, k), INDIVIDUALS), 2 * V("p", k),
             cites=("eq:genotype", "eq:allele-freq", "HWE"),
             tex=r"\E[G_{ik}] = 2 p_k \quad (\text{cites an id the registry lacks})"),
    ]


def report(probe: bool = True) -> str:
    """The text report of the worked cases and the failure demos."""
    V = vocabulary()
    checker = Checker(registry(V), probe=probe)
    out = ["Worked identity steps, relative_covariance.tex Sections 1.1-1.2.2", ""]
    out += [r.summary() + "\n" for r in checker.check_all(worked_items(V))]
    out += ["Failure demos (must not verify)", ""]
    out += [r.summary() + "\n" for r in checker.check_all(failure_demos(V))]
    out += ["Warning demos (verify, with a warning)", ""]
    out += [r.summary() + "\n" for r in checker.check_all(warning_demos(V))]
    return "\n".join(out)


if __name__ == "__main__":       # pragma: no cover - a convenience printout
    print(report())
