# Inventory of the psgw v2 relative-covariance document

Input to the design of the popstatgensim (psgs) API that verifies popstatgenwriteups (psgw).
Read-only inventory: nothing in psgw was edited, built, staged or committed.

- **Source.** `writeups/statistical_genetics/relative_covariance/relative_covariance.tex` in
  `/n/groups/price/nuno/popstatgenwriteups`, branch `restructure`, commit `f0d1518`
  (2026-11-23, "relative_covariance v2: assortative mating model, first generation of mates,
  commonly-used terms"); the file had no uncommitted changes when read. 2048 lines.
  **Every `Lnnn` below is a line of that file at that commit.** The compiled PDF was not used;
  the source wins.
- **Also read.** `RESTRUCTURE.md` (the v2 plan, dated 2026-10-07; parts of it are already
  superseded by the source, e.g. the source uses Weir's `D^{(t)}_{kl}`, `D^{(t)}_{k/l}` where the
  plan says `a`, `s`), `tex/macros.sty`, `tex/config.sty` (the `assumption` and `approximation`
  environments: `\begin{assumption}{<id>}{<name>}` renders as **[<id>] <name>**, cited with
  `\assumptionid{<id>}` / `\approximationid{<id>}`), the `simulation/` folder and
  `figures/make_figures.py`. `ESTIMAND_IDEAS.md` (untracked, the user's) is brainstorm material
  outside the document and is not inventoried.
- **psgs side.** Branch `beta` at `baec660`: `docs/architecture/beta_design.md`,
  `cohort/measure.py`, `traits/truth.py`, `theory/` (`am.py`, `relatives.py`), and the modules
  they lean on (`population/pedigree.py`, `population/relatives.py`, `genome/ibd.py`,
  `genome/store.py`, `genome/transmission.py`, `cohort/grm.py`, `traits/effects.py`,
  `mating/model.py`).

## State of the document (what is and is not there yet)

- Section 0 (About this document, L27-L201) states the scope rule the whole inventory relies
  on. L48: "Assumptions and approximations hold for all subsequent text except when explicitly
  withdrawn or replaced later in the document." L100: "The reader should assume all previously
  established assumptions and approximations hold, except when they are explicitly revoked or
  replaced more recently within the document." L50-L52: "An assumption establishes a claim that
  is treated as exactly true by subsequent text. In contrast, an approximation takes a claim
  that is known to be false (either empirically or from theory within the document) but argues
  that if it is assumed to be true, the error in downstream derivations is negligible.
  Equations that follow directly from approximations use the approximation symbol ($\approx$),
  rather than the equality symbol ($=$)."
- Section 1 (`sec:base-model`, L203-L1105) and Section 2 (`sec:random-mating`, L1107-L1465)
  are written. Section 2.1.1 "Mating model" (L1121-L1147) is inside a `\toagent{Do not edit
  below this comment ...}` block whose marker says "Text in this section is not necessarily
  up-to-date or accurate"; its symbols are listed separately (Part 1, block M) and not treated
  as in force.
- Section 3 (`sec:am`, L1467-L1750) is written through "Segregation variation" (L1686-L1710).
  Every subsection from `sec:am-first-gen-offspring` (L1712) to `sec:am-given-genotypes`
  (L1749) is a heading with at most a `%` comment saying which v1 material will go there. In
  particular none of v1's equilibrium, chain-weight, proband-correction or relative-class
  equations (`eq:rhog-eq`, `eq:VA-eq`, `eq:chain-weight`, `eq:proband-correction`,
  `tab:relationship-classes`, ...) exists in v2 yet, although `theory/am.py`,
  `theory/relatives.py`, `cohort/measure.py` and psgw's `simulation/` cite them by those v1
  labels.
- Appendices: A `app:vocabulary` (L1761), B `app:path-analysis` (L1868), C `app:badly-behaved`
  (L1959), and a stub D `app:terminology` (L2041).

## Conventions of this inventory

- LaTeX in backticks is copied verbatim from the source (macros unexpanded); a `|` inside a
  table cell is escaped as `\|`. Text in quotation marks is verbatim prose. Everything else is
  my description, in American English.
- **Kind** vocabulary: *info category* (a calligraphic letter, "all information of a kind");
  *individual RV* (one value per individual); *allele RV* (per individual, variant and
  parent-of-origin); *genotype RV* (per individual and variant); *site parameter* (per variant,
  fixed); *population parameter* (scalar, fixed); *generation parameter* (scalar indexed by
  `t`); *pair, pedigree* (a function of the pedigree for a pair of individuals); *pair,
  realized* (depends on transmission or genotypes); *allele pair*; *graph object*; *set*;
  *function*; *index*; *matrix*.
- **psgs today** says how a current psgs object yields the quantity: **yes** (a public
  function or attribute returns it), **derivable** (public arrays contain it; a few lines of
  code), **partial** (a related quantity with a different convention), **no**.
- psgs conventions that matter throughout: haplotype 0 of an individual is the maternal gamete
  and haplotype 1 the paternal one (founders: arbitrary); genetic values are centered on the
  reference frequencies `p0` (the realized founder frequencies, pooled over demes); variances
  use `ddof=0`.

---

## Part 1. Symbols and terms, in document order

IDs `S<n>` are referenced from Parts 3 and 5.

### Section 1.1, Causal form of phenotypes (`sec:pheno-form`, L205)

| ID | Symbol / term | Macro | Definition (verbatim where defined) | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S1 | `\Yinfo` phenotypic information | `\Yinfo` = `\mathcal{Y}` | "all phenotypic information regarding our population" | info category | L207 | the trait values store `pop.values` (all traits, all components) |
| S2 | `y`, phenotype | | "a specific \textbf{phenotype} we are studying, centered such that $\E[y] = 0$" | individual RV | L207 | yes: `cohort.phenotype(trait)` / `pop.values.get(trait)`; centered only in expectation (genetic part centered on `p0`, noise mean 0) |
| S3 | `f_y` | | "Phenotype $y$ is a function $f_y$ of genetic information $\Ginfo$ and non-genetic (i.e., environmental) information $\Einfo$"; `y_i \;:=\; f_y(\Ginfo_i, \Einfo_i) - \E\big[f_y(\Ginfo_i, \Einfo_i)\big]` | function | L208, `eq:pheno-function` L209-L211 | the trait's component list (`Architecture.trait`) is `f_y` |
| S4 | `\Ginfo`, `\Ginfo_i` genetic information | `\Ginfo` = `\mathcal{G}` | genetic information of the population (`\Ginfo_i`: of individual `i`); style guide L150: "true genotypes of the study's individuals, not ancestors" | info category | L208 | genome store + founders |
| S5 | `\Einfo`, `\Einfo_i` environmental information | `\Einfo` = `\mathcal{E}` | "non-genetic (i.e., environmental) information"; table L1069: "All non-genetic information" | info category | L208 | non-genetic components' values and their random streams |
| S6 | `g_i`, genetic value | | `g_i \;:=\; f_g(\Ginfo_i) - \E\big[f_g(\Ginfo_i)\big]`, "a centered function of genetic information only" | individual RV | `eq:additive-pheno-g` L221-L223 | yes: value label `A_total` (`truth.py`: the trait's `Additive` components plus `Causal` sources' additive values); a single `Additive` component's value is its name (`"A"`) |
| S7 | `e_i`, environmental value | | `e_i \;:=\; f_e(\Einfo_i) - \E\big[f_e(\Einfo_i)\big]`, "a centered function of environmental information only" | individual RV | `eq:additive-pheno-e` L225-L227 | derivable: `y - A_total` (what `am_quantities` uses for `V_E`); no named aggregate label |
| S8 | `f_g`, `f_e` | | the genetic and environmental functions inside S6, S7 | function | L222, L226 | components of the trait spec |
| S9 | `y_i = g_i + e_i` | | `y_i \;:=\; g_i + e_i` | identity (assumption) | `eq:additive-pheno-y` L217-L219 | holds by construction when every non-additive component is environmental and there is no link (Part 2, A1) |
| S10 | variants | | "we focus solely on biallelic genetic variants, called just \textbf{variants} from now on" | term | L250 | sites `0..M-1` of the `GenomeMap` |
| S11 | `u`, `v` parent-of-origin | | "each inherited from a different parent $u \in \{m,p\}$ (maternal or paternal, respectively)"; "we also use the index $v \in \{m,p\}$" | index | L251-L252 | haplotype 0 = maternal, 1 = paternal |
| S12 | `G_{ik}^{(m)}, G_{ik}^{(p)}`, haploid alternate allele counts | | "Each allele is either the reference allele (coded as a $0$) or the alternate allele ($1$)." `\in \{0,1\}` | allele RV | L253-L254 | yes: `genome.haplotypes(individuals, sites)` |
| S13 | `M` | | number of biallelic variants, `M \in \mathbb{Z}_{>0}` (inside Biallelic) | population parameter | L256 | `GenomeMap.n_sites` (all sites) or the causal count `n_causal`; which one psgw means is a mapping decision (Part 5, V6) |
| S14 | `f_g^{(k)}` | | "each variant's effect", `f_g(\Ginfo_i) \;=\; \sum_{k=1}^{M} f_g^{(k)}(G_{ik}^{(m)},G_{ik}^{(p)})` | function | `eq:additivity` L268-L270 | the per-site term of the `Additive` component |
| S15 | `G_{ik}`, genotype | | `G_{ik} \;:=\; G_{ik}^{(m)} + G_{ik}^{(p)}`, `\in \{0,1,2\}` | genotype RV | `eq:genotype` L274-L277 | yes: `genome.genotypes`, `cohort.genotypes.dosages()` |
| S16 | `\beta_k`, effect size | | "the variant's causal \textbf{effect size} $\beta_k \in \R$"; `f_g^{(k)}\big(G_{ik}^{(m)}, G_{ik}^{(p)}\big) \;=\; \beta_k\, G_{ik}`. "A variant is causal if and only if $\beta_k \neq 0$." | site parameter | L278, `eq:linearity` L282-L284, L288 | yes: `realized.effects(trait, component)` (per-allele `b`), `Truth.effects_A[trait]`; `b_j` equals `\beta_k` because the component is `\sum_j b_j (x_{ij} - 2p_{0j})` |
| S17 | breeding value | | "the genetic value can also be called a \emph{breeding value}, although we stick to the former term" | term | L289 | |

### Section 1.2, Variables (L291)

| ID | Symbol / term | Macro | Definition | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S18 | `p_k`, allele frequency | | `p_k \;:=\; \E[G_{ik}^{(u)}] \qquad \text{for } u \in \{m, p\}`, `p_k \in (0,1)`; "the expected allele of an individual" | site parameter | `eq:allele-freq` L294-L297 | partial: `pop.p0` (realized founder frequency) is the only fixed per-site frequency; `founders` spec `afs` draws it. Which is `p_k` is a decision (Part 5, V1) |
| S19 | `q_k` | | `q_k := 1 - p_k`; `\Var[G_{ik}^{(u)}] = p_k q_k` | site parameter | L299 | derivable |
| S20 | `x_{ik}^{(u)}`, centered allele | | `x_{ik}^{(u)} \;:=\; G_{ik}^{(u)} - p_k`, `\in (-1,1)` | allele RV | `eq:centered-allele` L303 | derivable: haplotypes minus `p0` |
| S21 | `x_{ik}`, centered genotype | | `x_{ik} \;:=\; x_{ik}^{(m)} + x_{ik}^{(p)} \;=\; G_{ik} - 2 p_k`, `\in (-2,2)` | genotype RV | `eq:centered-genotype` L304 | derivable: dosage minus `2 p0`; `GenotypeView.blocks(standardize=False)` gives raw dosages |
| S22 | `\tilde{x}_{ik}^{(u)}`, `\tilde{x}_{ik}`, standardized allele and genotype | | `\tilde{x}_{ik}^{(u)} \;:=\; \frac{x_{ik}^{(u)}}{\sqrt{2 p_k q_k}}`, `\tilde{x}_{ik} \;:=\; \frac{x_{ik}}{\sqrt{2 p_k q_k}}`; "Standardized alleles always have a variance of $\Var[\tilde{x}_{ik}^{(u)}] = \tfrac12$." | allele / genotype RV | `eq:standardized` L309-L313, L315 | partial: `GenotypeView.blocks(standardize=True)` standardizes by the **in-sample** frequency, not `p0` or `p_k` |
| S23 | `\tilde{\beta}_k`, standardized effect size | | `\tilde{\beta}_k \;:=\; \beta_k \sqrt{2 p_k q_k}` | site parameter | `eq:standardized-effect` L316-L319 | derivable from `effects` and `p0` (`measure.py` uses `p0` for standardized effects) |
| S24 | `g_i` as a sum | | `g_i = \sum_{k=1}^{M} \beta_k\, x_{ik} = \sum_{k=1}^{M} \tilde{\beta}_k\, \tilde{x}_{ik}` | identity | `eq:genetic-value` L322-L329 | holds by construction for the `Additive` value |
| S25 | `\bbeta` | `\bbeta` | "the effect size of variants, $\bbeta$" (the vector) | site parameter vector | L332 | yes, as S16 |
| S26 | `\mathbf{e}` | | "the environment that the population exists in, which we encode in $\mathbf{e}$" (only use of bold `e`) | info (environment) | L339 | n/a |
| S27 | `\Binfo_k`, functional information | `\Binfo` = `\mathcal{B}` | "the biological and trait-relevant properties of the variant that inform its effect size"; at L403 and in `tab:info-categories` the category is called "biological ($\Binfo$)" | info category, per site | L348 | no: effects are drawn directly; `Additive(sites=...)` (a candidate mask) is the nearest analog |
| S28 | `\fbeta` | `\fbeta` = `f_\beta^{(y)}` | "a deterministic and trait-specific function, $\fbeta$, of its functional information" | function | L351, L357 | no |
| S29 | `\delta_k`, sign indicator | | "a sign indicator $\delta_k \in \{-1, 1\}$ that depends on how its alleles are encoded"; `\beta_k \;:=\; \delta_k \sqrt{\fbeta(\Binfo_k)}`; `\beta^2_k \;=\; \fbeta(\Binfo_k)` | site parameter | L351, `eq:effect-size-function` L353-L355, L369 | derivable: `sign(b)` |
| S30 | `\mathbf{G}_{k}` | | "individual genotypes $\mathbf{G}_{k}$" (genotypes at variant `k`) | site vector of genotype RVs | L374 | yes |
| S31 | `V_A`, additive (genetic) variance | | `V_A \;:=\; \Var\big[g_i \mid \Ginfo, \bbeta\big]`, `V_A \in \R_{\geq 0}`; "the variance of the genetic value $g_i$ of a random individual $i$ from the population" | population parameter | `eq:additive-variance` L377-L381 | yes: `Truth.var_A[trait]` = Var(`A_total`), `am_quantities(...).V_A`; also `genic` (`\sum 2 p_0 q_0 b^2`) at `p0` or current frequencies |
| S32 | `V_E`, environmental variance | | `V_E \;:=\; \Var[e_i \mid \Einfo]` | population parameter | `eq:environmental-variance` L382-L385 | yes: `am_quantities(...).V_E` = Var(`y - A_total`); per component in `Truth.var` |
| S33 | `V_Y`, phenotypic variance | | `V_Y \;:=\; \Var[y_i \mid \Ginfo, \bbeta, \Einfo]` | population parameter | `eq:phenotypic-variance` L386-L389 | yes: `Truth.var_y`, `am_quantities(...).V_Y` |
| S34 | `h^2`, heritability (narrow-sense) | | `h^2 \;:=\; \frac{V_A}{V_Y}`, `h^2 \in [0,1]` | population parameter | `eq:heritability` L390-L393, L399 | yes: `Truth.h2[trait]` (Var(`A_total`)/Var(latent)), `am_quantities(...).h2`, `h2_cov_free` |

### Section 1.3, Pedigrees and paths (`sec:pedpath`, L402)

| ID | Symbol / term | Macro | Definition | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S35 | `\Pinfo`, pedigree | `\Pinfo` = `\mathcal{P}` | "describes familial relations between individuals in a population"; "a graph composed of nodes and edges, where each node represents an individual" | info category / graph | L404-L405 | yes: `Individuals.mother/father`, `Unions`, `pop.pedigree` (`Pedigree`) |
| S36 | mate pairs; mating edge | | "Individuals in a population may form pairs, such as to produce offspring, which we call \textbf{mate} pairs." Non-offspring-producing pairs formed by the same process are mates; no monogamy assumed; "represented by an undirected edge" | graph object | L412-L415 | yes: `Unions` rows (childless unions kept), `Pedigree.mates(i)` |
| S37 | mating graph | | "The pedigree constrained to just nodes and mating edges" | graph object | L416 | yes: `Pedigree` mate graph (CSR) |
| S38 | meiosis; meiotic edge; meiosis graph | | "here we use it to describe the transmission of alleles from parent to offspring"; "a directed edge in the pedigree pointing from parent to offspring"; meiosis graph = nodes and meiotic edges | graph object | L419-L422 | yes: `mother`/`father` arrays, `Pedigree.offspring` |
| S39 | `t`, generation | | "partitioned into generations indexed by $t \in \mathbb{Z}$" (in Discrete-generations) | index | L432 | yes: `Individuals.generation` |
| S40 | run; cycle; forest; tree | | "A \emph{run} of edges is a sequence of edges in which each edge begins at the node where the previous one ends."; cycle, forest, tree defined in No-mating-loops | graph terms | L438, L442-L443 | |
| S41 | `\Mu(i,j)`, mating chain | `\Mu` = `\overleftrightarrow{\mathcal{M}}` | "For $i \neq j$ in the same tree, the \emph{mating chain} $\Mu(i,j)$ is that unique run of edges connecting them, read as the ordered list of individuals it passes through" | pair, pedigree | L449 | partial: only inside `Pedigree.paths` / `relate` (at most one mating chain per path, `max_mating=6`) |
| S42 | `\dmu_{ij}`, mating distance | `\dmu` = `d^{(\mathcal{M})}` | `\dmu_{ij} \;:=\; \big|\Mu(i,j)\big| - 1`, `\in \mathbb{Z}_{\geq 0} \cup \{\infty\}`; `\dmu_{ii} = 0`, `\infty` across trees | pair, pedigree | `eq:mating-dist` L450-L454 | partial: `N_mu` of a `PathSignature` mating chain; no general pairwise function |
| S43 | `t_i` | | "the generation that an individual $i$ belongs to" | individual attribute | L481 | yes: `Individuals.generation` |
| S44 | `m(i)`, `p(i)` | | "the two parents, mother and father, of an individual $i$" | function (individual to individual) | L482 | yes: `Individuals.mother/father`, `Pedigree.parents(i)` |
| S45 | ancestor, descendant, lineal relatives | | "If a directed run leads from $j$ to $i$, then $j$ is an \textbf{ancestor} of $i$, $i$ is a \textbf{descendant} of $j$, and the two are \textbf{lineal relatives} to each other." | pair relation | L483 | yes: `Pedigree.ancestors/descendants`, `relatives.lineal(ped, depth)` |
| S46 | `\Lin(j,i)`, lineal chain | `\Lin` = `\overrightarrow{\mathcal{L}}` | "a directed run from $j$ (the source) to $i$ (the sink), read as the ordered list of individuals it passes through" | pair, pedigree | L485 | yes: `Pedigree.lineal_paths` |
| S47 | `\dlin_{ij}`, lineal distance | `\dlin` = `d^{(\mathcal{L})}` | `\dlin_{ij} \;:=\; \big|\Lin(j,i)\big| - 1 \;=\; \big|\, t_i - t_j \,\big|`; `\dlin_{ii} = 0`, `\infty` if not lineal relatives | pair, pedigree | `eq:lineal-dist` L486-L491 | derivable |
| S48 | `\PedPath(i,j)`, pedigree path; probands | `\PedPath` = `\overleftrightarrow{\mathbf{P}}` | "a sequence of chains, alternating between lineal and mating, in which each chain shares an end individual with the next. The first chain has an end at $i$, the last has an end at $j$, and no individual is visited twice across the entire pedigree path." | pair, pedigree | L495-L498 | partial: `population.pedigree.Path` / `Pedigree.paths` (at most one mating chain; the document's own example `fig:path-example` has two) |
| S49 | chain digraph; out-degree `N_o`; in-degree | | nodes are chains, edges join lineal and mating chains, "directed such that the older chain points to the younger chain"; `N_o \in \{0,1,2\}`; constraint L504-L505 that a mating chain with an out-edge contains both parents of the second-oldest individual of the lineal chain it points to | graph object; per chain integer | L499-L505 | partial: `PathSignature.sum_N_o`, `mating_chains` = ((`N_mu`, `N_o`), ...) |
| S50 | dominant path | | "the single best pedigree path at condensing the information of the pedigree regarding two individuals. The exact meaning of ``best'' depends on the specific applications discussed later" | pair, pedigree | L531-L534 | partial: `Relationship.dominant` (largest-covariance path when parameters are given, else the label path) |

### Section 1.4, Transmission (`sec:transmission`, L536)

| ID | Symbol / term | Macro | Definition | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S51 | `\Tinfo`, transmission | `\Tinfo` = `\mathcal{T}` | "catalogs which parental alleles were inherited by each individual in the population" | info category | L537 | yes: the store's per-generation transmission records (`store.transmission(g)`) |
| S52 | `u(i)` | | "parent $u(i)$" of `i` on side `u` (used in Segregation) | function | L558 | yes: mother for `u = m`, father for `u = p` |
| S53 | `T^{(u)}_{ik}`, transmission indicator | | "an indicator variable for whether the maternally-inherited ($1$) or paternally-inherited ($0$) allele of parent $u(i)$ was transmitted to $i$", `\in \{0,1\}`; `x^{(u)}_{ik} \;:=\; T^{(u)}_{ik}\, x^{(m)}_{u(i),k} \;+\; \big(1 - T^{(u)}_{ik}\big)\, x^{(p)}_{u(i),k}` | allele RV (per meiosis and site) | L562, `eq:segregation` L559-L561 | derivable: `Transmission.strand(ticks)` / `UnlinkedTransmission.strand(n_sites)` give the copied parental haplotype per gamete and site (gamete `2j` maternal, `2j+1` paternal); **`T = 1 - strand`** (psgs strand 0 = parent's maternal haplotype, psgw `T = 1` = maternal) |
| S54 | conditional mean of a transmitted allele | | `\E[x^{(u)}_{ik} \mid x^{(m)}_{u(i),k}, x^{(p)}_{u(i),k}] \;=\; \tfrac12 (x^{(m)}_{u(i),k} + x^{(p)}_{u(i),k}) \;=\; \tfrac12 x_{u(i),k} \;=\; \E[x^{(u)}_{ik} \mid x_{u(i),k} ]` | claim | L576-L579 (unlabeled) | |
| S55 | `x^{\perp(u)}_{ik}`, segregation residual (allele) | | `x^{(u)}_{ik} \;=\; \tfrac12 x_{u(i),k} + x^{\perp(u)}_{ik}`; `x^{\perp(u)}_{ik} \;=\; \big(T^{(u)}_{ik} - \tfrac12\big)\big(x^{(m)}_{u(i),k} - x^{(p)}_{u(i),k}\big)`; "uncorrelated with the parental genotype, it is not independent of it" | allele RV | `eq:allele-transmit-resid` L582-L584, `eq:allele-transmit-T` L587-L589 | derivable from haplotypes of child and parent |
| S56 | `x^{\perp}_{ik}`, genotype segregation residual | | `x^{\perp}_{ik} \;:=\; x^{\perp(m)}_{ik} + x^{\perp(p)}_{ik}`; `x_{ik} = \tfrac12 x_{m(i),k} + \tfrac12 x_{p(i),k} + x^{\perp}_{ik}` | genotype RV | `eq:genotype-transmit` L594-L601 | derivable from genotypes of child and parents |
| S57 | `g^{\perp}_i`, genetic segregation residual | | `g^{\perp}_i \;:=\; \sum_{k=1}^{M} \beta_k\, x^{\perp}_{ik}`; `g_i = \tfrac12 g_{m(i)} + \tfrac12 g_{p(i)} + g^{\perp}_i` | individual RV | `eq:g-transmit` L607-L614 | yes for its variance: `segregation_variance(pop, trait)` = Var(`g_o - (g_m + g_f)/2`); per individual derivable from `A_total` |

### Section 1.5, Identity-by-state (`sec:ibs`, L618)

| ID | Symbol / term | Macro | Definition | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S58 | `\IBS(G^{(u)}_{ik}, G^{(v)}_{jk})` | `\IBS` | `1` if `G^{(u)}_{ik} = G^{(v)}_{jk}` else `0`; `= 1 - \big(G^{(u)}_{ik} - G^{(v)}_{jk}\big)^2` | allele pair | `eq:ibs` L620-L630 | derivable from haplotypes |
| S59 | `\overline{\IBS}_{ij}`, IBS proportion | | `\overline{\IBS}_{ij} \;:=\; \frac{1}{4M} \sum_{k=1}^{M} \sum_{u,v \in \{m,p\}} \IBS\big(G^{(u)}_{ik}, G^{(v)}_{jk}\big)` | pair, realized | `eq:ibs-proportion` L632-L635 | derivable |
| S60 | `A_{ij}`, genotypic similarity | | `A_{ij} \;:=\; \frac{1}{M} \sum_{k=1}^{M} \tilde{x}_{ik} \tilde{x}_{jk}`, `A_{ij} \in \R`; allele form `\frac{1}{M} \sum_{k=1}^{M} \sum_{u,v \in \{m,p\}} \tilde{x}^{(u)}_{ik}\, \tilde{x}^{(v)}_{jk}` | pair, realized | `eq:grm` L638-L641, `eq:grm-alleles` L644-L650 | partial: `cohort.grm()` / `grm(view)` standardizes with **in-sample** `p` and drops monomorphic sites; psgw uses `p_k` and all `M` variants |
| S61 | `\bA`, GRM | `\bA` | "The matrix $\bA$ defined for all $i,j$ pairs is called the \textbf{genetic relationship matrix (GRM)}." | matrix | L652 | partial, as S60 |
| S62 | `M_T`, genotyped variants | | "$k \in \{1 , ... , M_T\}$ index all the genotyped variants, where $M_T \leq M$" | population parameter | L655 | `grm(view.subset(sites=...))` |
| S63 | `\widehat{A}_{ij}` | | `\widehat{A}_{ij} \;:=\; \frac{1}{M_T} \sum_{k=1}^{M_T} \tilde{x}_{ik} \tilde{x}_{jk}`, "an estimate of the true genotypic similarity" | pair, realized | `eq:grm-hat` L656-L659 | partial, as S60 |

### Section 1.6, Identity-by-descent (`sec:ibd`, L664)

| ID | Symbol / term | Macro | Definition | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S64 | coalescence graph | | "the allele-level version of the meiosis graph, where each allele is a node and directed edges represent parent-to-offspring transmission" (per variant) | graph object | L669-L670 | derivable from the strand records |
| S65 | `\Tchain^{(t)}(a)`, transmission chain | `\Tchain` = `\overrightarrow{T}` | "a directed run in the coalescence graph, starting from an ancestral allele (the source) and ending at a descendant allele (the sink)"; "the unique transmission chain whose sink is allele $a$ and whose source is $a$'s ancestral allele in generation $t$, where $t \leq t_a$" | allele-level object | L672-L674 | partial: `genome.origin(individuals, sites)` gives the chain's founder source (`t` = 0); intermediate alleles derivable from strand records |
| S66 | `t_a` | | generation of allele `a` (used, not defined) | allele attribute | L673 | the carrier's generation |
| S67 | `\Cpath(a,b)`, coalescence path; coalescence point; `\|\Cpath(a,b)\|` | `\Cpath` = `\overleftrightarrow{T}` | "a pair of transmission chains, one with sink $a$ and one with sink $b$, that have the same source and share no other allele"; "The common source is the \emph{coalescence point} of $a$ and $b$, and the length of the path, $\|\Cpath(a,b)\|$, is the total number of meioses on its two chains." | allele pair | L678-L681 | no (only the founder source via `origin`) |
| S68 | polymorphic | | "we restrict our analyses to \textbf{polymorphic} sites (implied by $p_k \in (0,1)$" | term | L687 | psgs keeps monomorphic sites; `grm` drops them |
| S69 | recent coalescence graph; `t_B`, baseline generation; recent coalescence path | | "the coalescence graph restricted to alleles that are not older than some \emph{baseline generation}, $t_B \in \mathbb{Z}$ (i.e., $t \geq t_B$)" | graph object; index | L694-L695 | partial: psgs IBD is "IBD since the founders", i.e., `t_B` = generation 0 only; expected kinship accepts `base_generation=` |
| S70 | IBD | `\IBD` | "Two alleles are said to be \textbf{identical-by-descent (IBD)} if they \emph{recently coalesce}." "Alleles are considered to be IBD with themselves." | allele pair | L704-L706 | yes at `t_B = 0`: equal `origin` founder id |
| S71 | founder alleles (in Outbred-founders) | | "alleles of the baseline generation $t_B$ (called founder alleles)" | allele | L710 | founder haplotypes (`FounderHaplotypes`) |
| S72 | `\Theta_{ij}`, coefficient of kinship; `\Theta^{(uv)}_{ijk}`, allele-specific kinship (IBD state) | | `\Theta_{ij} \in [0,1]` "the proportion of allele pairs between the two that are IBD"; `\Theta^{(uv)}_{ijk} \;:=\; \IBD(G^{(u)}_{ik},G^{(v)}_{jk})`, `\in \{0,1\}`; `\Theta_{ij} \;:=\; \frac{1}{4M} \sum_{k=1}^{M} \sum_{u,v \in \{m,p\}} \Theta^{(uv)}_{ijk}` | pair, realized; allele pair | L719-L729, `eq:allele-kinship-def`, `eq:kinship` | `\Theta^{(uv)}_{ijk}` derivable from `origin`; `\Theta_{ij}`: partial, `ibd_sharing(...).kinship` is **length-weighted in cM** (mosaic store), psgw averages over the `M` sites; on an unlinked map use a dense store with `track_origin=True` and average `origin` matches |
| S73 | `\pi_{ij}`, coefficient of relatedness | | `\pi_{ij} \;:=\; 2\Theta_{ij}`, `\pi_{ij} \in [0,2]` | pair, realized | `eq:relatedness` L732-L735 | as S72 |
| S74 | inbreeding; recent common ancestor | | "\textbf{Inbreeding} is when a genotype's two alleles recently coalesce, implying that the parents of the proband have a \emph{recent common ancestor} (not younger than $t\geq t_B$)." | term | L737 | |
| S75 | `f_i`, coefficient of inbreeding; `f_{ik}` | | `f_i \;:=\; \pi_{ii} - 1 \;=\; 2\Theta_{ii} - 1 = \frac{1}{M} \sum_{k=1}^{M} \Theta^{(mp)}_{iik}`, `f_i \in [0,1]`; `f_{ik} := \Theta^{(mp)}_{iik} \in \{0,1\}` | individual, realized; genotype-level | `eq:inbreeding` L738-L748 | derivable: `origin(i)` haplotype 0 vs 1 match; expected version `Pedigree.inbreeding` (S80) |
| S76 | outbred (genotype, individual, pedigree) | | "A genotype is outbred if its two alleles are not IBD, an individual is outbred if all of its genotypes are outbred, and a pedigree is outbred if all of its individuals are outbred." | predicate | L750-L751 | derivable |
| S77 | path analysis; path diagram | | "a powerful tool for determining the covariance between variables given a causal model, represented by a directed graph called a \textbf{path diagram}" | term | L758 | pathMgr, not psgs |
| S78 | `\mathring{x}`, `\mathring{x}^{(u)}_{ik}`, founder alleles; founders | | "the alleles possessed by the baseline generation (i.e., \textbf{founders}) that are transmitted down the pedigree"; `\mathring{x}_{ik}^{(u)}` "references the specific founder allele that individual $i$'s $u$-sided allele at variant $k$ is ultimately inherited from"; `\mathring{x}^{(u)}_{ik} = \tfrac12 \mathring{x}^{(m)}_{u(i),k} + \tfrac12 \mathring{x}^{(p)}_{u(i),k} + \mathring{x}^{\perp(u)}_{ik}` | allele RV | L760-L774, `eq:founder-transmit` L767-L773 | derivable: `origin()` founder id, its allele from `FounderHaplotypes` |
| S79 | `\widehat\Theta^{(uv)}_{ij}`, expected IBD state given the pedigree | | `\widehat\Theta^{(uv)}_{ij} \;:=\; \E\big[\Theta^{(uv)}_{ijk} \;\big|\; \Pinfo\big] = \Corr\big[\mathring{x}_{ik}^{(u)}, \mathring{x}_{jk}^{(v)} \;\big|\; \Pinfo\big]` | pair, pedigree (per allele side) | `eq:allele-kinship` L796-L807 | no (psgs kinship is not split by parent-of-origin) |
| S80 | `\widehat\Theta_{ij}`, `\widehat{f}_i` | | `\widehat\Theta_{ij} \;=\; \E[\Theta_{ij} \mid \Pinfo] \;=\; \frac14 \sum_{u,v} \widehat\Theta^{(uv)}_{ij}`; `\widehat{f}_i \;=\; \E[f_i \mid \Pinfo] \;=\; \widehat\Theta^{(mp)}_{ii} \;=\; \widehat\Theta_{m(i)p(i)}` | pair, pedigree; individual, pedigree | `eq:kinship-hat` L815, `eq:inbreeding-hat` L816 | yes: `Pedigree.kinship(a, b, base_generation=)`, `Pedigree.inbreeding`, `kinship_matrix`, `cohort pedigree_kinship` (`base_generation` plays `t_B`) |
| S81 | "random allele" | | "a \emph{random} allele of an individual means averaging over their two alleles" | term | L850 | |
| S82 | focal allele | | the sink allele of a transmission chain | term | L897 | |
| S83 | `\Tset^{(t)}`, possible transmission chains | `\Tset` = `\overrightarrow{\mathbb{T}}` | `\Tset^{(t)}\big(\mathring{x}_i^{(u)}\big) \;:=\; \{m,p\}^{t_i - t}`; "a property of pedigree information, not transmission information" | set (pedigree) | `eq:possible-tchains` L899-L905 | no |
| S84 | `\Cset^{(t)}`, `\Cset`, `\Cset(i,j)`, possible coalescence paths | `\Cset` = `\overleftrightarrow{\mathbb{T}}` | pairs of possible transmission chains "that have the same source and share no other allele"; union over `t_B \leq t \leq \min(t_i, t_j)`; `\Cset(i,j) \;:=\; \bigsqcup_{u,v \in \{m,p\}} \Cset\big(\mathring{x}_i^{(u)}, \mathring{x}_j^{(v)}\big)` (disjoint union) | set (pedigree) | `eq:possible-cpaths` L910-L922, `eq:possible-cpaths-ind` L924-L929 | no (`make_figures.py::_ibd_cpath_sum` implements it in psgw) |
| S85 | well-behaved pedigree | | "somewhat arbitrary and follows from wanting simpler formulae"; requires Outbred-founders, Unrelated-mates and Max-MRCAs | predicate | L953-L955 | no |
| S86 | `\hat{t}_{ij}` | | "the most recent generation for which there is a recent common ancestor of $i$ and $j$" | pair, pedigree | L960 | no (derivable from `Pedigree.ancestors`) |
| S87 | `\widehat{\mathcal{A}}_{ij}`, MRCAs | | "the set of generation-$\hat{t}_{ij}$ common ancestors of $i$ and $j$"; `\{j\}` if `j` is an ancestor of `i`; `\widehat{\mathcal{A}}_{ii} = \{i\}` | set (pedigree) | L961-L962 | no (derivable) |
| S88 | half-relatives; full-relatives | | `\|\widehat{\mathcal{A}}_{ij}\|` = 1 for "\textbf{half-relatives} or lineal relatives", 2 for "\textbf{full-relatives}" (inside Max-MRCAs) | pair class | L969-L970 | partial: named classes in `population/relatives.py` (full/half siblings, cousins, avuncular, ...) |
| S89 | transmission-state vector `(u_{\hat{t}_{ij}}, \dots, u_{t_i})` | | "Each entry $u_t$ is the transmission state of the meiosis inherited by the generation-$t$ individual on the chain" | pedigree object | L980-L982 | no |
| S90 | `\|\Cpath(i,j)\|` | | `\|\Cpath(i,j)\| \;:=\; (t_i - \hat{t}_{ij}) + (t_j - \hat{t}_{ij})` "for all $\Cpath(i,j) \in \Cset(i,j)$" | pair, pedigree | `eq:cpath-length` L1025-L1028 | no |
| S91 | `\ddeg_{ij}`, genetic degree | `\ddeg` = `d^{(\Theta)}` | `\|\Cpath(i,j)\| - 1` (full-relatives), `\|\Cpath(i,j)\|` (half or lineal), `\infty` (unrelated); `\ddeg_{ij} \in \R_{\geq 0} \cup \{\infty\}`; also `\ddeg_{ij} \;=\; -\log_2\!\big(\widehat\Theta_{ij}\big) - 1 \;=\; -\log_2 (\widehat\pi_{ij})`. Appendix A (L1802) defines it as "$-\log_2 \widehat\pi_{ij}$", and `fig:fractional-degree` gives a non-integer value | pair, pedigree | `eq:genetic-degree` L1037-L1045, `eq:degree-kinship` L1051-L1054 | derivable: `-log2(2 * Pedigree.kinship)` |
| S92 | `\widehat\pi_{ij}` | | `\widehat\pi_{ij} = 2\widehat\Theta_{ij}` | pair, pedigree | L1050 | yes: `2 * Pedigree.kinship` |

`tab:info-categories` (L1059-L1079) and `tab:info-flow` (L1085-L1105) summarize the six
categories and which category "directly affects" which; they introduce no symbols.

### Section 2, Additive genetics under random mating (`sec:random-mating`, L1107)

| ID | Symbol / term | Macro | Definition | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S93 | fitness | | "The probability of an individual mating (and producing offspring, i.e., their \textbf{fitness})" | individual attribute | L1150 | `Offspring(fertility=...)` |
| S94 | random mating | | (Random-mating box, Part 2 A21) | term | L1157 | `Mating(assortment=None)` |
| S95 | `\mathcal{M}` (set of mating individuals) | | "Using $\mathcal{M}$ to denote the set of all individuals in a generation that mate" | set | L1161 | derivable from `Unions` |
| S96 | `N_e`, effective population size | | "half the inverse of the probability of two alleles chosen at random from different individuals of the same generation being IBD": `\E\big[\IBD(x^{(u)}_{ik}, x^{(v)}_{jk})\big] \;=\; \frac{1}{2 N_e} \qquad (i \neq j)`, `N_e \in \R_{>0}` | generation parameter (written without `t`) | L1186-L1187 | no: no estimator of the realized IBD probability between random non-identical members of a generation (Part 5, G2) |
| S97 | `\Iinfo_{ij}` | `\Iinfo` = `\mathcal{I}` | "a shorthand for any information about a pair" | placeholder | L1217 | n/a |
| S98 | `\mathbf{G}`, `\bX` genotype matrices | `\bX` | "their genotype matrix, $\mathbf{G}$ (non-centered) and $\bX$ (centered), for $M$ genotyped variants, which include all causal variants for the trait of interest" | matrix | L1227 | yes: `cohort.genotypes` (`GenotypeView.dosages`) |
| S99 | `\mathbf{G}_i`, `\mathbf{G}^{(u)}_i` | | an individual's genotypes and alleles (inside GE-joint-indep boxes) | vector | L1233, L1239 | yes |
| S100 | `\sigma_\beta^2`; `\alpha` | | `\E\big[\beta_k^2 \mid p_k\big] \;=\; \sigma_\beta^2 \, \big[2p_k q_k\big]^{\alpha}`, `\sigma_\beta^2 \in \R_{>0}`, `\alpha \in \R` | population parameter | L1266-L1267 | spec: `Additive(var=..., alpha=...)`; with `calibrate="genic"` and all sites causal, `\sigma_\beta^2 = \mathrm{var}/M` in expectation |
| S101 | second-order exchangeable | | "their pairwise joint distributions are identical up to the second moment" | term | L1317 | |
| S102 | `\E[V_A]` | | `\E[V_A] = \E\Big[\Var\big[g_i \mid \bX, \bbeta\big]\Big] \approx M \sigma_\beta^2` | population parameter | `eq:additive-variance-effects` L1323-L1334 | derivable over replicates |
| S103 | `\kappa`; `\bar{\ell}` (inside Many-variants) | | `\kappa := \E[\tilde{\beta}_k^4]/\sigma_\beta^4`; `\bar{\ell} \;:=\; \frac{1}{M}\sum_{k}\sum_{k'} \Corr[x_{ik}, x_{ik'} \mid \bX]^2`, "the mean linkage disequilibrium (LD) score" | population parameter | L1348-L1350 | `\kappa`: derivable (`AMMeasurements.sum_beta4`, `M_e`); `\bar\ell`: partial (`ld_scores` uses a cM window, psgw sums over all variant pairs) |

### Section 2.1.1, Mating model, do-not-edit draft (block M, L1123-L1147, not in force)

| ID | Symbol | Text (verbatim) | Where |
|---|---|---|---|
| M1 | mating model | "a mathematical description of how individuals in the population are paired up and how many offspring they produce" | L1129 |
| M2 | mating rounds `n` | "For a mating round $n \in \{1, 2, ...\}$" (sentence unfinished) | L1133-L1134 |
| M3 | `\mathcal{M}(i)`, `\|\mathcal{M}(i)\|` | "the set of individuals that have mated with $i$" | L1136-L1137 |
| M4 | `\mathbf{ \delta}^{\mathcal{(M)}}` | "the probability mass function of the number of mates $n$ an individual in the population has" | L1138 |
| M5 | `\mathbb{M}`, mating tensor | "element $\mathbb{M}_{i,j,n}$ denotes whether $i$ and $j$ are each other's $n$th mate" | L1140-L1145 |

psgs analogs: matching rounds (`Unions.round`, `Partners.q`), `Partners.from_pmf`. Not part of
the in-force document.

### Section 3, Additive genetics under assortative mating (`sec:am`, L1467)

| ID | Symbol / term | Macro | Definition | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S104 | `\rho_y`, strength of assortative mating | | `\Corr[\,y_m, y_p\,] = \rho_y` (in Primary-AM); "it is referred to as the \emph{strength} of assortative mating"; "$\rho_y$ does not change across generations" | population parameter (generation-invariant) | L1475, L1482, L1500 | spec `Assortment(on=trait, r=...)`; realized: `mate_correlations(...).rho_y` (pooled and per round) |
| S105 | `\rho_g` | | "the induced correlation between mates' genetic values: $ \Corr[\,g_m, g_p\,] = \rho_g $" | generation parameter | L1480-L1481 | yes: `mate_correlations(...).rho_g` (of `A_total`) |
| S106 | convergence | | "two mates' phenotypic values become more similar after mating" | term | L1484 | n/a (values are fixed at birth) |
| S107 | `(t)`, `(\mathrm{eq})` superscripts; `\rhogt`, `\VAt` | `\rhogt`, `\VAt`, `\VAeq`, ... | "Parameters that are time-varying due to the dynamics of assortative mating will contain a $(t)$ superscript"; equilibrium "denote[d] ... using the superscript $(\mathrm{eq})$"; AM starts at `t=0` from a randomly mating population | generation parameter | L1498-L1501 | yes per generation: `am_quantities(pop, trait, generation=g)`, `compare_trajectory` |
| S108 | `\VAo`, `\VYo`, `\hsqo` | `\VAo` = `V_A^{(0)}` | used from `tab:am-pair-within` on; not defined in prose (macros.sty: "additive variance in the base population"); L1661: "Compared with $\VAo = \sum_k 2 p_k q_k \beta_k^2$" | population parameter | L1537, L1587, L1661 | yes: generation-0 `V_A` or `Truth.genic` at `p0` (which one is a decision, Part 5, V3) |
| S109 | co-path | | "the \emph{co-path} edge in a path diagram, which is used to convey matching between variables"; Appendix B: "covariance attributable to \emph{matching}" | path-diagram edge | L1512, L1885 | n/a (pathMgr) |
| S110 | `D^{(t)}_{k/l}`, non-gametic disequilibrium coefficient | | `D^{(t)}_{k/l} \;:=\; \Cov\big[x^{(m)}_{ik},\, x^{(p)}_{il}\big]`; "Since mothers and fathers are exchangeable under \assumptionid{Primary-AM}, swapping $m$ and $p$ does not change the covariance" | site-pair generation parameter | `eq:D-nongametic` L1599-L1603 | partial: `am_quantities` gives the diagonal summaries `sum_beta2_a`, `mean_a_kk`, `max_abs_a_kk` (from the maternal-paternal allele covariance at causal sites, standardized); off-diagonal `k \neq l`: derivable from haplotypes, no function |
| S111 | `D^{(t)}_{kl}`, gametic disequilibrium coefficient | | `D^{(t)}_{kl} \;:=\; \Cov\big[x^{(u)}_{ik},\, x^{(u)}_{il}\big]`, `D^{(t)}_{kk} \;=\; p_k q_k \qquad \text{for all } t` | site-pair generation parameter | `eq:D-gametic` L1605-L1611 | no function; derivable from haplotypes |
| S112 | Hardy--Weinberg disequilibrium coefficient | | "$D^{(t)}_{k/k} = \Cov\big[x^{(m)}_{ik},\, x^{(p)}_{ik}\big]$, is what they call the \textbf{Hardy--Weinberg disequilibrium coefficient}" | site generation parameter | L1628 | partial, as S110 (`a_kk` = standardized `D_{k/k}`) |
| S113 | `\gamma^{(t)}_k`, allelic marginal effect size | | `\gamma^{(t)}_k \;:=\; \frac{\Cov\big[\,x^{(u)}_{ik},\, y_i\,\big]}{\Var\big[\,x^{(u)}_{ik}\,\big]}`, "the slope from regressing the phenotype of an individual on one of their alleles" | site generation parameter | `eq:gamma-def` L1631-L1634 | partial: `cohort.gwas(trait)` gives genotype-dosage slopes `\Cov[x_k, y]/\Var[x_k]` with in-sample centering, not the allele slope; derivable from haplotypes and `y` |
| S114 | `\VYt`, `\hsqt` | `\VYt`, `\hsqt` | `\VYt = \VAt + V_E`; `\hsqt \;:=\; \frac{\VAt}{\VYt}` | generation parameter | L1664, `eq:hsq-t` L1666-L1671 | yes per generation |
| S115 | `x^{\perp(u)\;(t+1)}_{ik}`, `x^{\perp\;(t+1)}_{ik}` | | the segregation residuals of S55, S56 with "our temporary use of the $(t+1)$ superscript" | allele / genotype RV | L1690-L1707 | derivable (no allele-level function) |

### Appendices

| ID | Symbol / term | Definition | Where | psgs today |
|---|---|---|---|---|
| S116 | directed edge; bidirected edge; disturbance `\epsilon_b`; self-loop | "if the arrows into $b$ give $b = c_1 a_1 + \cdots + c_k a_k + \epsilon_b$, then $\epsilon_b$ is $b$'s disturbance"; self-loop "is $\Var[\epsilon_a]$" | L1880-L1884 | n/a (pathMgr) |
| S117 | valid chain (Wright) | "a route through a path diagram allowed by Wright's tracing rules; unrelated to the chains above" | L1851, L1904-L1910 | n/a |
| S118 | `\mu`, co-path coefficient | `\mu \;:=\; \frac{\rho}{\sqrt{\Var[a']\,\Var[b']}}`; "a co-path with coefficient $\mu$ contributes $\Cov[a',b'] = \mu\,\Var[a']\,\Var[b']$" | `eq:copath-mu` L1925-L1931 | derivable: `\rho_y / V_Y` for phenotypic AM |
| S119 | `\bSigma`, `\B{B}`, `\bS`, `\B{F}`, `\bv`, `\bepsilon` (RAM form) | `\bSigma \;=\; \B{F}(\bI-\B{B})^{-1}\bS(\bI-\B{B})^{-\intercal}\B{F}^{\intercal}`; `B_{ij}` the coefficient on the arrow from `j` to `i`; `S_{ij}` the value of `i \leftrightarrow j` | `eq:ram` L1936-L1944, `eq:ram-trace` L1949-L1955 | n/a (pathMgr) |

### Notation clashes a symbol map has to disambiguate

1. `\mathcal{M}`: set of mating individuals (S95, L1161) vs the mating chain `\Mu`
   (S41) vs `\mathcal{M}(i)` (M3, draft).
2. `f`: the functions `f_y`, `f_g`, `f_e`, `f_g^{(k)}`, `\fbeta` vs the inbreeding coefficient
   `f_i`, `f_{ik}`, `\widehat{f}_i` (S75, S80).
3. `T`: the transmission indicator `T^{(u)}_{ik}` (S53) vs the chain objects `\Tchain`,
   `\Cpath`, `\Tset`, `\Cset` vs the category `\Tinfo`.
4. `\mathbf{G}`: the genotype matrix (S98) vs the macro `\bG`, documented in `macros.sty` as
   "true genetic relationship matrix" (not used in the document with that meaning).
5. `\bA` (GRM, S61) vs Appendix B's `\B{B}`, `\bS` matrices; `\Binfo` (functional information)
   vs `\B{B}`. RESTRUCTURE.md "Open" item 3 already flags `\bA`.
6. `\mu`: co-path coefficient (S118) vs "$\rho_y$ is often written as $\mu$ or $r$ in the
   literature" (L1482).
7. `\epsilon`: path-analysis disturbance only (style guide L146).
8. `\Binfo` is called "functional information" at L348 and "biological" at L403 and in
   `tab:info-categories` (L1070).
9. Hats mean both "expected given the pedigree" (`\widehat\Theta`, `\widehat f`, `\widehat\pi`)
   and "most recent" (`\hat t_{ij}`, `\widehat{\mathcal{A}}_{ij}`), on purpose (style guide
   L154), and `\widehat{A}_{ij}` (L658) is a third use: an estimate from genotyped variants.
10. psgs names: psgs `Transmission` is both a trait component (cultural transmission) and the
    meiosis record (`psg.genome.Transmission`); psgw `\Tinfo` is the second.

Counts for Part 1: 119 numbered symbols and terms in the in-force text (S1-S119), 5 in the
do-not-edit draft (M1-M5), 10 notation clashes.
