# Inventory of the psgw v2 relative-covariance document

Input to the design of the popstatgensim (psgs) API that verifies popstatgenwriteups (psgw).
Read-only inventory: nothing in psgw was edited, built, staged or committed.

- **Source.** `writeups/statistical_genetics/relative_covariance/relative_covariance.tex` in
  `/n/groups/price/nuno/popstatgenwriteups`, branch `restructure`, commit `f0d1518`
  (2026-11-23, "relative_covariance v2: assortative mating model, first generation of mates,
  commonly-used terms"); the file had no uncommitted changes when read. 2048 lines.
  **Every `Lnnn` below is a line of that file at that commit.** The compiled PDF was not used;
  the source wins.
- **4bfcd8a.** The user's next commit (2026-12-01, first generation of offspring and the AM
  dynamics ported from v1) is recorded as a delta in **Part 6**, with line numbers of 4bfcd8a,
  and the work it makes for the translation is listed in **Part 7**. Rows of Parts 1-5 that
  changed carry a short "4bfcd8a:" note pointing there.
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
  labels. **4bfcd8a:** first generation of offspring, compounding and equilibrium are now written,
  and `eq:rhog-eq`, `eq:VA-eq`, `eq:VA-eq-exact`, `eq:VA-eq-correction`, `eq:hsq-eq` and
  `eq:Me-def` exist again under their v1 labels (Part 6).
- Appendices: A `app:vocabulary` (L1761), B `app:path-analysis` (L1868), C `app:badly-behaved`
  (L1959), and a stub D `app:terminology` (L2041).

## Conventions of this inventory

- LaTeX in backticks is copied from the source with macros unexpanded; a `|` inside a table
  cell is escaped as `\|`. Box statements (Part 2) and definitions (Part 1) are verbatim. In
  Part 3, multi-line displays are condensed to the claim being checked: intermediate lines and
  `\;` spacing are dropped, never changed. Text in quotation marks is verbatim prose from the
  `.tex` unless another file is named. Everything else is my description, in American English.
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
  reference frequencies `p0` (since D-0099, 2026-12-08: the founder model's root (ancestral) frequencies (D-0101); before, the realized founder frequencies); variances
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
| S6 | `g_i`, genetic value | | `g_i \;:=\; f_g(\Ginfo_i) - \E\big[f_g(\Ginfo_i)\big]`, "a centered function of genetic information only" | individual RV | `eq:additive-pheno-g` L221-L223 | yes: value label `g` (`truth.py`, D-0038: the trait's components that are functions of the own genotype only, `Additive`, `Dominance` and gene-by-gene `Interaction`, plus `Causal` sources' such values); `g_add` is its additive part; a single `Additive` component's value is its name (`"A"`) |
| S7 | `e_i`, environmental value | | `e_i \;:=\; f_e(\Einfo_i) - \E\big[f_e(\Einfo_i)\big]`, "a centered function of environmental information only" | individual RV | `eq:additive-pheno-e` L225-L227 | derivable: `y - A_total` (what `am_quantities` uses for `V_E`); no named aggregate label |
| S8 | `f_g`, `f_e` | | the genetic and environmental functions inside S6, S7 | function | L222, L226 | components of the trait spec |
| S9 | `y_i = g_i + e_i` | | `y_i \;:=\; g_i + e_i` | identity (assumption) | `eq:additive-pheno-y` L217-L219 | holds by construction when there is no link and no gene-by-environment interaction (D-0038; Part 2, A1) |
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
| S18 | `p_k`, allele frequency | | `p_k \;:=\; \E[G_{ik}^{(u)}] \qquad \text{for } u \in \{m, p\}`, `p_k \in (0,1)`; "the expected allele of an individual" | site parameter | `eq:allele-freq` L294-L297 | partial: `pop.p0` (since D-0099/D-0101 the founder model's root (ancestral) frequency; before, the realized founder frequency) is the only fixed per-site frequency; `founders` spec `afs` draws it. Which is `p_k` is a decision (Part 5, V1) |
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
| S42 | `\dmu_{ij}`, mating distance | `\dmu` = `d^{(\mathcal{M})}` | `\dmu_{ij} \;:=\; \big\|\Mu(i,j)\big\| - 1`, `\in \mathbb{Z}_{\geq 0} \cup \{\infty\}`; `\dmu_{ii} = 0`, `\infty` across trees | pair, pedigree | `eq:mating-dist` L450-L454 | partial: `N_mu` of a `PathSignature` mating chain; no general pairwise function |
| S43 | `t_i` | | "the generation that an individual $i$ belongs to" | individual attribute | L481 | yes: `Individuals.generation` |
| S44 | `m(i)`, `p(i)` | | "the two parents, mother and father, of an individual $i$" | function (individual to individual) | L482 | yes: `Individuals.mother/father`, `Pedigree.parents(i)` |
| S45 | ancestor, descendant, lineal relatives | | "If a directed run leads from $j$ to $i$, then $j$ is an \textbf{ancestor} of $i$, $i$ is a \textbf{descendant} of $j$, and the two are \textbf{lineal relatives} to each other." | pair relation | L483 | yes: `Pedigree.ancestors/descendants`, `relatives.lineal(ped, depth)` |
| S46 | `\Lin(j,i)`, lineal chain | `\Lin` = `\overrightarrow{\mathcal{L}}` | "a directed run from $j$ (the source) to $i$ (the sink), read as the ordered list of individuals it passes through" | pair, pedigree | L485 | yes: `Pedigree.lineal_paths` |
| S47 | `\dlin_{ij}`, lineal distance | `\dlin` = `d^{(\mathcal{L})}` | `\dlin_{ij} \;:=\; \big\|\Lin(j,i)\big\| - 1 \;=\; \big\|\, t_i - t_j \,\big\|`; `\dlin_{ii} = 0`, `\infty` if not lineal relatives | pair, pedigree | `eq:lineal-dist` L486-L491 | derivable |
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
| S79 | `\widehat\Theta^{(uv)}_{ij}`, expected IBD state given the pedigree | | `\widehat\Theta^{(uv)}_{ij} \;:=\; \E\big[\Theta^{(uv)}_{ijk} \;\big\|\; \Pinfo\big] = \Corr\big[\mathring{x}_{ik}^{(u)}, \mathring{x}_{jk}^{(v)} \;\big\|\; \Pinfo\big]` | pair, pedigree (per allele side) | `eq:allele-kinship` L796-L807 | no (psgs kinship is not split by parent-of-origin) |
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
| S90 | `\|\Cpath(i,j)\|` | | `\|\Cpath(i,j)\| \;:=\; (t_i - \hat{t}_{ij}) + (t_j - \hat{t}_{ij})` `\qquad \text{for all } \Cpath(i,j) \in \Cset(i,j)` | pair, pedigree | `eq:cpath-length` L1025-L1028 | no |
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
| S107 | `(t)`, `(\mathrm{eq})` superscripts; `\rhogt`, `\VAt` | `\rhogt`, `\VAt`, `\VAeq`, ... | "Parameters that are time-varying due to the dynamics of assortative mating will contain a $(t)$ superscript"; "We will then solve for equilibrium and denote its respective parameters using the superscript $(\mathrm{eq})$."; AM starts at `t=0` from a randomly mating population | generation parameter | L1498-L1501 | yes per generation: `am_quantities(pop, trait, generation=g)`, `compare_trajectory` |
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

---

## Part 2. Assumptions and approximations

### 2.0 How to read this part

- **34 boxes** in the in-force text: **31 assumptions** (`\begin{assumption}`) and
  **3 approximations** (`\begin{approximation}`), numbered `A1`-`A34` in document order. The
  tag is the box id exactly as written (rendered `[<id>]`). The statement is the box body,
  verbatim; `Related` and `Justification` are the box's `\related{...}` and
  `\justification{...}`.
- **Scope rule** (L48, L100): a box is in force from its line to the end of the document
  unless "explicitly withdrawn or replaced". The document does that only **twice**:
  `No-mutation` is replaced by `No-recent-mutation` (L696: "This lets us replace
  \approximationid{No-mutation} with a much weaker form"), and `Random-mating` is revoked at
  L1470 ("We now explicitly revoke the \assumptionid{Random-mating} assumption."). Every
  other box is, by the rule, in force to L2048, including several the text later says AM
  "breaks" (section 2.3 below).
- **Type** (the user's three kinds): **S** structural (a true/false property of the
  simulation's specification), **D** derived (a measured quantity against a tolerance),
  **Sens** sensitivity (justified only through downstream approximations; checked by sweeping
  a parameter). Most boxes get more than one: the first letter is the primary check.
- **psgs check** names what psgs exposes today for that check; "spec" means a field of the
  `Population` spec (`pop.spec()`).

### 2.1 The boxes

#### A1 `[Additive-phenotype]` assumption, "Additive phenotype"
- **Statement** (L214-L230): "The phenotype is the sum of a \textbf{genetic value} and an
  \textbf{environmental value}," `y_i \;:=\; g_i + e_i` "where $g$ is a centered function of
  genetic information only," `g_i \;:=\; f_g(\Ginfo_i) - \E\big[f_g(\Ginfo_i)\big]` "and $e$
  is a centered function of environmental information only:"
  `e_i \;:=\; f_e(\Einfo_i) - \E\big[f_e(\Einfo_i)\big]`
- **Related**: "no gene--environment interaction (GxE)."
- **Introduced** `sec:pheno-form` L214. **Revoked**: never.
- **Type**: S. By D-0038, `g` is the genetic value of the individual's own genotype whatever its
  form (`Additive`, `Dominance`, gene-by-gene `Interaction`, `Causal` on such values) and
  `e = y - g` is everything else, including indirect genetic effects (`ParentalGenetic`,
  `Transmission`). So the box is true of a trait with no `link` and no `Interaction` between a
  genetic and an environmental value (GxE); dominance, gene-by-gene interaction and indirect
  genetic effects do not break it (the last bears on the GE-independence boxes, where `e`
  must carry no genetic information, and dominance and gene-by-gene interaction on Linearity and
  Additivity). Reading the box strictly ("`e` a function of environmental information only"),
  `e` is environmental exactly when no component outside `g` carries genetic information.
  Centering: psgs
  centers genetic values on `p0`, not on `\E[f_g]`; the expectation-level centering is exact
  only at `p_k = p0` (Part 5, V1).
- **psgs check**: spec inspection of `Architecture` components (no function yet); `Truth.share`
  lists each component's variance share.

#### A2 `[GE-indep-within]` assumption, "Gene--environment independence within individuals"
- **Statement** (L232-L236): "An individual's environmental value is independent of their own
  genetic value:" `g_i \perp e_i`
- **Related**: "no gene--environment correlation within an individual, no population
  stratification under strong population structure, implied by
  \assumptionid{GE-joint-indep-within} (Section~\ref{sec:rm-cov-geno-effects})."
- **Introduced** L232. **Revoked**: never. Section 3 relies on it (L1664, L1675).
- **Type**: S then D. Structural when no environmental component is loaded on genetics
  (`Group(..., corr_with=...)`), on deme (when demes differ in allele frequency: `Group(by="deme")`,
  `Field`, `Covariate("deme")` with `Structured` founders or a `Structure`), or on parental
  genotype or phenotype. Derived: `Corr(g_i, e_i)` across individuals of one generation within
  a tolerance from its sampling error (`am_quantities(...).corr_g_e` exists). Independence is
  stronger than zero correlation; a derived check can test only moments (for example
  `Corr(g, e)`, `Corr(g^2, e)`, `Corr(g, e^2)`), so name which.
- **Concrete comparisons**: per generation; within each deme and pooled across demes (pooled
  correlation is what stratification creates); in founders vs later generations.

#### A3 `[GE-indep-across]` assumption, "Gene--environment independence across individuals"
- **Statement** (L238-L242): "One individual's genetic value is independent of another
  individual's environmental value:" `g_i \perp e_j \ \ (i \neq j) .`
- **Related**: "no indirect (e.g., parental) genetic effects, implied by
  \assumptionid{GE-joint-indep-across} (Section~\ref{sec:rm-cov-geno-effects})."
- **Introduced** L238. **Revoked**: never. L1584 says AM "breaks" it (section 2.3).
- **Type**: S then D. A broad, all-pairs statement. Structural part: no `ParentalGenetic`,
  `Transmission`, `Group(by="sibship"|"mother"|"father")` loaded on genetics, deme-linked
  environment with structure, and `Mating(assortment=None)` (AM correlates `g_i` with `e_j` for
  mates and their relatives, L1583-L1585). Derived part: the comparisons below.
- **Concrete comparisons** (the user's "brothers, cousins, mates" question): for each relative
  class `R`, estimate `Corr(g_i, e_j)` over ordered pairs `(i, j)` in `R` (both orders, since
  the class may be asymmetric, e.g. parent-offspring) and compare with 0:
  self excluded; mates (`spouses`, per matching round); parent-offspring and offspring-parent
  separately; full siblings; maternal and paternal half siblings; grandparent-grandchild;
  avuncular and half-avuncular; first and half first cousins; second cousins; step siblings;
  parents of spouses (in-laws); random unrelated pairs of the same generation; random pairs
  across generations; same-deme vs different-deme unrelated pairs. Report per class with its
  pair count and a standard error that allows for overlapping pairs (a sibship of three gives
  three pairs). psgs has every class enumerator (`population/relatives.py`, `enumerate_class`)
  but `relative_covariance` correlates a value with the **same** value across the pair; a
  cross-value pair statistic (`g_i` with `e_j`) does not exist (Part 5, G5).

#### A4 `[Env-indep]` assumption, "Independent environments"
- **Statement** (L244-L248): "The environmental value is independent across individuals,
  including relatives:" `e_i \perp e_j \ \ (i \neq j).`
- **Related**: "no shared environment (e.g., household effects, population stratification), no
  cultural transmission, no IGEs."
- **Introduced** L244. **Revoked**: never. L1586 says AM breaks it for mates.
- **Type**: S then D. Structural: the only environmental components are `Noise` (fresh
  independent draws), no `Group`, `Field`, `Transmission`, no deme covariate, and no
  assortment (mates' `e` become correlated, L1586). Derived: `Corr(e_i, e_j)` per relative
  class, the same class list as A3 (here the value is the same on both sides, so
  `relative_covariance(cohort, trait, kinds, values=(<e label>,))` would do it once an
  aggregate environmental label exists; today `e` must be formed as `y - A_total`, Part 5, G4).

#### A5 `[Biallelic]` assumption, "Biallelic variants only"
- **Statement** (L255-L259): "The genetic value depends on an individual's genetic information
  only through their alleles at $M \in \mathbb{Z}_{>0}$ biallelic variants:"
  `f_g(\Ginfo_i) \;=\; f_g\Big(\big\{G_{ik}^{(m)}, G_{ik}^{(p)}\big\}_{k=1}^{M}\Big) .`
- **Related**: "no contribution from multiallelic variants (e.g., structural variants or
  copy-number variation)." Prose after the box (L261-L263) admits it is violated in practice
  and announces a future approximation (not yet boxed).
- **Introduced** L255. **Revoked**: never.
- **Type**: S. Always true in psgs (alleles are 0/1; genetic components read only site alleles).

#### A6 `[Additivity]` assumption, "Additive genetic value"
- **Statement** (L266-L272): "An individual's genetic value is the sum of each variant's
  effect, $f_g^{(k)}$:" `f_g(\Ginfo_i) \;=\; \sum_{k=1}^{M} f_g^{(k)}(G_{ik}^{(m)},G_{ik}^{(p)})`
- **Related**: "no gene-gene interactions (e.g., epistasis)."
- **Introduced** L266. **Revoked**: never.
- **Type**: S. True when the genetic components are `Additive` and/or `Dominance` (both are
  sums over sites) with no `Interaction` between genetic components.

#### A7 `[Linearity]` assumption, "Linear variant effects"
- **Statement** (L280-L286): "Each variant's contribution to the genetic value is a linear
  function of the individual's genotype at that variant:"
  `f_g^{(k)}\big(G_{ik}^{(m)}, G_{ik}^{(p)}\big) \;=\; \beta_k\, G_{ik} .`
- **Related**: "no dominance, no parent-of-origin effects, no cis-vs-trans GxG distinction."
- **Introduced** L280. **Revoked**: never.
- **Type**: S. True when the trait has `Additive` components only (no `Dominance`); psgs has no
  parent-of-origin genetic component.

#### A8 `[Effects-env-constant]` assumption, "Effect sizes are constant across environment"
- **Statement** (L342-L346): "The effect size of a variant, $\beta_k$, is constant across all
  environmental values, $e_i$, in a population. We do not impose this constraint on
  environments not found in the population."
- **Related**: "no gene--environment interaction (GxE)."
- **Introduced** `sec:effect-sizes` L342. **Revoked**: never.
- **Type**: S. True when there is no `Interaction` between a genetic and an environmental
  component (psgs per-allele effects are one vector for the whole population).

#### A9 `[Effects-first-moment-zero]` assumption, "Effect sizes are mean-zero"
- **Statement** (L361-L366): "The expected effect size of each variant is zero:"
  `\E[\beta_k] \;=\; 0 .` "This follows from assuming that trait-increasing alleles are randomly
  chosen to be the alternate vs reference allele, thus resulting in $\E[\delta_k]=0$, which is
  independent of $\Binfo_k$."
- **Related**: "the infinitesimal / random-effects model, symmetric effects."
- **Introduced** L361. **Revoked**: never.
- **Type**: S then D. Structural: the `Additive` effect distribution is symmetric about 0
  (`"normal"`, `"laplace"`, `"equal_symmetric"`, a normal scale `"mixture"`); `dist="equal"`
  (`beta = 1` everywhere, `traits/effects.py`) violates it. Derived: mean of `b` over causal
  sites vs 0 with its standard error, and the sign balance; across replicate effect draws if
  the expectation is read over realizations rather than over variants (Part 5, V5).

#### A10 `[Discrete-generations]` assumption, "Discrete, non-overlapping generations"
- **Statement** (L431-L435): "The population is partitioned into generations indexed by $t \in
  \mathbb{Z}$, and every individual mates within their own generation. Offspring produced from
  such a mating are of generation $t+1$."
- **Related**: "no overlapping generations, no mating across generations, sequential
  generations between parent-offspring pairs."
- **Introduced** `sec:pedpath` L431. **Revoked**: never.
- **Type**: S. Always true in psgs (design section 1: overlapping generations are not a goal;
  each `Individuals.append` adds one generation, parents from the previous one).

#### A11 `[No-mating-loops]` assumption, "The mating graph is a forest"
- **Statement** (L441-L447): "A \emph{cycle} in the mating graph is a run of edges that returns
  to its starting node without visiting any other node twice. A graph with no cycles is a
  \emph{forest}, and each of its connected components is a \emph{tree}. We assume the mating
  graph is a forest. As a consequence, two nodes in the same tree are joined by exactly one run
  of edges that visits no node twice, and two nodes in different trees are joined by none."
- **Related**: none.
- **Introduced** L441. **Revoked**: never.
- **Type**: S then D. Structural: `Mating(forbid_cycles=True)` (the default) or
  `Partners.monogamous()` (a matching has no cycles). Derived: `Pedigree.is_mating_forest()`
  exists. Note psgs repairs a constraint violation by swapping, else drops the pair and
  reports it in diagnostics, so a check should also read the dropped-pair count.

#### A12 `[Constant-freq]` assumption, "Constant allele frequencies"
- **Statement** (L540-L544): "The allele frequency $p_k$ of each variant is the same in every
  generation:" `\E\big[G_{ik}^{(u)}\big] \;=\; p_k \qquad \text{for every individual } i
  \text{ of every generation} .`
- **Related**: "no selection, no mutations, no migration, no drift (i.e., infinite population
  size)."
- **Introduced** `sec:transmission` L540. **Revoked**: never (L1504 restates it for Section 3;
  L1612 uses it for `D^{(t)}_{kk} = p_k q_k`).
- **Type**: S + Sens + D. As written it is an expectation statement; neutral drift leaves
  `\E[G]` unchanged in expectation but moves realized frequencies, and the realized frequency
  is what reaches `V_A` (the document's own "Future changes" list, L176-L179, says exactly
  this and leaves it open). Structural: no `fertility=`, no assortment-driven fertility, no
  mutation (psgs has none), no migration between demes with different frequencies. Derived:
  per-generation realized frequency vs `p0` (`am_quantities(..., drift=True).drift`), and
  heterozygosity deflation `\sum 2 p_t q_t / \sum 2 p_0 q_0`. Sensitivity: sweep `N` (and
  number of generations) and show the downstream quantities (`V_A`, `\rho_g`) converge to the
  `p_k`-fixed predictions. Which reading the check enforces is a decision (Part 5, V1, V2).

#### A13 `[No-mutation]` approximation, "No mutations"
- **Statement** (L549-L553): "Every transmitted allele is an exact copy of the parental allele
  it was inherited from; i.e., no de novo mutations occur."
- **Justification**: "Empirically, mutation rates are very low: on the order of $10^{-8}$ per
  base pair per generation in humans."
- **Introduced** `sec:transmission-alleles` L549. **Replaced** at L696-L702 by A16
  (`No-recent-mutation`); not in force after L696.
- **Type**: S. True by construction in psgs at `mutation_rate` 0 (the default); a positive
  `population.mutation_rate` violates it (the `mutation` capability is derived from the spec).

#### A14 `[Segregation]` assumption, "Segregation"
- **Statement** (L557-L564): "Individual $i$'s allele inherited from parent $u(i)$ is one of the
  two alleles of $u(i)$:" `x^{(u)}_{ik} \;:=\; T^{(u)}_{ik}\, x^{(m)}_{u(i),k} \;+\; \big(1 -
  T^{(u)}_{ik}\big)\, x^{(p)}_{u(i),k}` "where $T^{(u)}_{ik} \in \{0,1\}$ is an indicator
  variable for whether the maternally-inherited ($1$) or paternally-inherited ($0$) allele of
  parent $u(i)$ was transmitted to $i$."
- **Related**: "Mendel's law of segregation."
- **Introduced** L557. **Revoked**: never.
- **Type**: S. Always true in psgs (gametes copy parental strands). A cheap derived self-test is
  possible: offspring haplotype equals the parent's haplotype `strand` at every site.

#### A15 `[Independent-assortment]` assumption, "Independent assortment"
- **Statement** (L568-L573): "Every transmission indicator is an independent uniform Bernoulli
  trial:" `T^{(u)}_{ik} \sim \mathrm{Bernoulli}(\tfrac12),` "independently across variants
  $k$, parents $u$ and offspring $i$, and independently of every allele except those it passes
  on (the offspring's, and their descendants')."
- **Related**: "Mendel's law of independent assortment, no physical linkage (every pair of
  variants recombines with probability $\tfrac12$), independent meioses across offspring, no
  meiotic drive."
- **Introduced** L568. **Revoked**: never (L566 `\toself`: "At some point I want to develop this
  more carefully to account for linkage."; L1504 restates it for Section 3).
- **Type**: S then D. Structural: `GenomeMap.unlinked_sites(...)` / `unlinked=True` (every
  site assorts freely). A linked map (`uniform`, `human_like`) violates "independently across
  variants" for sites on one chromosome. Derived: per-meiosis mean of `T` over sites (0.5),
  correlation of `T` between sites (0 for unlinked), independence of `T` from parental alleles.

#### A16 `[No-recent-mutation]` assumption, "No mutations since the baseline generation"
- **Statement** (L698-L702): "Every transmission into a generation $t \geq t_B$ copies the
  parental allele exactly. I.e., no de novo mutation occurs on any path of the recent
  coalescence graph."
- **Related**: "recent IBD implies IBS."
- **Introduced** `sec:coalescence` L698, replacing A13. **Revoked**: never.
- **Type**: S. True by construction in psgs at `mutation_rate` 0 (the default), violated by a
  positive `population.mutation_rate`. Derived self-test: every allele pair with equal `origin`
  has equal allele state (mutation breaks this: `origin` stays the founder segment).

#### A17 `[Outbred-founders]` assumption, "Founder alleles are not IBD with each other"
- **Statement** (L709-L712): "No two distinct alleles of the baseline generation $t_B$ (called
  founder alleles) are IBD, whether they belong to the same individual or to different
  individuals."
- **Related**: "non-inbred founders; founders unrelated to each other; together with
  \assumptionid{Unrelated-mates} (Section~\ref{sec:ibd-well-behaved}), makes a pedigree
  outbred."
- **Introduced** L709. **Revoked**: never.
- **Type**: S. True by definition in psgs when `t_B` is psgs's generation 0 ("IBD since the
  founders"; founder haplotypes are distinct ids). For `t_B > 0` it is a pedigree property
  (no two alleles of generation `t_B` share an `origin`), derivable. Note the different
  thing L762 attaches to this id: founder alleles "completely uncorrelated with every other
  founder allele", which is a statement about allele **states** (linkage equilibrium, HWE, no
  structure among founders), not IBD (implicit assumption I3 below).

#### A18 `[Unrelated-mates]` assumption, "Unrelated mates"
- **Statement** (L956-L959): "No mate pairs in the pedigree share a recent common ancestor."
- **Related**: "no inbreeding; outbred pedigree; together with \assumptionid{Outbred-founders}
  (Section~\ref{sec:coalescence}), makes a pedigree outbred."
- **Introduced** `sec:ibd-well-behaved` L956. **Revoked**: never. **Conflicts** with A22-A23
  (section 2.3, C1).
- **Type**: D + S + Sens. Derived: the fraction of mate pairs with nonzero pedigree kinship
  traced back to `t_B` (`Pedigree.kinship(mother, father, base_generation=t_B)`), and the
  realized version (any IBD between mates since `t_B`); exact truth needs tracing to the
  founders. Structural: `Mating(avoid_relatives=d)` forbids only kinship `>= 2^{-(d+1)}`, so it
  guarantees the assumption only within `d`-degree; in a closed finite population mates
  eventually share ancestors. Sensitivity: sweep `N` and generations.

#### A19 `[Max-MRCAs]` assumption, "At most two most recent common ancestors"
- **Statement** (L963-L974): "Any two individuals $i$ and $j$ have at most two MRCAs. If they
  have two MRCAs, each of $i$ and $j$ must have an ancestor who is a child of both MRCAs. The
  number of MRCAs, $\|\widehat{\mathcal{A}}_{ij}\|$, is therefore:" 0 "if $i$ and $j$ are
  unrelated"; 1 "if they are \textbf{half-relatives} or lineal relatives"; 2 "if they are
  \textbf{full-relatives}." "Every other recent common ancestor of $i$ and $j$ must be an
  ancestor of one of their MRCAs."
- **Related**: "no double relatives (e.g., double first cousins)."
- **Introduced** L963. **Revoked**: never.
- **Type**: D + Sens. A pedigree property over **all pairs** (or all pairs in a cohort).
  Derived: for each pair (or each pair in the relative classes being analyzed), compute the
  MRCA set and check the three clauses; report the fraction violating, by class. psgs has
  `Pedigree.ancestors` but no MRCA function (Part 5, G3). The badly-behaved examples of
  Appendix C (`fig:double-half-cousins`, `fig:fractional-degree`) are exactly the violations
  to count. Sensitivity: sweep `N` and multi-mate partner models (`Partners(q=...)`).

#### A20 `[Constant-fitness]` assumption, "Likelihood of mating is constant across individuals"
- **Statement** (L1149-L1153): "The probability of an individual mating (and producing
  offspring, i.e., their \textbf{fitness}) is independent of their phenotype, genetics, and
  environment. Note that this still allows the choice of whom someone mates with to be
  dependent on those factors."
- **Related**: "no selection, randomly selected mating pool."
- **Introduced** `sec:random-mating` (2.1.1, after the do-not-edit block) L1149. **Revoked**:
  never.
- **Type**: S then D. Structural: `Offspring(fertility=None)` and an offspring model whose
  count does not depend on the pair's values (`equal`, `poisson`, `pmf`); a partner model that
  does not exclude individuals by value. psgs's sex-balanced quota and round sizes
  `q[k] x min(n_f, n_m)` leave some individuals unmated when sexes are unequal; that is random
  with respect to values. Derived: correlation between number of offspring (and number of mates)
  and `y`, `g`, `e` in the parental generation, against 0.

#### A21 `[Random-mating]` assumption, "Random mating"
- **Statement** (L1159-L1167): "The probability of two individuals mating with each other is
  constant across all pairs of mating individuals. Using $\mathcal{M}$ to denote the set of all
  individuals in a generation that mate:" `\Pr\big[\dmu_{ij} = 1 \;\big|\; i, j \in
  \mathcal{M}\big] \ \text{ is the same for every pair } i \neq j .` "Under monogamy, this
  probability is $(\|\mathcal{M}\| - 1)^{-1}$. We also assume the distribution of the number of
  offspring per mate pair is identical for all mate pairs."
- **Related**: "no population structure, no assortative mating, no migration, no modeling of
  sex."
- **Introduced** `sec:rm-random-mating` L1159. **Revoked** at L1470 (start of Section 3),
  replaced by A33 (`Primary-AM`).
- **Type**: S then D. Structural: `Mating(assortment=None)`, one deme (or panmictic structure),
  `avoid_relatives=None`, identical offspring distribution for all pairs. psgs only pairs a
  female with a male, so "the same for every pair" `i \neq j` holds only within opposite-sex pairs
  (Part 5, V4). Derived: mate correlations of `y`, `g`, and of deme labels and ancestry,
  against 0 (`mate_correlations`).

#### A22 `[Large-Ne]` assumption, "Large effective population size"
- **Statement** (L1185-L1190): "Define the \textbf{effective population size}, $N_e \in
  \R_{>0}$, as half the inverse of the probability of two alleles chosen at random from
  different individuals of the same generation being IBD, such that:"
  `\E\big[\IBD(x^{(u)}_{ik}, x^{(v)}_{jk})\big] \;=\; \frac{1}{2 N_e} \qquad (i \neq j) .` "We
  assume $N_e$ is large for the purposes of downstream approximations."
- **Related**: "no population bottleneck."
- **Introduced** L1185. **Revoked**: never.
- **Type**: Sens (the defining example of the user's third kind). "Large" has no threshold; it
  is justified only by A23, the second `\approx` of `eq:additive-variance-effects` (L1335-L1336)
  and `eq:var-x`. Check: sweep population size `N` (psgs has no `N_e` parameter; the spec sets
  deme sizes) and plot each downstream approximation's error against the realized `1/(2N_e)`.
  Measuring `N_e` itself needs the realized IBD probability between random distinct members
  of a generation, since `t_B` (Part 5, G2).

#### A23 `[Random-mates-unrelated]` approximation, "Random mates are approximately unrelated"
- **Statement** (L1192-L1197): "Random mating results in roughly unrelated mates and therefore
  outbred offspring:" `\Cov[x^{(m)}_{ik}, x^{(p)}_{ik}] \;=\; p_k q_k \E[ f_{ik}] \;=\;
  \frac{p_k q_k}{2 N_e} \;\approx\; 0 .`
- **Justification**: "Two alleles chosen at random from different individuals have a $\frac{1}{2
  N_e}$ probability of being IBD. The offspring of a randomly-mated pair
  (\assumptionid{Random-mating}) effectively inherits two such alleles from the preceding
  generation, so $\E[ f_{ik}] = \frac{1}{2 N_e}$, which is small given a large enough $N_e$
  (\assumptionid{Large-Ne})."
- **Introduced** L1192. **Revoked**: never, although its justification cites `Random-mating`,
  which is revoked at L1470.
- **Type**: D + Sens. Derived: realized mean `f_{ik}` (from `origin`) and
  `D_{k/k} = \Cov[x^{(m)}, x^{(p)}]` per site (`am_quantities` gives `mean_a_kk`,
  `max_abs_a_kk`) against 0, and against `p_k q_k / (2N_e)`; sensitivity in `N`.

#### A24 `[GE-joint-indep-within]` assumption, "Genotype--environment independence within individuals"
- **Statement** (L1231-L1235): "An individual's environmental value is jointly independent of
  their own genotypes and alleles and effect sizes:" `\big(\mathbf{G}_i, \mathbf{G}^{(u)}_i,
  \bbeta\big) \;\perp\; e_i .`
- **Related**: "no gene--environment correlation within individuals, no population
  stratification, implies \assumptionid{GE-indep-within} (Section~\ref{sec:pheno-form})."
- **Introduced** `sec:rm-cov-geno-effects` L1231. **Revoked**: never; L1637 says it "still
  holds under assortative mating because an individual's own environmental value is drawn
  independently of their genetics."
- **Type**: S then D. As A2, but at site level: derived check is `Corr(x_{ik}, e_i)` (and per
  allele `Corr(x^{(u)}_{ik}, e_i)`) for every site, a multiple-testing summary (e.g. the
  distribution of site-level z-scores against N(0,1), or `\sum_k \beta_k \Cov[x_{ik}, e_i]`).

#### A25 `[GE-joint-indep-across]` assumption, "Genotype--environment independence across individuals"
- **Statement** (L1237-L1241): "An individual's environmental value is jointly independent of
  another individual's genotypes and alleles and effect sizes:" `\big(\mathbf{G}_j,
  \mathbf{G}^{(u)}_j, \bbeta\big) \;\perp\; e_i \ \ (i \neq j) .`
- **Related**: "no gene--environment correlation across individuals, no indirect (e.g.,
  parental) genetic effects, no population stratification, implies
  \assumptionid{GE-indep-across} (Section~\ref{sec:pheno-form})."
- **Introduced** L1237. **Revoked**: never. L1584 says AM breaks it.
- **Type**: S then D. As A3 at site level, per relative class: `Corr(x_{jk}, e_i)` summarized
  over sites, for each class in the A3 list. Note (Part 5, Q2) that `eq:cov-geno-effects`
  needs more than this pairwise statement: `e_i` independent of the whole genotype matrix
  `\bX` jointly, and `e_i \perp e_j` conditional on `\bX`.

#### A26 `[Effects-second-moment-var-constant]` assumption, "Squared effect sizes scale with allele frequency"
- **Statement** (L1265-L1269): "Averaged over variants with the same allele frequency, the
  squared effect size is a constant, $\sigma_\beta^2 \in \R_{>0}$, scaled by a power, $\alpha
  \in \R$, of the allele-frequency term used to standardize genotypes, $2p_k q_k$:"
  `\E\big[\beta_k^2 \mid p_k\big] \;=\; \E\big[\fbeta(\Binfo_k) \mid p_k\big] \;=\;
  \sigma_\beta^2 \, \big[2p_k q_k\big]^{\alpha} .`
- **Related**: "the infinitesimal / random-effects model."
- **Introduced** `sec:effect-size-dist` L1265. **Revoked**: never.
- **Type**: S then D. Structural: psgs draws `Var(b_j) \propto [2 p_{0j} (1 - p_{0j})]^\alpha`
  (`Additive(alpha=...)`), with frequency `p0`, not `p_k`. `maf_min > 0` makes causal status
  depend on frequency (`E[\beta^2 \mid p]` then has a step), and `n_causal < M` keeps the form
  only if causal sites are chosen independently of frequency. Derived: regress `\log \beta_k^2`
  (or binned mean `\beta_k^2`) on `\log 2p_kq_k`; slope = `\alpha`.

#### A27 `[Effects-second-moment-covar]` assumption, "Effect sizes are uncorrelated across variants"
- **Statement** (L1275-L1279): "In conjunction with \assumptionid{Effects-first-moment-zero}, the
  effect sizes of two different variants have zero expected cross-product:"
  `\E[\beta_k \beta_{k'} \mid p_k, p_{k'}] \;=\; 0 \qquad (k \neq k') .`
- **Related**: "the infinitesimal / random-effects model, whose effects are drawn independently
  across variants."
- **Introduced** L1275. **Revoked**: never.
- **Type**: S then D. Structural: effects drawn independently per site (psgs does; `correlate`
  only couples components or traits, not sites). Derived: mean of `\beta_k\beta_{k'}` over site
  pairs (or across replicate draws) against 0.

#### A28 `[Effects-genotype-independence]` assumption, "Effect sizes are independent of genotypes"
- **Statement** (L1285-L1289): "Conditioning on the genotypes leaves the first and second
  moments of effect sizes unchanged, beyond the allele frequencies the genotypes reveal:"
  `\E[\beta_k \mid \bX] \;=\; \E[\beta_k \mid p_k], \qquad \E[\beta_k \beta_{k'} \mid \bX]
  \;=\; \E[\beta_k \beta_{k'} \mid p_k, p_{k'}]`
- **Related**: "no assortative mating, no selection, no population stratification." Prose
  L1281-L1283: "Any form of non-random mating or selection that is downstream of effect sizes
  violates this assumption; later sections of this document explicitly try to model this
  relationship."
- **Introduced** L1285. **Revoked**: never (Section 3 never mentions it; RESTRUCTURE.md calls
  its failure under AM "the $\beta$-leak").
- **Type**: S then D. Structural: effects drawn from `p0` only and no assortment, fertility or
  structure that depends on the trait. Derived (hard, see Part 5): genotypes predict effects
  under AM through cross-site covariance with the sign of `\beta_k\beta_l`; test by
  regressing the realized genotype covariance between sites (`D_{kl}`, `D_{k/l}`, or
  `\Cov[x_k, x_l]`) on `\beta_k\beta_l` across site pairs (slope 0 under the assumption), and
  by correlating `\beta_k` with site-level summaries of `\bX` (heterozygosity deviation,
  frequency change).

#### A29 `[Effects-alpha-minus-one]` assumption, "Standardized effect sizes have the same variance"
- **Statement** (L1310-L1315): "The allele-frequency exponent of
  \assumptionid{Effects-second-moment-var-constant} is $\alpha = -1$:" `\E\big[\beta_k^2 \mid
  p_k\big] \;=\; \sigma_\beta^2 \, \big[2p_k q_k\big]^{-1} .` "Equivalently, every variant has
  the same expected squared \emph{standardized} effect size
  (Equation~\eqref{eq:standardized-effect}), $\E[\tilde{\beta}_k^2 \mid p_k] = \sigma_\beta^2$."
- **Related**: "equal per-standardized-allele effect variance across variants."
- **Introduced** L1310. **Revoked**: never.
- **Type**: S (`Additive(alpha=-1)`, the psgs default) then D (as A26 with slope `-1`).

#### A30 `[Many-variants]` approximation, "The additive variance is close to its expectation"
- **Statement** (L1343-L1355): "With many causal variants, the additive variance is close to
  its expectation:" `V_A \;\approx\; \E[V_A] \;\approx\; M\sigma_\beta^2 , \qquad \text{so that}
  \qquad \sigma_\beta^2 \;\approx\; \frac{V_A}{M} .`
- **Justification** (L1346-L1353, verbatim): "Given the population's
  genotypes, $V_A = \sum_{k}\sum_{k'} \beta_k \beta_{k'} \Cov[x_{ik}, x_{ik'} \mid \bX]$.
  Averaging over variants removes the off-diagonal terms and keeps the $M$ diagonal terms, each
  with expectation $\E[\beta_k^2 \mid p_k] \Var[x_{ik} \mid \bX] \approx \sigma_\beta^2$. If
  standardized effect sizes are distributed with a kurtosis $\kappa :=
  \E[\tilde{\beta}_k^4]/\sigma_\beta^4$, then variance around this expectation itself is:"
  `\frac{\Var\big[V_A \mid \bX\big]}{\E\big[V_A \mid \bX\big]^2} \;\approx\; \frac{\kappa - 3 +
  2\bar{\ell}}{M}, \qquad \bar{\ell} \;:=\; \frac{1}{M}\sum_{k}\sum_{k'} \Corr[x_{ik}, x_{ik'}
  \mid \bX]^2 ,` "where $\bar{\ell}$ is the average, across variants, of a variant's summed
  squared genotype correlations with every variant (i.e., the mean linkage disequilibrium (LD)
  score, discussed more later). As the number of variants, $M$, grows relative to their average
  LD ($\bar{\ell}$) and to the kurtosis of effect sizes ($\kappa$), this variance goes to zero,
  making the approximation $V_A \approx \E[V_A \mid \bX]$ more accurate. For reference, normally
  distributed effect sizes have a kurtosis of $\kappa = 3$."
- **Related**: "the infinitesimal model."
- **Introduced** L1343. **Revoked**: never (its justification assumes random mating, L1341).
- **Type**: D + Sens. Derived: relative error `V_A / (M\sigma_\beta^2) - 1` per replicate, and
  its replicate variance against `(\kappa - 3 + 2\bar\ell)/M` (the justification is itself a
  checkable prediction, Part 3 R40). With `calibrate="realized"` psgs forces `V_A` in the
  founders to `var`, which makes the founder check an identity; use `"none"` or `"genic"`.
  Sensitivity: sweep `M` (`n_causal`), effect distribution (`\kappa`) and LD (`Copying`
  founders).

#### A31 `[Kinship-screened]` assumption, "Genotypic similarity screens off kinship"
- **Statement** (L1411-L1415): "Given the genotypic similarity, the coefficient of kinship
  conveys no further information about the phenotypic cross-product:" `\E\big[y_i y_j \mid
  A_{ij}, \Theta_{ij}\big] \;=\; \E\big[y_i y_j \mid A_{ij}\big] .`
- **Related**: "no shared environment among relatives, no indirect (e.g., parental) genetic
  effects, no effect sizes that depend on relatedness."
- **Introduced** `sec:rm-kinship` L1411. **Revoked**: never.
- **Type**: D (hard). Regress `y_i y_j` on `A_{ij}` and realized `\Theta_{ij}` jointly over
  pairs with a range of both (relatives plus unrelated pairs); the `\Theta` coefficient should be
  0. `A_{ij}` and `\Theta_{ij}` are collinear in relatives, so power needs pairs where they
  disagree (distant relatives, many sites). Structural part: the same spec conditions as A3-A4.

#### A32 `[Degree-screened]` assumption, "Kinship screens off genetic degree"
- **Statement** (L1439-L1443): "Given the coefficient of kinship, the genetic degree conveys no
  further information about the phenotypic cross-product:" `\E\big[y_i y_j \mid \Theta_{ij},
  \ddeg_{ij}\big] \;=\; \E\big[y_i y_j \mid \Theta_{ij}\big] .`
- **Related**: "no shared environment among relatives, no indirect (e.g., parental) genetic
  effects, no effect sizes that depend on relative pedigree position."
- **Introduced** `sec:rm-degree` L1439. **Revoked**: never.
- **Type**: D. Within bins of realized `\Theta_{ij}`, compare mean `y_i y_j` across degrees
  (e.g. full siblings vs parent-offspring at `\Theta = 1/4`, or half siblings vs grandparents vs
  avuncular at degree 2); the bin means should not differ by degree.

#### A33 `[Primary-AM]` assumption, "Primary assortative mating"
- **Statement** (L1473-L1477): "Mating is non-random such that the phenotypes of two mates, $m$
  and $p$, are correlated for some trait at the time of mating:" `\Corr[\,y_m, y_p\,] =
  \rho_y .`
- **Related**: "primary phenotypic assortment, as opposed to social homogamy (matching on a
  shared environment) or genetic homogamy (matching on genotype directly)"
- **Introduced** `sec:am-model` L1473, replacing A21. **Revoked**: never. Prose that the
  derivations need but the box does not state: L1478 "any other correlations between mates'
  values emerge from their association with the phenotype" (I5), L1500 "$\rho_y$ does not change
  across generations", L1603 mothers and fathers exchangeable (I6).
- **Type**: S then D. Structural: `Mating(assortment=Assortment(on=<trait>, r=...))` with the
  trait's observed value `y` (not `"trait.component"`, not `female_on`/`male_on` cross-trait),
  the same `r` in every `run`. Derived: realized `\rho_y` per generation and per matching round
  (`mate_correlations`) vs the nominal `r` and vs constancy across generations; the rank-matching
  mechanism hits `r` only approximately (psgw `simulation/README.md`), so the design must say
  whether `\rho_y` is the spec value or the measured one (D-0009 in thesisMgr says measured).

#### A34 `[No-convergence]` assumption, "No phenotypic convergence after mating"
- **Statement** (L1489-L1492): "The correlation in mates' phenotypic values does not change
  after mating."
- **Related**: "no cultural transmission or IGEs between mates."
- **Introduced** L1489. **Revoked**: never.
- **Type**: S. True in psgs: a trait value is evaluated once, at birth, and never updated, and no
  component reads a mate's value.

### 2.2 In-force timeline

The scope rule makes "assumptions in force at line L" mechanical: every box with
`introduced < L` that is not replaced or revoked before `L`.

| ID | Tag | Kind | Introduced | Ends | Primary type |
|---|---|---|---|---|---|
| A1 | Additive-phenotype | assumption | L214 | | S |
| A2 | GE-indep-within | assumption | L232 | | S, D |
| A3 | GE-indep-across | assumption | L238 | | S, D (broad) |
| A4 | Env-indep | assumption | L244 | | S, D (broad) |
| A5 | Biallelic | assumption | L255 | | S |
| A6 | Additivity | assumption | L266 | | S |
| A7 | Linearity | assumption | L280 | | S |
| A8 | Effects-env-constant | assumption | L342 | | S |
| A9 | Effects-first-moment-zero | assumption | L361 | | S, D |
| A10 | Discrete-generations | assumption | L431 | | S |
| A11 | No-mating-loops | assumption | L441 | | S, D |
| A12 | Constant-freq | assumption | L540 | | S, Sens, D |
| A13 | No-mutation | approximation | L549 | replaced L696 by A16 | S |
| A14 | Segregation | assumption | L557 | | S |
| A15 | Independent-assortment | assumption | L568 | | S, D |
| A16 | No-recent-mutation | assumption | L698 | | S |
| A17 | Outbred-founders | assumption | L709 | | S |
| A18 | Unrelated-mates | assumption | L956 | | D, Sens |
| A19 | Max-MRCAs | assumption | L963 | | D, Sens (broad) |
| A20 | Constant-fitness | assumption | L1149 | | S, D |
| A21 | Random-mating | assumption | L1159 | revoked L1470, replaced by A33 | S, D |
| A22 | Large-Ne | assumption | L1185 | | Sens |
| A23 | Random-mates-unrelated | approximation | L1192 | | D, Sens |
| A24 | GE-joint-indep-within | assumption | L1231 | | S, D |
| A25 | GE-joint-indep-across | assumption | L1237 | | S, D (broad) |
| A26 | Effects-second-moment-var-constant | assumption | L1265 | | S, D |
| A27 | Effects-second-moment-covar | assumption | L1275 | | S, D |
| A28 | Effects-genotype-independence | assumption | L1285 | | S, D |
| A29 | Effects-alpha-minus-one | assumption | L1310 | | S, D |
| A30 | Many-variants | approximation | L1343 | | D, Sens |
| A31 | Kinship-screened | assumption | L1411 | | D |
| A32 | Degree-screened | assumption | L1439 | | D |
| A33 | Primary-AM | assumption | L1473 | | S, D |
| A34 | No-convergence | assumption | L1489 | | S |

Counts by primary (first-listed) type: **S 27** (A1-A17, A20, A21, A24-A29, A33, A34),
**D 6** (A18, A19, A23, A30, A31, A32), **Sens 1** (A22). Boxes with a sensitivity component
at all: **6** (A12, A18, A19, A22, A23, A30). Boxes with a derived component at all: **22**.
Boxes that are true by construction in every psgs simulation (no spec choice can break them):
**7** (A5, A10, A13, A14, A16, A17 at `t_B = 0`, A34); A6 joins them unless an `Interaction`
between genetic components is declared. Broad all-pairs boxes that need per-relative-class
comparisons: A3, A4, A19, A25; A31 and A32 are pair-level regressions.

### 2.3 Conflicts in the document's own assumptions

- **C1. `Unrelated-mates` vs `Large-Ne` / `Random-mates-unrelated`.** A18 is an exact
  assumption from L956 and is never revoked, so by the scope rule it holds at L1182; with A17
  it makes every `f_{ik} = 0`. Yet L1182-L1183 say "We could simply assume
  \assumptionid{Unrelated-mates}, which would mean that mates are unrelated ... However, we'll be
  more thorough and instead establish that random mating approximately results in
  \assumptionid{Unrelated-mates}", and A23 states `\E[f_{ik}] = \frac{1}{2 N_e} > 0`, which
  contradicts A18. Either A18 (and probably A19) was meant to be scoped to
  `sec:ibd-well-behaved`, or A23 is the justification of A18 and A18 should be an
  approximation. A verification report must pick one; under the literal rule, every check after
  L1192 tests both an exact-zero and a `1/(2N_e)` claim about the same quantity.
- **C2. "Breaks" is not "revokes".** Section 3 says AM "breaks \assumptionid{GE-indep-across}
  and \assumptionid{GE-joint-indep-across}" (L1584) and "breaking \assumptionid{Env-indep}"
  (L1586) but revokes only `Random-mating` (L1470). Under the literal scope rule A3, A4, A25 stay
  in force through Section 3, together with the boxes whose `Related` or justification ties them
  to random mating and that Section 3 never mentions: A23 (justification cites the revoked A21),
  A28 (`Related`: "no assortative mating"; prose L1282 says non-random mating violates it), A30
  (justification "under random mating", L1341), A31, A32. Results derived under them (all of
  Section 2) are not re-derived for AM. The checker needs a rule: treat "breaks" as an implicit
  revocation, or report these as in force and expect them to fail under AM. **4bfcd8a:** the "breaks"
  sentences are gone, while the covariances that break the boxes are still stated (Part 6, E1-E3,
  C12, V18).
- **C3. `Constant-freq` vs a finite `N_e`.** A12's `Related` says "no drift (i.e., infinite
  population size)", while A22 defines a finite `N_e` and A23 uses it. As stated, A12 is about
  `\E[G^{(u)}_{ik}]`, which neutral drift leaves unchanged; realized frequencies still drift and
  heterozygosity falls. The two readings give different checks (Part 5, V1-V2); the document's
  own to-do list (L176-L179) flags this.
- **C4. `Outbred-founders` cited for a stronger claim.** L762: "we use centered alleles, $x$, and
  treat each founder allele as having its own independent effect that is completely uncorrelated
  with every other founder allele (\assumptionid{Outbred-founders})". A17 says founder alleles
  are not IBD; it says nothing about allele **states** being uncorrelated (implicit I3), which
  fails for structured founders, founders with LD (`Copying`), or founders drawn from an AM
  equilibrium.
- **C5. Two operational meanings of `\VAo`.** `eq:additive-variance` defines `V_A` as the
  realized variance of `g` (S31); `tab:am-pair-within` and L1661 use `\VAo = \sum_k 2 p_k q_k
  \beta_k^2` (the genic variance); A30 uses `V_A \approx M\sigma_\beta^2`. They agree only under
  I2 (Hardy-Weinberg and linkage equilibrium at `t = 0`) and A30. psgs reports both
  (`Truth.var_A`, `Truth.genic`), so the checker must be told which is meant where.
- **C6. Genetic degree.** `eq:genetic-degree` defines `\ddeg` as a path length under a
  well-behaved pedigree (integer); Appendix A (L1802) and `fig:fractional-degree` use
  `-\log_2 \widehat\pi_{ij}` for any pedigree (non-integer, 1.42 in the figure). Consistent
  when A18-A19 hold; the general definition is the appendix's.
- **C7. Typos and naming found while reading** (reported, not edited): L1461 writes
  `$\ddeg \in Pinfo$` (missing backslash, renders "Pinfo" as italic letters); L1464 places
  `\bbeta \in \Binfo` while the style guide (L150) and RESTRUCTURE.md say parameters are not
  information; `\Binfo` is "functional" at L348 and "biological" at L403 and L1070.

### 2.4 Implicit assumptions and unboxed approximations

The derivations use the following without a box. Each is a candidate for a box (the user's
call) and, either way, a check the verifier needs.

| ID | Claim the text relies on (verbatim where it exists) | Where | Used by | Type and check |
|---|---|---|---|---|
| I1 | Which randomness an `\E[\cdot]` averages over: "while effect sizes and functional properties are fixed, they will often be treated as if they are random variables. The randomness we're modeling is driven by our uncertainty in distinguishing individual variants." `V_A` is `\Var[g_i \mid \Ginfo, \bbeta]`, "of a random individual $i$ from the population". | L371-L374, L377-L381 | every moment in the document | decision (Part 5, V5): over individuals of one population, over sites, or over replicate populations |
| I2 | The base generation is in Hardy-Weinberg and linkage equilibrium: `tab:am-pair-within` has `\Var[x_{ik}] = 2p_kq_k` and zero cross-variant covariance, because "the mates are themselves the offspring of random mating" | L1548 | `tab:am-pair-within`, `tab:am-pair-between`, `\VAo` as genic | S (`founders.Independent`, unlinked map, random-mating burn-in) then D: base-generation `D_{k/k}` and off-diagonal `D_{kl}`, `D_{k/l}` against 0. **4bfcd8a:** boxed as A35 Founder-equilibrium, anchor sentence gone; withdrawn (Part 6.3) |
| I3 | Founder alleles have uncorrelated states (L762, see C4); `eq:ibd-founder` divides by `p_k q_k` | L762, L784 | `eq:ibd-founder`, `eq:allele-kinship`, `tab:ibd-one-gen` | S: unstructured `Independent` founders, one deme |
| I4 | Non-IBD allele pairs have zero expected cross-product: "\assumptionid{Random-mating} ensures that the individuals along those non-overlapping transmission chains are chosen roughly at random from the population, meaning the alleles transmitted along each chain are uncorrelated. Therefore, without knowledge of genotypes, non-IBD allele pairs have an expected cross-product of $0$." (v1 boxed this as `Non-IBD-indep`) | L1382-L1384 | `eq:allele-cross-ibd`, `eq:grm-kinship`, `eq:cov-kinship`, `eq:cov-degree` | D: mean `x^{(u)}_{ik} x^{(v)}_{jk}` over allele pairs with `\Theta^{(uv)}_{ijk} = 0`, per relative class, against 0 |
| I5 | Under AM all cross-mate covariance passes through the phenotype: "any other correlations between mates' values emerge from their association with the phenotype"; "every chain between a variable $w_m$ of one mate and a variable $z_p$ of the other crosses the co-path edge once" | L1478, L1549 | `eq:leg-rule`, `tab:am-pair-between`, `eq:rhog-t` | D: the cross-mate covariance matrix of (alleles, `g`, `e`, `y`) is rank one, `\Cov[w_m, y_m] \Cov[y_p, z_p] \rho_y / V_Y` (psgw `simulation/pair_structure.py` did this for v1) |
| I6 | Mothers and fathers are exchangeable: "Since mothers and fathers are exchangeable under \assumptionid{Primary-AM}, swapping $m$ and $p$ does not change the covariance" | L1603 | `eq:D-nongametic`, `eq:x-from-D`, `eq:gamma-from-D` | D: `\Cov[x^{(m)}_{ik}, x^{(p)}_{il}]` vs `\Cov[x^{(p)}_{ik}, x^{(m)}_{il}]`; sex-specific means and variances of `y` among mates. psgs's mechanism is asymmetric (females ranked by the index, males by `r` x index + noise) |
| I7 | `\rho_y` is fixed across generations: "$\rho_y$ does not change across generations as the \assumptionid{Primary-AM} assumption must hold for a fixed strength" | L1500 | all `(t)` results | S (same `r` every run) then D (realized `\rho_y` per generation) |
| I8 | `V_E` is generation-invariant (no `(t)` on `V_E`; `\VYt = \VAt + V_E`) | L1664, macros.sty L77 | `eq:hsq-t` | S (`Noise(var=...)`, no environmental component that depends on genetics or parents) then D (`V_E` per generation) |
| I9 | The population mean genetic value is near zero: "the following approximation assumes that the population's mean genetic value, $\E[g_i \mid \bX, \bbeta]$, is approximately zero. Because we assume \assumptionid{Large-Ne}, realized allele frequencies are close enough to their expectation" | L1335-L1336 | `eq:additive-variance-effects` | unboxed approximation; D + Sens: per-generation mean of `A_total` against 0 (psgs centers on `p0`, so it measures drift) |
| I10 | "for $M$ genotyped variants, which include all causal variants for the trait of interest" | L1227 | Section 2.2-2.4 | S: the analyzed site set contains every causal site |
| I11 | The AM process starts at `t = 0` from a randomly mating population | L1498 | Section 3 | S: `pop.run(n_rm)` then `pop.run(n, mating=Mating(assortment=...))` |
| I12 | "For clarity, we temporarily assume there are only two variants in the genome." (lifted at L1578: "We also generalize from two variants to $M$ variants") | L1510-L1578 | `fig:am-pair`, two tables | S, scoped; the only explicitly temporary assumption. **4bfcd8a:** withdrawn (Part 6.3, E5) |
| I13 | `\widehat\Theta` stands in for the realized value: "We treat this expected IBD state as an estimate of the realized variant-specific IBD state." | L793 | Section 1.6.4 on | no check needed; affects what "given the pedigree" means in Part 3 |

Unboxed `\approx` steps (each inherits the boxes it cites): `eq:var-x` last line (A23);
L1211 `\Var[\tilde{x}_{ik}] \approx 1` (A23); `eq:additive-variance-effects` third line (I9)
and last line (`eq:var-x`, A29); `eq:cov-geno-va` last line (A30); `eq:cov-grm` (A30);
`eq:cov-kinship` third line and `eq:cov-degree` third line (inherit `eq:cov-grm`).

Part 2 counts: 34 boxes (31 assumptions, 3 approximations), 2 explicit end-of-scope events,
7 conflicts (C1-C7), 13 implicit assumptions (I1-I13), 8 unboxed `\approx` steps.

---

## Part 3. Checkable results

### 3.0 How to read this part

- One row per equation, table, figure caption or prose claim that a simulation (or an exact
  pedigree computation) could confirm, in document order. Pure definitions are listed once in
  3.1 and not repeated: they are what the derived-quantity API must *implement*, and the check
  on them is that psgs's implementation follows the definition.
- **Rests on**: the boxes and implicit assumptions the derivation cites or needs. The full
  in-force set at the row's line follows mechanically from the timeline in 2.2 (everything
  introduced earlier, minus A13 after L696 and A21 after L1470). **Regime** says which mating
  regime the row is stated under: RM (A21 in force, rows up to L1465) or AM (A33, from L1470).
- **Check kind**: **sim** (Monte Carlo estimate against the prediction with a standard error);
  **ped** (exact computation on a pedigree, no sampling; a tolerance of floating-point size);
  **self** (true by construction in psgs: a self-test of the simulator rather than of the
  theory); **sym** (algebra only; pathMgr's domain, no simulation content); **qual**
  (qualitative claim; needs a decision to become a check).
- **psgs today**: **yes** (a public function returns the compared quantities), **derivable**
  (public arrays hold them; a few lines), **partial** (a related quantity with a different
  convention; the convention gap is named), **no**.

### 3.1 Definitions the API must implement (no claim to test)

`eq:pheno-function`, `eq:additive-pheno` (`-y`, `-g`, `-e`), `eq:additivity`, `eq:genotype`,
`eq:linearity`, `eq:allele-freq`, `eq:centered` (`-allele`, `-genotype`), `eq:standardized`,
`eq:standardized-effect`, `eq:effect-size-function`, `eq:additive-variance`,
`eq:environmental-variance`, `eq:phenotypic-variance`, `eq:heritability`, `eq:mating-dist`,
`eq:lineal-dist` (its first equality; the second is R5), `eq:segregation`,
`eq:allele-transmit-resid`, `eq:ibs` (first line), `eq:ibs-proportion`, `eq:grm`,
`eq:grm-hat`, `eq:allele-kinship-def`, `eq:kinship`, `eq:relatedness`, `eq:inbreeding` (first
line), `eq:possible-tchains`, `eq:possible-cpaths`, `eq:possible-cpaths-ind`,
`eq:cpath-length`, `eq:genetic-degree`, `eq:D-nongametic`, `eq:D-gametic` (first line),
`eq:gamma-def`, `eq:hsq-t` (first equality), `eq:copath-mu`. That is 41 labels (counting
sub-labels separately where they are separately labeled).

### 3.2 Results

| ID | Result (source LaTeX, condensed) | Where | Regime | Rests on | Symbols | Kind | psgs today |
|---|---|---|---|---|---|---|---|
| R1 | "$\E[G_{ik}] = 2 p_k$"; `\Var[G_{ik}^{(u)}] = p_k q_k`; "$\E[x_{ik}^{(u)}] = \E[x_{ik}] = 0$ and an unchanged variance" | L298-L307 | any | A12 | S15, S18-S21 | sim, per site and generation | derivable (`allele_freq`, haplotypes; against `p0`) |
| R2 | "Standardized alleles always have a variance of $\Var[\tilde{x}_{ik}^{(u)}] = \tfrac12$." | L315 | any | A12 | S22 | sim | derivable (with `p0`, not the in-sample `p` of `GenotypeView`) |
| R3 | `g_i = \sum_{k=1}^{M} \beta_k\, x_{ik} = \sum_{k=1}^{M} \tilde{\beta}_k\, \tilde{x}_{ik}` | `eq:genetic-value` L322-L329 | any | A6, A7 | S6, S16, S21-S24 | self | derivable (recompute `A` from dosages, `effects`, `p0`) |
| R4 | "Under \assumptionid{Discrete-generations} ... the meiosis graph is guaranteed to be a \emph{directed acyclic graph}." | L478-L479 | any | A10 | S38 | self | yes by construction |
| R5 | `\dlin_{ij} = \big\|\, t_i - t_j \,\big\|` for lineal relatives | `eq:lineal-dist` L489 | any | A10 | S43, S47 | self | derivable |
| R6 | `fig:step-sib` caption: "Each parent is $\dmu = 1$ to their own mate ... $\dmu = 2$ to their mate's other mate ... $\dmu = 3$ across the whole chain ... every pair is $\dmu = \infty$" | L458-L470 | any | A11 | S41, S42 | ped (on the figure's pedigree, or on step-sibling configurations found in a simulation) | partial (`Pedigree.paths` reports `N_mu` for paths with one mating chain; no pairwise `\dmu`) |
| R7 | `fig:path-example`: `\PedPath(i,j) =\big(\Lin(i,D),\ \Mu(D,F),\ \Lin(Q,F),\ \Mu(Q,L),\ \Lin(L,j)\big)` and its chain digraph with `N_o` per chain | L509-L529 | any | A10, A11 | S46-S49 | ped | no: `Pedigree.paths` stops at one mating chain; this path has two |
| R8 | `\E[x^{(u)}_{ik} \mid x^{(m)}_{u(i),k}, x^{(p)}_{u(i),k}] = \tfrac12 x_{u(i),k}` | L576-L579 | any | A14, A15 | S53, S54 | sim (regress child allele on parent's two alleles; slopes 1/2 each) | derivable |
| R9 | `x^{\perp(u)}_{ik} = \big(T^{(u)}_{ik} - \tfrac12\big)\big(x^{(m)}_{u(i),k} - x^{(p)}_{u(i),k}\big)`; "while the residual is uncorrelated with the parental genotype, it is not independent of it" | `eq:allele-transmit-T` L587-L589, L585 | any | A14, A15 | S53, S55 | self (first) and sim (second: `\Corr(x^\perp, x_{u(i)}) = 0`, while `\Var(x^\perp)` is 0 given a homozygous parent) | derivable (strand records give `T`; note `T = 1 - strand`) |
| R10 | `x_{ik} = \tfrac12 x_{m(i),k} + \tfrac12 x_{p(i),k} + x^{\perp}_{ik}`; `\E\big[x_{ik} \mid x_{m(i),k},\, x_{p(i),k}\big] = \tfrac12 x_{m(i),k} + \tfrac12 x_{p(i),k}` | `eq:genotype-transmit` L594-L603 | any | A14, A15 | S56 | sim | derivable |
| R11 | `g_i = \tfrac12 g_{m(i)} + \tfrac12 g_{p(i)} + g^{\perp}_i`; `\E\big[g_i \mid g_{m(i)},\, g_{p(i)}\big] = \tfrac12 g_{m(i)} + \tfrac12 g_{p(i)}` | `eq:g-transmit` L607-L616 | any | A6, A7, A14, A15 | S57 | sim (regress `g_o` on `g_m`, `g_f`) | partial: `segregation_variance` gives `\Var(g^\perp)`; the regression is derivable |
| R12 | `\IBS = 1 - \big(G^{(u)}_{ik} - G^{(v)}_{jk}\big)^2`; `eq:grm-alleles` expansion | L628, L644-L650 | any | none | S58, S60 | self (algebraic identities) | derivable |
| R13 | "Non-IBS allele pairs are guaranteed to be non-IBD, and, equivalently, IBD pairs are necessarily IBS." | L705 | any | A16 | S58, S70 | self (equal `origin` implies equal allele) | derivable |
| R14 | `f_i = 2\Theta_{ii} - 1 = \frac{1}{M} \sum_{k=1}^{M} \Theta^{(mp)}_{iik}`; `f_i = \frac{1}{M} \sum_{k=1}^{M} f_{ik}` | `eq:inbreeding` L740-L748 | any | definitions | S72, S75 | self | derivable |
| R15 | `\Theta^{(uv)}_{ijk} = \IBD(...) = \frac{\Cov\big[\mathring{x}_{ik}^{(u)}, \mathring{x}_{jk}^{(v)} \;\big\|\; \Tinfo\big]}{p_k q_k} = \Corr[\cdots \mid \Tinfo]` | `eq:ibd-founder` L776-L787 | any | A16, A17, I3 | S72, S78 | sim, only by redrawing founder alleles with the transmissions held fixed (or indirectly through R41) | no (no API to redraw founders under fixed transmission records; the store's design allows it: same records, new `FounderHaplotypes`) |
| R16 | `\widehat\Theta^{(uv)}_{ij} := \E\big[\Theta^{(uv)}_{ijk} \;\big\|\; \Pinfo\big] = \Corr\big[\mathring{x}_{ik}^{(u)}, \mathring{x}_{jk}^{(v)} \;\big\|\; \Pinfo\big]` | `eq:allele-kinship` L796-L807 | any | A15, A17, I3 | S79 | sim (mean realized `\Theta^{(uv)}` over sites and over pairs sharing a pedigree configuration, against the pedigree value) | partial: realized derivable from `origin`; expected not split by parent of origin |
| R17 | `\widehat\Theta_{ij} = \E[\Theta_{ij} \mid \Pinfo] = \frac14 \sum_{u,v} \widehat\Theta^{(uv)}_{ij}` | `eq:kinship-hat` L815 | any | A15, A17 | S72, S80 | sim (realized kinship vs pedigree kinship, per relative class: mean, and spread from linkage) | yes: `ibd_sharing(...).kinship` (cM-weighted) and `Pedigree.kinship` |
| R18 | `\widehat{f}_i = \E[f_i \mid \Pinfo] = \widehat\Theta^{(mp)}_{ii} = \widehat\Theta_{m(i)p(i)}` | `eq:inbreeding-hat` L816, L820 | any | A15, A17 | S75, S80 | ped (`inbreeding(i)` vs `kinship(m(i), p(i))`) and sim (realized `f_i`) | yes (ped); derivable (realized) |
| R19 | `\Var\big[\mathring{x}^{\perp(u)}_{ik} \;\big\|\; \Pinfo\big] = \tfrac12 p_k q_k \big(1 - \widehat{f}_{u(i)}\big)`; "Inbreeding leads to less variance attributable to random transmission of alleles." | `eq:founder-resid-var` L839-L847 | any | A15, A17, I3 | S78, S80 | sim (needs inbred parents: small populations or designed pedigrees) | derivable |
| R20 | `tab:ibd-one-gen`: six allele-pair rows by four parental columns (General; outbred parents; unrelated parents; outbred pedigree), e.g. "Random alleles of the two siblings: $\widehat\Theta_{ij}$" `\tfrac14 + \tfrac18(\widehat{f}_m+\widehat{f}_p) + \tfrac12\widehat\Theta_{mp}` | L852-L888 | any | A15, A17 | S79, S80 | ped (24 entries) and sim (realized means in nuclear families grouped by parental `\widehat f`, `\widehat\Theta_{mp}`) | partial: kinship and inbreeding yes; the `(uv)`-specific rows no |
| R21 | "There are $2^{t_i - t}$ possible transmission chains ... the probability of a possible transmission chain being realized is $2^{-(t_i - t)}$." | L906-L908 | any | A10, A15 | S65, S83 | sim (frequency with which a given ancestor-to-descendant route is realized at a site) | derivable (strand records) |
| R22 | `\widehat\Theta^{(uv)}_{ij} = \sum_{\Cpath \in \Cset(\mathring{x}_i^{(u)}, \mathring{x}_j^{(v)})} 2^{-\|\Cpath\|}`; `\widehat\Theta_{ij} = \frac14 \sum_{\Cpath \in \Cset(i,j)} 2^{-\|\Cpath\|}` | `eq:ibd-cpaths` L933-L939, `eq:kinship-cpaths` L941-L947 | any | A10, A15, A17 | S83, S84 | ped (path sum vs the classical recursion in `Pedigree.kinship`, on inbred pedigrees) | partial: `Pedigree.kinship` yes; the coalescence-path enumeration no (exists only in psgw `make_figures.py::_ibd_cpath_sum`) |
| R23 | `\Cset(i,j)` of a well-behaved pedigree obeys constraints (1) and (2); "All other transmission states in the coalescence path ($t > \hat{t}_{ij} + 1$) are fixed by the pedigree" | `eq:well-behaved-cpaths` L984-L1002 | any | A17, A18, A19 | S84, S86, S87, S89 | ped | no |
| R24 | `\|\Cset(i,j)\|` is 0, 2 or 4; `\widehat\Theta_{ij} = \frac14 \, \|\Cset(i,j)\| \; 2^{- \|\Cpath(i,j)\|}` | L1023, `eq:kinship-well-behaved` L1030-L1035 | any | A17, A18, A19 | S84, S90 | ped | no (MRCA machinery missing) |
| R25 | `\widehat\Theta_{ij} = \tfrac12\, 2^{-\ddeg_{ij}}`; `\ddeg_{ij} = -\log_2\!\big(\widehat\Theta_{ij}\big) - 1 = -\log_2 (\widehat\pi_{ij})` | `eq:kinship-degree` L1047-L1049, `eq:degree-kinship` L1051-L1054 | any | A17, A18, A19 | S80, S91, S92 | ped (per named class: self 0, parent-offspring 1, full siblings 1, half siblings 2, grandparent 2, avuncular 2, first cousins 3, half first cousins 4, second cousins 5, as `make_figures.py::check_genetic_degree` asserts) and sim (realized kinship by class) | yes (class enumerators + `Pedigree.kinship`) |
| R26 | `fig:ibd-cousins`: "Four such possible coalescence paths exist, each of length 4", so full first cousins have `\widehat\Theta_{ij} = 1/16` | L1004-L1019 | any | A17, A18, A19 | S84, S90 | ped and sim | yes for kinship (`first_cousins`), no for path counts |
| R27 | `fig:fractional-degree`: "$\widehat\Theta_{ij} = \tfrac18 + \tfrac{1}{16} = \tfrac{3}{16}$, so Equation~\eqref{eq:degree-kinship} gives $\ddeg_{ij} = -\log_2 \tfrac38 \approx 1.42$" | L2031-L2037 | any | A17 (A19 violated on purpose) | S80, S91 | ped | yes (`Pedigree.from_individuals` on the figure's seven-person pedigree, then `kinship`) |
| R28 | `fig:double-half-cousins`: "Every pair of mates is unrelated and $i$ and $j$ only share two common ancestors. Yet $i$ and $j$ are not full-relatives in the usual sense." | L1996-L2001 | any | A18 holds, A19 fails | S87, S88 | ped (count MRCAs; check the second clause of A19 fails) | no |
| R29 | `\Cov[x^{(m)}_{ik},x^{(p)}_{ik}] = p_k q_k \E[ f_{ik}]` | L1175-L1181 | RM | A16, A17, I3, I4 | S20, S75 | sim per site | derivable (`am_quantities` gives `mean_a_kk`; realized `f_{ik}` from `origin`) |
| R30 | `\Cov[x^{(m)}_{ik}, x^{(p)}_{ik}] = p_k q_k \E[ f_{ik}] = \frac{p_k q_k}{2 N_e} \approx 0` (A23); `\E\big[\IBD(x^{(u)}_{ik}, x^{(v)}_{jk})\big] = \frac{1}{2 N_e}` (A22) | L1187, L1194 | RM | A21, A22, A23 (and A18, C1) | S96 | sim + sens (sweep `N`) | partial: no `N_e` estimator (Part 5, G2) |
| R31 | `\Var[x_{ik}] = 2 p_k q_k \Big(1 + \frac{1}{2 N_e}\Big) \approx 2 p_k q_k`; "standardized genotypes ... have approximately unit variance, $\Var[\tilde{x}_{ik}] \approx 1$" | `eq:var-x` L1202-L1211 | RM | A21-A23 | S21, S22, S96 | sim + sens | derivable |
| R32 | "Under monogamy, this probability is $(\|\mathcal{M}\| - 1)^{-1}$." | L1164 | RM | A21 | S95 | sim (empirical pairing frequencies) | partial: psgs pairs opposite sexes only, so the rate is `1/n_{opposite sex}` (Part 5, V4) |
| R33 | `\E\big[y_i y_j \mid \Iinfo_{ij}\big] = \Cov\big[y_i, y_j \mid \Iinfo_{ij}\big]`; `\E[y_i y_j] = \E[g_i g_j] \qquad (i \neq j)` "due to gene--environment independence and random mating" | L1218-L1222 | RM | A2-A4, A21 | S2, S6, S97 | sim per relative class (`Cov(y)` vs `Cov(g)`). The first equality needs `\E[y_i \mid \Iinfo_{ij}] = 0`, which the text does not state | yes: `relative_covariance(..., values=("y", "A_total"))` |
| R34 | `\E\big[y_i y_j \mid \bX, \bbeta\big] = \E\big[g_i g_j \mid \bX, \bbeta\big] = \sum_{k}\sum_{k'} \beta_k \beta_{k'}\, x_{ik}\, x_{jk'}` | `eq:cov-geno-effects` L1246-L1254 | RM | A3, A4, A24, A25 (and the joint-over-all-individuals version, Part 5, Q2) | S6, S16, S98 | sim (regress `y_i y_j` on `g_i g_j` over pairs, slope 1 intercept 0; or redraw environments holding genotypes fixed) | derivable |
| R35 | `\E\big[g_i g_j \mid \bX\big] = \sum_{k}\sum_{k'} \E\big[\beta_k \beta_{k'} \mid p_k, p_{k'}\big]\, x_{ik}\, x_{jk'}` | `eq:cov-geno-sum` L1294-L1301 | RM | A26-A28 | S100 | sim over replicate effect draws on fixed genotypes | partial: redrawing effects needs a new trait name (`add_trait`) per draw |
| R36 | `\E\big[g_i g_j \mid \bX\big] = \sum_{k} \E\big[\beta_k^2 \mid p_k\big]\, x_{ik}\, x_{jk} = \sigma_\beta^2 \sum_{k} \big[2p_k q_k\big]^{\alpha}\, x_{ik}\, x_{jk}`; "all off-diagonal terms ($k\neq k'$) have an expected cross-product of 0, even if the genotypes themselves are correlated" | `eq:cov-geno-diag` L1302-L1307 | RM | A26, A27, A28 | S100 | sim over effect draws | partial, as R35 |
| R37 | The `\beta_k^2`-on-`p_k` law of A26 and A29 (slope `\alpha = -1` of `\log\beta^2` on `\log 2pq`) | L1267, L1312 | any | A26, A29 | S16, S18, S100 | sim (across causal sites) | derivable (`effects`, `p0`) |
| R38 | `\E[V_A] = \E\Big[\Var\big[g_i \mid \bX, \bbeta\big]\Big] = \Var[g_i] - \Var\Big[\E\big[g_i \mid \bX, \bbeta\big]\Big] \approx \cdots \approx M \sigma_\beta^2` | `eq:additive-variance-effects` L1323-L1337 | RM | A12, A22, A23, A26, A27, A29, I9 | S31, S100, S102 | sim over replicates (or effect draws) | yes: `Truth.var_A`, `Truth.genic`; `\sigma_\beta^2` from the spec |
| R39 | "the realized $V_A$ is not itself equal to $M\sigma_\beta^2$ because covariance between genotypes (such as arising from random chance) prevents the off-diagonal terms from being dropped" | L1340 | RM | as R38 | S31 | sim (off-diagonal share of `V_A`) | derivable |
| R40 | `V_A \approx \E[V_A] \approx M\sigma_\beta^2`; `\frac{\Var\big[V_A \mid \bX\big]}{\E\big[V_A \mid \bX\big]^2} \approx \frac{\kappa - 3 + 2\bar{\ell}}{M}` | A30, L1345-L1349 | RM | A30 and its prerequisites | S31, S100, S103 | sim over effect draws + sens (`M`, `\kappa`, LD) | partial: `V_A`, `sum_beta4`, `M_e` yes; `\bar\ell` as defined (all pairs, not windowed) no |
| R41 | `\E\big[x^{(u)}_{ik}\, x^{(v)}_{jk} \;\big\|\; \Theta^{(uv)}_{ijk}\big] = p_k q_k\, \Theta^{(uv)}_{ijk}` | `eq:allele-cross-ibd` L1387-L1394 | RM | A16, A21, I4 | S20, S72 | sim (cross-products of IBD and non-IBD allele pairs, per relative class and for unrelated pairs) | derivable (`origin` + haplotypes) |
| R42 | `\E\big[A_{ij} \mid \Theta_{ij}\big] = 2\, \Theta_{ij} = \pi_{ij}` | `eq:grm-kinship` L1398-L1407 | RM | R41's | S60, S72, S73 | sim (regress `A_{ij}` on realized `\pi_{ij}`: slope 1, intercept 0) | partial: `grm` uses in-sample `p`, realized kinship is cM-weighted |
| R43 | `\E\big[y_i y_j \mid A_{ij}\big] \approx V_A\, A_{ij}` (via `eq:cov-geno-va`: `\approx V_A \cdot \frac{1}{M}\sum_{k} \frac{x_{ik}\, x_{jk}}{2p_k q_k}`) | `eq:cov-geno-va` L1358-L1368, `eq:cov-grm` L1371-L1373 | RM | A24-A30 | S31, S60 | sim (Haseman-Elston-type regression of `y_i y_j` on `A_{ij}`: slope `V_A`) | partial (`estimators.he`, `greml` estimate the slope; GRM convention as R42) |
| R44 | `\E\big[y_i y_j \mid \Theta_{ij}\big] \approx V_A\, \pi_{ij}` | `eq:cov-kinship` L1419-L1428 | RM | A31 + R42, R43 | S31, S72, S73 | sim (per class, and by regression on realized `\Theta`) | yes per class: `relative_covariance` (theory at `rho_y = rho_g = 0` reduces to `V_A \pi`); regression on realized `\Theta` derivable |
| R45 | `\E\big[y_i y_j \mid \ddeg_{ij}\big] \approx V_A\, 2^{-\ddeg_{ij}}` | `eq:cov-degree` L1447-L1455 | RM | A32 + R25, R44 | S31, S91 | sim per relative class | yes (`relative_covariance`) |
| R46 | A31: `\E\big[y_i y_j \mid A_{ij}, \Theta_{ij}\big] = \E\big[y_i y_j \mid A_{ij}\big]`; A32: `\E\big[y_i y_j \mid \Theta_{ij}, \ddeg_{ij}\big] = \E\big[y_i y_j \mid \Theta_{ij}\big]` | L1413, L1441 | RM | A31, A32 | S60, S72, S91 | sim (joint regressions, Part 2) | derivable (both regressors available) |
| R47 | "Hierarchy of information": degree, then kinship, then GRM, then effect sizes give increasing "granularity" in the expected cross-product | L1457-L1465 | RM | all of Section 2 | S60, S72, S91, S25 | qual (one reading: the variance of `y_i y_j` explained by each predictor increases down the list) | derivable |
| R48 | A33 measured: `\Corr[\,y_m, y_p\,] = \rho_y`, constant over generations (I7) | L1475, L1500 | AM | A33 | S104 | sim | yes (`mate_correlations`, per round and pooled) |
| R49 | `tab:am-pair-within`: within-mate covariances at `t=0` (`\Var[x_{ik}] = 2p_k q_k`, `\Cov[x_{i1}, x_{i2}] = 0`, `\Cov[x_{ik}, g_i] = 2p_kq_k\beta_k`, `\Var[g_i] = \VAo`, `\Cov[g_i, e_i] = 0`, `\Var[y_i] = \VYo`); "the covariance between two variables belonging to the same individual remains unchanged" | L1527-L1548 | AM (t=0) | A2, A15, A20, A21 (for the parents' generation), I2, I12 | S21, S31-S33, S108 | sim among generation-0 mates | partial: `g`, `e`, `y` blocks yes (`Truth`); the `x` rows derivable **4bfcd8a:** removed (Part 6.4.1) |
| R50 | `\Cov[\,w_m,\, z_p\,] = \Cov[\,w_m,\, y_m\,] \cdot \frac{\rho_y}{\VYo} \cdot \Cov[\,y_p,\, z_p\,]` | `eq:leg-rule` L1549-L1552 | AM (t=0) | A33, I5 | S104, S108 | sim (rank-one test of the cross-mate covariance matrix) | derivable; no cross-value pair function (Part 5, G5) **4bfcd8a:** moved to L1667, rests on A35 (Part 6.4.1) |
| R51 | `tab:am-pair-between`: the 4 x 4 cross-mate block (`x_{mk}`, `g_m`, `e_m`, `y_m` against `x_{pl}`, `g_p`, `e_p`, `y_p`), each `\times \rho_y / \VYo` | L1554-L1575 | AM (t=0) | R50's | S104, S108 | sim | derivable **4bfcd8a:** removed (Part 6.4.1) |
| R52 | Result 1: `\Cov[\,x_{mk},\, x_{pl}\,] = 4p_k q_k\,p_l q_l\,\beta_k\beta_l\,\rho_y/\VYo \neq 0` "for every pair of variants $k$ and $l$ where $\beta_k , \beta_l \neq 0$" | L1581-L1582 | AM (t=0) | R50's | S16, S21 | sim (regress the site-pair cross-mate covariance on `4p_kq_kp_lq_l\beta_k\beta_l`: slope `\rho_y/\VYo`) | derivable **4bfcd8a:** rewritten at allele level (Part 6.4.1) |
| R53 | Result 2: `\Cov[\,e_m,\, g_p\,] = \VAo V_E \,\rho_y/\VYo \neq 0`; `\Cov[\,e_m,\, e_p\,] = V_E^2\,\rho_y/\VYo` | L1583-L1586 | AM (t=0) | R50's | S6, S7, S32 | sim | partial: `e` must be formed as `y - A_total`; cross-value mate covariance derivable **4bfcd8a:** rewritten (Part 6.4.1) |
| R54 | Result 3: `\rhogo = \Corr[\,g_m,\, g_p\,] = \rho_y\,\frac{\VAo}{\VYo} = \rho_y\,\hsqo`, and the sum over `M^2` variant pairs giving `(\VAo)^2\rho_y/\VYo` | L1587-L1589 | AM (t=0) | R50's, I2 | S104, S105, S108 | sim | yes (`mate_correlations`, `am_quantities`) **4bfcd8a:** removed (Part 6.4.1) |
| R55 | `\Cov[\,x_{ik},\, x_{il}\,] = 2\big(D^{(t)}_{kl} + D^{(t)}_{k/l}\big)` (for `k = l`, `\Var[x_{ik}] = 2(p_kq_k + D^{(t)}_{k/k})`) | `eq:x-from-D` L1615-L1623 | AM | I6 | S110, S111 | sim (tests I6: the two cross-gamete covariances agree) | derivable |
| R56 | `D^{(t)}_{kk} = p_k q_k \qquad \text{for all } t` | `eq:D-gametic` L1609-L1612 | AM | A12 | S111 | sim per generation (realized allele variance vs `p_0q_0`) | derivable |
| R57 | `\gamma^{(t)}_k = \beta_k + \frac{1}{p_k q_k}\Big(\sum_{l \neq k} \beta_l\, D^{(t)}_{kl} + \sum_{l=1}^{M} \beta_l\, D^{(t)}_{k/l}\Big)`; "A single allele can therefore covary with the phenotype through any variant the individual carries" | `eq:gamma-from-D` L1639-L1648 | AM | A24, I6 | S110, S111, S113 | sim (measured `\gamma` vs the right side with measured `D`s) | derivable (no `\gamma` or full `D` function) |
| R58 | `\VAt = \Var[\,g_i\,] = \sum_{k} 2 p_k q_k\, \beta_k\, \gamma^{(t)}_k` | `eq:VA-from-gamma` L1652-L1661 | AM | A24 | S107, S113 | sim per generation | partial (`V_A` yes, `\gamma` derivable) |
| R59 | `\VYt = \VAt + V_E`; `\hsqt = \frac{\sum_k 2 p_k q_k\, \beta_k\, \gamma^{(t)}_k}{\sum_k 2 p_k q_k\, \beta_k\, \gamma^{(t)}_k + V_E}` | L1664, `eq:hsq-t` L1666-L1671 | AM | A2, I8 | S114 | sim per generation | yes (`am_quantities`: `V_Y`, `V_E`, `h2`, `h2_cov_free`, `corr_g_e`) **4bfcd8a:** quote now ambiguous (Part 6.4.1) |
| R60 | `\rhogt = \rho_y\,\frac{\VAt}{\VYt} = \rho_y\,\hsqt` for every `t` | `eq:rhog-t` L1674-L1684 | AM | A2, A20, A33, I5 | S105, S107, S114 | sim per generation (a test, not an identity: `\rho_g` and `h^2` are measured separately) | yes (`mate_correlations` + `am_quantities`; `compare_trajectory` compares with `am_trajectory`) |
| R61 | `\Var\big[x^{\perp(u)\;(t+1)}_{ik}\big] = \tfrac12\big(p_k q_k - D^{(t)}_{k/k}\big)` | `eq:seg-var-allele` L1691-L1698 | AM | A15 | S110, S115 | sim per site (offspring generation `t+1` against parents' `D_{k/k}`) | derivable |
| R62 | `\Var\big[x^{\perp\;(t+1)}_{ik}\big] = p_k q_k - D^{(t)}_{k/k}`, with `\Cov\big[x^{\perp(m)}_{ik},\, x^{\perp(p)}_{ik}\big] = 0` | `eq:seg-var-x` L1700-L1707 | AM | A15 | S110, S115 | sim | derivable (the genetic-value analog `segregation_variance` exists) |
| R63 | `fig:path-diagram-example` caption: `\Cov[g_o, g_m] = \tfrac12 V_A + \tfrac12 \rho_y V_A^2 / V_Y` (first generation of AM) | L1897 | AM (t=0 to 1) | A33, I5, I2 | S104, S31 | sim (parent-offspring `Cov(g)` in the first AM offspring generation) and sym | partial: `relative_covariance` (`A_total`, parent-offspring) with the v1-based theory **4bfcd8a:** A37-A41 in force here by the scope rule (C9) (Part 6.4.1) |
| R64 | `\bSigma = \B{F}(\bI-\B{B})^{-1}\bS(\bI-\B{B})^{-\intercal}\B{F}^{\intercal}` and its tracing form | `eq:ram` L1936, `eq:ram-trace` L1949-L1955 | n/a | none | S119 | sym (pathMgr) | n/a |

### 3.3 Part 3 counts

- **64 results** (R1-R64) plus **41 definition labels** (3.1).
- By kind (first listed in the row): **sim 44** (R1, R2, R8, R10, R11, R15-R17, R19, R21,
  R29-R46, R48-R63), **ped 11** (R6, R7, R18, R20, R22-R28), **self 7** (R3, R4, R5, R9, R12,
  R13, R14; R9 also has a sim half), **sym 1** (R64), **qual 1** (R47).
- By psgs status: **yes 14** (R4, R17, R18, R25, R26, R27, R33, R38, R44, R45, R48, R54, R59,
  R60), **derivable 28** (R1, R2, R3, R5, R8, R9, R10, R12, R13, R14, R19, R21, R29, R31, R34,
  R37, R39, R41, R46, R47, R50, R51, R52, R55, R56, R57, R61, R62), **partial 16** (R6, R11,
  R16, R20, R22, R30, R32, R35, R36, R40, R42, R43, R49, R53, R58, R63), **no 5** (R7, R15,
  R23, R24, R28), **n/a 1** (R64).
- By regime: rows valid under either regime (Section 1) R1-R28; RM-only R29-R47; AM-only
  R48-R63.
- **Not present in v2 at all**: v1's equilibrium and relative-class results that psgs already
  implements (`theory.am`: `eq:rhog-eq`, `eq:VA-eq`, `eq:VA-eq-exact`, `eq:VA-eq-correction`,
  `eq:hsq-eq`, `eq:g-seg-var`, `eq:Me-def`; `theory.relatives`: `eq:chain-weight`,
  `eq:proband-correction`, `eq:path-product`, `tab:relationship-classes`). They will return
  when Section 3's stub subsections are filled (L1712-L1750); until then a v2 report has no
  rows for them.

---

## Part 4. Existing verification code in psgw

Two bodies of code check the document today, both inside
`writeups/statistical_genetics/relative_covariance/`. Neither was run for this inventory (the
task is read-only on psgw); what follows is from their source and docstrings.

### 4.1 `simulation/` (the simulation leg; to be superseded)

Last commit `e5c9bf6` (2026-09-16), so it was written against **v1**
(`relative_covariance_v1.tex`) and the **alpha** psgs API. Its own README states the
structure: three legs per result (closed form, pathMgr oracle, simulation), a generate stage
writing pickled `Population`s to scratch, and verify notebooks that only load. It binds itself to
thesisMgr decisions D-0007 to D-0009, D-0011, D-0015, D-0017 (measured rather than nominal
parameters; pinned base-generation standardization; drift documented, not corrected;
populations tuned per relationship class; quantify agreement; "A mismatch is a finding about
the writeup").

| Module | What it checks (v1 labels) | v2 counterpart |
|---|---|---|
| `theory.py` | numeric transcription of v1 equilibrium (`eq:rhog-eq`, `eq:VA-eq`, `eq:hsq-eq`, `eq:g-seg-var`, `eq:Me-def`, `eq:VA-eq-correction`, `eq:VA-eq-corrected`), pair (`tab:g-only-cov`) and relative-class formulas (`eq:chain-weight`, `eq:proband-correction`, `eq:path-product`, `tab:relationship-classes`); 71 self-checks | none yet (v2 stubs L1712-L1750); psgs `theory.am` and `theory.relatives` hold the same transcriptions |
| `check_theory_vs_oracle.py` | `theory.py` vs the pathMgr oracle inside `figures/make_figures.py` (reaches into its private `_pedigree`, `PATH_CLS_CASES`) | none (sym leg) |
| `three_way.py` | v1 `tab:relationship-classes`: `theory.py`, psgs `predicted_cov` and pathMgr `RelativeOracle` identical as sympy expressions, 11 classes | none yet |
| `generate_populations.py` | builds and pickles populations per regime with a pinned `BaseStandardization` | replaced by the psgs/simmgr spec-sheet runner |
| `pair_structure.py` | v1 `tab:pair-2v-between`, `eq:leg-rule`: rank-one cross-mate covariance at the base generation, and zero within-individual cross-site covariance | **R50, R51, R52, R53, R49** (v2 `eq:leg-rule`, `tab:am-pair-between`, `tab:am-pair-within`), and I2, I5 |
| `equilibrium.py` | v1 equilibrium tier: `eq:rhog-eq`, `eq:VA-eq` (tested as an approximation with its `1/M_e` correction), `eq:hsq-eq`, `eq:g-seg-var`; labels identities as measurements (D-0011) | none yet; nearest are R59, R60 (`eq:hsq-t`, `eq:rhog-t`) and R62 at genetic-value level |
| `relatives_pair.py` | v1 `tab:g-only-cov` at equilibrium: mates and parent-offspring, including the `\Cov[y_m, g_o] > \Cov[g_m, y_o]` asymmetry | none yet; R63 is its first-generation special case |
| `classes_sim.py` | v1 `tab:relationship-classes`, Monte Carlo per class from `enumerate_class` | none yet; under random mating its machinery is R44, R45 |
| `assumptions.py` | diagnostics for `Constant-freq` (frequency and SD drift) and `No-inbreeding` (mate relatedness with the assortment term subtracted analytically) | **A12** and **A18/A23** (v2 has no `No-inbreeding` box; its content is A18 and A23, see C1) |
| `drift_grid_cell.py`, `drift_grid_fit.py` | pre-registered test that the `eq:VA-eq` residual equals the realized heterozygosity change (slope +1, intercept 0) | sensitivity check of **A12** and **A22** on a v1 result |
| `channel_test.py` | separates two causes of the remaining `V_A` gap: inbreeding (diagonal `a_kk`) vs off-diagonal LD decay | sensitivity of **A18/A23** vs I2-type LD; v1 `eq:VA-eq-exact` |
| `build_notebook.py`, `build_classes_notebook.py`, `verify_equilibrium.ipynb`, `verify_relationship_classes.ipynb` | generated notebooks presenting the above | none |

**It cannot run against psgs `beta`.** It imports names that do not exist there:
`popstatgensim.BaseStandardization`, `popstatgensim.GeneticEffect`,
`popstatgensim.estimation.measure_am_quantities`, `predict_VA_eq_exact`,
`predict_seg_var_exact`, `popstatgensim.traits.var_A_pinned`,
`popstatgensim.traits.hardy_weinberg_departure`, `popstatgensim.traits.effective_n_variants`,
and the `popstatgensim.pedigree` subpackage (`PathSignature`, `PedigreeGraph`,
`enumerate_class`, `chain_weight`, `predicted_cov`). Their beta homes, where they exist:
`cohort.measure.am_quantities`, `theory.am.predict_*` and `theory.am.effective_n_variants`,
`population.pedigree.Pedigree`, `population.relatives.enumerate_class`,
`theory.relatives.{PathSignature, chain_weight, predicted_cov}`; there is no
`BaseStandardization` (beta centers on `p0` always), no `GeneticEffect` (`Architecture` /
`Additive`), no `var_A_pinned` (`Truth.genic`), no `hardy_weinberg_departure`
(`am_quantities(hw_departure=True)` returns `sum_beta2_a`, `mean_a_kk`, `max_abs_a_kk`).

**Coverage of the v2 inventory by `simulation/`**: 4 results directly (R50-R53 through
`pair_structure.py`), 1 partially (R49), and diagnostics for 3 boxes (A12, A18, A23) plus I2
and I5. Nothing in Section 1 or Section 2 of v2 (R1-R47) has a simulation check there.

### 4.2 `figures/make_figures.py` (the symbolic leg; stays)

Generates the `.tikz` figures and asserts the hand-typed tables and key equations against
pathMgr (`python figures/make_figures.py --check`; the style guide, L91, requires it before a
commit and notes "Most checks still target v1's equations"). 28 check functions; the ones
written for v2 objects:

| Check | v2 items asserted | Inventory rows |
|---|---|---|
| `check_ibd_one_generation` | every cell of `tab:ibd-one-gen` (General column and the three constrained columns, by substitution into pathMgr's result), unit allele variances implied by `eq:founder-resid-var` | R19, R20 |
| `check_ibd_cpaths` | `eq:ibd-cpaths`, `eq:kinship-cpaths` on three inbred pedigrees, three ways: exact enumeration of transmissions, the coalescence-path sum, pathMgr | R16, R22 |
| `check_ibd_cousins` | `fig:ibd-cousins`: four paths of length 4, `\Theta_{ij} = 1/16`, parent-of-origin zeros | R26 |
| `check_genetic_degree` | on one outbred pedigree holding the named classes: A18 and A19 hold, `\|\Cset(i,j)\| = 2\|\widehat{\mathcal{A}}_{ij}\|`, path length, `eq:kinship-well-behaved`, `eq:kinship-degree`, the textbook degrees | R23, R24, R25 |
| `check_path_diagram_example` | `fig:path-diagram-example` caption covariances | R63 |
| `check_am_pair` | `tab:am-pair-within`, `tab:am-pair-between` entry by entry, the traced chain of `fig:am-pair`, `eq:leg-rule`, the three highlighted results | R49-R54 |
| `check_step_sib_figure`, `check_path_example`, `check_chain_digraph`, `check_pedigree_sets` | the step-sibling and path-example pedigrees' captions, mating distances, chain-digraph orientation and out-degrees (written for v1's figures, reused for v2's `fig:step-sib`, `fig:path-example`) | R6, R7 |

The other checks (`check_mated_pair_2v`, `check_allele_level`, `check_segregation_variance`,
`check_offspring`, `check_relative_table`, `check_dynamics`, `check_as_recursion`,
`check_c_recursion`, `check_state_readouts`, `check_equilibrium`, `check_g_transmit`,
`check_g_only_figure`, `check_reduced_figure`, `check_gen2_alleles`, `check_general_formulas`,
`check_genomic_relatedness`, `check_chain_formulas`, `check_path_formula`,
`check_one_step_rules`) target v1 labels. Of those, `check_g_transmit` covers the content of
v2 R11 and `check_segregation_variance` the content of R61-R62 at `t = 0`, under v1 names.

**4bfcd8a:** three new checks (`check_am_offspring`, `check_am_compounding`, `check_am_dynamics_numeric`) cover
16 new rows; `check_am_pair` now asserts tables the text no longer has (Part 6.5).

This script is pathMgr's domain (exact algebra, no sampling), not something psgs replaces; the
psgs-side design only needs to know which rows already have a symbolic leg: **R6, R7, R11,
R16, R19, R20, R22-R26, R49-R54, R61-R63** (20 rows). `fig:fractional-degree` (R27) and
`fig:double-half-cousins` (R28) are hand-drawn TikZ in the `.tex` and are not checked.

### 4.3 What the two together leave unchecked

Of the 64 results in Part 3: 20 have a symbolic check, 4 a simulation check (overlapping
on R50-R53), R64 is pathMgr's own internal identity, and **43 have neither**: R1-R5, R8-R10, R12-R15, R17,
R18, R21, R27-R48, R55-R60. Every Section 2 result (R29-R47) is in that set.

---

## Part 5. Gaps

### 5.1 Quantities psgs cannot produce yet (G)

| ID | Missing | Needed by | Notes |
|---|---|---|---|
| G1 | Genotype standardization and GRM at a **fixed** frequency (`p0`, or a supplied `p_k`) over a chosen site set including monomorphic-in-sample sites | S22, S60-S63, R2, R42, R43, A31 | `GenotypeView.blocks` and `grm` use the in-sample frequency and drop monomorphic sites; psgw uses `p_k` and all `M` variants |
| G2 | Realized IBD probability between random distinct members of one generation, since `t_B` (the document's `1/(2N_e)`), and realized mean `f_{ik}` | S96, A22, A23, R30, R31 | the realized pieces exist (`origin`, `ibd_sharing`); no estimator or record |
| G3 | MRCA machinery: `\hat t_{ij}`, `\widehat{\mathcal{A}}_{ij}`, the half/full/lineal classification by MRCA count, and a counter of `Max-MRCAs` violations | S86-S88, A19, R23, R24, R28 | `Pedigree.ancestors` gives the raw material |
| G4 | A named aggregate environmental value `e` (all non-genetic components, or `y - A_total`) usable as a value label | S7, A3, A4, R53 | `am_quantities` computes `V_E` from `y - A_total` internally only |
| G5 | Cross-value pair statistics: `\Cov(a_i, b_j)` over a relative class for two different value labels (e.g. `g_i` with `e_j`), in both orders, and the full cross-mate covariance matrix over (alleles, `g`, `e`, `y`) for rank-one tests | A3, A25, I5, R50-R53 | `relative_covariance` only pairs a label with itself |
| G6 | Pedigree paths with more than one mating chain, and a general pairwise mating distance `\dmu_{ij}` | S41, S42, S48, R6, R7 | `Pedigree.paths` stops at one mating chain; `fig:path-example` has two |
| G7 | Allele-level transmission and IBD accessors in psgw conventions: `T^{(u)}_{ik}` (psgs strand is `1 - T`), the allele segregation residual `x^{\perp(u)}_{ik}`, per-site `\Theta^{(uv)}_{ijk}` and its site average (psgs kinship is cM-weighted), expected `\widehat\Theta^{(uv)}_{ij}` split by parent of origin | S53, S55, S72, S79, R9, R16, R20, R61 | all derivable from strand records and `origin`; none exposed |
| G8 | Possible transmission chains and coalescence paths (`\Tset`, `\Cset`, `\|\Cpath\|`) | S83, S84, S90, R22-R24 | implemented only in psgw `make_figures.py::_ibd_cpath_sum`; arguably pathMgr's |
| G9 | Realized IBD with a baseline `t_B` later than the founders | S69, A16, A17 | psgs IBD is "since the founders"; expected kinship already takes `base_generation` |
| G10 | Full disequilibrium matrices `D^{(t)}_{kl}`, `D^{(t)}_{k/l}` (off-diagonal, unstandardized) and the allelic marginal slope `\gamma^{(t)}_k` centered on `p0` | S110-S113, R55-R58 | `am_quantities` gives only diagonal summaries; `gwas` gives genotype slopes with in-sample centering |
| G11 | Resampling without re-simulating: new founder alleles under fixed transmission records (R15), and new effect draws on fixed genotypes (R35-R36, A27, A28) | R15, R35, R36, R40 | the store accepts given transmissions and founders (`add_generation(transmission=)`, `from_arrays`); effect redraws today need `add_trait` under a new name |
| G12 | Genome-wide `\bar\ell` (sum of squared genotype correlations with every variant, not windowed) | S103, A30, R40 | `ld_scores` is windowed in cM |
| G13 | Structural predicates over a spec: "only `Additive` and `Noise`", "no `Interaction` between genetic and environmental components", "unlinked map", "symmetric effect distribution", ... | every S check in Part 2 | `pop.spec()` is plain JSON, so these are cheap to write; nothing exists. This is the core of the requested API |
| G14 | Ensembles: expectations over replicate populations and the replicate variance of a statistic | I1, A30, R38, R40 | simmgr's territory (shared populations, fan-out) |
| G15 | Simulation on designed pedigrees (inbred parents, double first cousins, long mating chains) rather than on what random mating produces | R19, R20, R27, R28, A19 | `Pedigree.from_individuals` gives exact pedigree checks; genomes on a hand-built pedigree need `GenomeStore.from_arrays` plus traits, with no convenience API. psgw's `simulation/README.md` names the same gap ("designed-pedigree mode") |
| G16 | (Reverse gap) psgs implements v1 results that v2 does not contain yet. **4bfcd8a:** narrowed (Part 6.6) | `theory.am`, `theory.relatives`, `compare_to_theory` | their docstrings cite v1 labels (`eq:rhog-eq`, `eq:chain-weight`, ...); they need re-pointing when v2's Section 3 is filled |

### 5.2 Statements too vague to check without a decision (V, Q)

| ID | What is vague | Where | Options |
|---|---|---|---|
| V1 | What `p_k` is in a simulation: the model's expected allele (`eq:allele-freq`), the founder spectrum's draw, or psgs's realized founder frequency `p0` | S18, A12, every standardized quantity | `p0` matches psgs centering and the earlier decision D-0009 (pinned base standardization). Since D-0099/D-0101 (2026-12-08) `p0` is the founder model's root (ancestral) frequency |
| V2 | Which reading of `Constant-freq` a check enforces: the stated expectation (holds under neutral drift) or realized frequencies (fail with drift), and with what tolerance | A12, C3 | realized drift against a tolerance tied to the downstream effect on `V_A` (a sensitivity check) |
| V3 | `V_A` and `\VAo`: realized `\Var[g]` in the population (`eq:additive-variance`) vs genic `\sum 2p_kq_k\beta_k^2` (L1661) vs `M\sigma_\beta^2` (A30) | S31, S108, C5 | psgs has all three; each row of Part 3 needs one named |
| V4 | `Random-mating` across sexes: the box makes every pair equally likely and lists "no modeling of sex"; psgs pairs only females with males | A21, R32 | accept sex-stratified random pairing as satisfying A21, or flag it |
| V5 | What an expectation averages over (I1): individuals of one population, variants (effects as "uncertainty in distinguishing individual variants"), or replicate populations | A9, A26-A28, A30, R35-R40 | the user's call; it decides whether checks are within-run or ensemble |
| V6 | `M`: every site in the genome map, or the causal sites; and over which sites `A_{ij}` is computed | S13, S60, A26, A30 | `n_causal = n_sites` removes the question for the checks that need it |
| V7 | `Large-Ne`: "large for the purposes of downstream approximations" has no threshold | A22 | define by the tolerance of named downstream approximations (A23, I9, `eq:var-x`) in a sweep over `N` |
| V8 | Dominant path: "best" "depends on the specific applications discussed later" | S50 | psgs picks the largest-covariance path; the v2 text has not yet said |
| V9 | Well-behaved pedigree is "somewhat arbitrary" | S85 | operational definition: A17 + A18 + A19 hold for the pair |
| V10 | Scope of `Unrelated-mates` and `Max-MRCAs` (C1) | A18, A19, A23 | scoped to `sec:ibd-well-behaved`, or in force everywhere |
| V11 | "Breaks" vs "revokes" (C2) | A3, A4, A23, A25, A28, A30-A32 under AM | treat "breaks" as revocation, or report as in force and failing |
| V12 | Independence vs uncorrelatedness: A2-A4, A24, A25 say `\perp`; a simulation tests moments | Part 2 | which moments (first cross moments only, or also squares) count as confirming independence |
| V13 | `Primary-AM`: whether `\rho_y` means the spec's `r` or the measured correlation; "at the time of mating"; whether I5 (all cross-mate covariance through `y`) is part of the assumption | A33, I5, I7 | measured (D-0009) and I5 as an explicit companion assumption |
| V14 | Tolerances for approximations: the document gives an error scale only for A30 (its CV formula) and A23 (`p_kq_k/(2N_e)`); none for I9 or the `\approx` in `eq:cov-grm` onward | Part 2.4 | a per-approximation tolerance policy |
| V15 | "Hierarchy of information" is qualitative ("granularity") | R47 | one reading in R47; needs the user's confirmation |
| Q1 | `\E[y_i y_j \mid \Iinfo_{ij}] = \Cov[y_i, y_j \mid \Iinfo_{ij}]` needs `\E[y_i \mid \Iinfo_{ij}] = 0`, unstated | L1218, R33 | holds for the conditioning sets used in Section 2 under A21; worth stating |
| Q2 | `eq:cov-geno-effects` drops `e` from `\E[\cdot \mid \bX, \bbeta]` using A24, A25, A4, but those are pairwise statements; the step needs each `e_i` independent of the whole genotype matrix jointly and `e_i \perp e_j` given `\bX` | L1254, R34 | strengthen A25 / A4 to joint statements, or note the gap |

### 5.3 The five hardest items to check

1. **A28 `Effects-genotype-independence`** (the "beta-leak"). A statement about conditional
   moments of effect sizes given the entire genotype matrix. Under the document's
   fixed-effects reading it needs either replicate effect draws on fixed genotypes (G11) or a
   low-power cross-site regression of genotype covariance on `\beta_k\beta_l`; it holds by
   construction under random mating, and AM, where it fails, is never said to revoke it (C2).
2. **A31 `Kinship-screened` and A32 `Degree-screened`.** Conditional-expectation equalities
   over pairs. `A_{ij}` and `\Theta_{ij}` (and `\Theta` and degree) are nearly collinear in
   relatives, so the test needs very many pairs, distant relatives, and `A_{ij}` at true
   frequencies over all causal sites (G1).
3. **A19 `Max-MRCAs`** (with A18 `Unrelated-mates`). An all-pairs pedigree property with no
   MRCA machinery in psgs (G3), eventually false in any closed finite population, and entangled
   with the scope conflict C1.
4. **A3, A4, A25** (gene-environment and environment independence across all pairs). The
   user's own example: independence, not just correlation, for every pair of individuals; the
   concrete version is a per-relative-class grid of cross-value statistics (A3 lists 18 comparisons) that psgs cannot compute yet (G4, G5), and under AM they are known to fail while
   still in force by the scope rule (C2).
5. **A22 `Large-Ne`.** Purely a sensitivity assumption: no threshold (V7), defined through a
   probability psgs does not measure (G2), implicitly generation-dependent, and justified only
   through A23, I9 and `eq:var-x`, so checking it means sweeping `N` and judging several
   downstream errors at once.

Runner-up: R15 (`eq:ibd-founder`, IBD as a correlation given `\Tinfo`), which needs founder
alleles redrawn under fixed transmissions (G11).

---

## Summary of counts

| Category | Count |
|---|---|
| Symbols and terms in force (Part 1) | 119 (S1-S119), plus 5 in the do-not-edit draft (M1-M5) and 10 notation clashes |
| Boxed assumptions / approximations (Part 2) | 34: 31 assumptions, 3 approximations; 2 explicit end-of-scope events (A13 replaced, A21 revoked) |
| by primary type | structural 27, derived 6, sensitivity 1 (6 with a sensitivity component, 22 with a derived component, 7 true by construction in psgs) |
| Implicit assumptions / unboxed approximation steps | 13 (I1-I13) / 8 |
| Conflicts in the document's assumptions | 7 (C1-C7) |
| Checkable results (Part 3) | 64 (R1-R64), plus 41 definition labels; sim 44, ped 11, self 7, sym 1, qual 1 |
| psgs status of the 64 | yes 14, derivable 28, partial 16, no 5, n/a 1 |
| Covered by existing psgw code (Part 4) | 20 symbolically (`make_figures.py`), 4 by simulation (`simulation/`, v1-era, cannot run on beta), 43 by neither |
| Gaps (Part 5) | 16 missing psgs capabilities (G1-G16), 17 decisions (V1-V15, Q1-Q2) |
| At 4bfcd8a | see Part 6.8 |

---

## Part 6. Delta for psgw 4bfcd8a

Every item in this part is new or changed at **4bfcd8a**. Parts 1 to 5 above keep their
f0d1518 line numbers. Where an earlier row changed, it carries a short "4bfcd8a:" note that
points here.

### 6.0 Source and how to read this part

- **Source.** The same file at commit `4bfcd8a` (2026-12-01, "relative_covariance v2: first
  generation of offspring, AM dynamics ported from v1"), on `origin/restructure`; the local
  `restructure` branch was still at f0d1518 when read. 2469 lines. **Every `Lnnn` in Parts 6
  and 7 is a line of 4bfcd8a.** It was read with `git show` into scratch. The user's checkout
  was not touched, and nothing in psgw was edited.
- **What changed.** Only Section 3 changed. Lines L1-L1499 are identical, and L1500 changes one
  word ("a fixed assortative mating strength"). `sec:am-first-gen-mates` moved from before
  "Commonly-used terms" to after "Segregation variation" (L1629) and was rewritten. The
  previously empty subsections `sec:am-first-gen-offspring` (L1679), `sec:am-compounding`
  (L1791) and `sec:am-equilibrium` (L1968) are now filled. After old L1719, every line is
  shifted by +421, so the appendices moved by +421 lines (old L1897 is now L2318) without
  textual change. The do-not-edit marker still follows `sec:am-given-genotypes` (L2170).
  - Removed: `tab:am-pair-within`, `tab:am-pair-between`, `item:rhog-hsq` (Result 3), the
    sentence that made two variants a temporary assumption, the base-generation justification
    ("since the mates are themselves the offspring of random mating"), and the sentences that
    said assortative mating "breaks" GE-indep-across, GE-joint-indep-across and Env-indep.
  - Added: seven boxes (one of them inside a tracked deletion), 30 labeled displays, two
    `sidewaysfigure` path diagrams (`fig:am-offspring`, `fig:am-reduced`), and a `\toself` at
    L1789, "I haven't fully revised the next two sections" (Compounding and Equilibrium).
  - Revision markup: there are 20 `\add{...}`, 8 `\remove{...}` and one
    `\begin{removed}...\end{removed}` block (L1821-L1829). `tex/config.sty` (L61-L63) calls
    this scaffolding "meant to be stripped once the revision is accepted". `\remove` and
    `removed` mark deleted text and `\add` marks inserted text.
  - No dangling references; the new citation keys (`Sunde2024NatComm`, `OConnor2019AJHG`) are in
    `bib/references.bib`.
- **Re-derivation.** I re-derived every new result by hand. I then iterated the exact
  allele-level covariance recursion (the path model of `fig:am-reduced`, unlinked sites, primary
  assortment) in numpy for 5 and 200 variants, with effects drawn at random. This is arithmetic,
  not a simulation. Each new result is compared with that iteration. 6.4 says "confirmed" when a
  result agrees, and otherwise says what was found.

### 6.1 Sync findings against 4bfcd8a (step 1)

How the findings were produced:
- **Code.** popstatgensim branch `wt/worker-popstatgensim-20261201-024128` (commit `859f861`,
  "check sync: sync lock ..."), used as `PYTHONPATH`.
- **Translation.** psgw `verification` at `c5f1dbc`, extracted with `git archive` together with
  `tex/`.
- **Steps.** First `check sync DIR --tex <f0d1518 .tex> --lock <scratch>/sync.lock --accept`
  (182 anchors), then `check sync DIR --tex <4bfcd8a .tex> --lock <scratch>/sync.lock` (text and
  `--json`).
- **Baseline.** Before the lock, the same translation against f0d1518 gave exit 0: no errors, no
  coverage warnings, and 14 `missing_rests_on` notes.

**Against 4bfcd8a: exit 1, 65 findings.**

| kind | count | class | what they are |
|---|---|---|---|
| `stale_anchor` | 21 | error | the three `partial_ends` quotes of GE-indep-across, GE-joint-indep-across, Env-indep (E1, E2); I2's quote (E4); I12's quote and its `until` (E5); 6 claims on `tab:am-pair-within` and 4 on `tab:am-pair-between` (tables removed); R52, R53, R54, R54/variant-sum (rewritten or removed); R59 (its quote `$\VYt = \VAt + V_E$` now occurs twice, L1581 and L1891: needs `near:`) |
| `untranslated_box` | 7 | coverage | Founder-equilibrium, Unlinked (inside the `removed` block, G17), AM-equilibrium, Large-Me, Moderate-AM, Uniform-inflation, VA-inflation |
| `unclassified_display` | 28 | coverage | every new label except the two `sidewaysfigure` ones, which the tool does not see (G18); 4 of the 28 (`eq:Me-def`, `eq:Me-bound`, `eq:gamma-eq-approx`, `eq:VA-eq`) sit inside boxes and are covered once those boxes have entries |
| `missing_rests_on` | 6 | note | unchanged notes from Sections 2-3 (the R53/R54 and `eq:leg-rule` notes of the baseline went with their anchors) |
| `reordered` | 3 | note | `fig:am-pair`, `eq:leg-rule` and the `\Cov[e_m, e_p]` quote moved relative to the other anchors (`sec:am-first-gen-mates` now comes after the disequilibrium definitions) |
| `changed_statement` | 0 | warning | no box and no definition display changed text |
| `changed_equation`, `unknown_symbol` | 0 | error | no anchored claim's LaTeX changed; macros are expanded before matching, so raw forms such as `V_A^{(1)}`, `h^2_{(1)}`, `\rho_g^{(t-1)}` match the existing generation templates |
| `possible_scope_event` | 0 | note | the heuristic needs an `\assumptionid` next to a scope word. It caught none of the nine scope events of 6.3.2, because the new text cites no ids at them. Withdrawn scope events still show up, as stale anchors |

Coverage against 4bfcd8a: 41 boxes in the source (33 translated, 1 todo, 7 untranslated),
120 labeled displays (47 claims, 37 definitions, 8 skipped, 28 unclassified); 113 symbols; 118
claims (101 active).

### 6.2 Symbols and terms (Part 1 continued)

#### New (S120-S125)

| ID | Symbol / term | Macro | Definition (verbatim where defined) | Kind | Where | psgs today |
|---|---|---|---|---|---|---|
| S120 | founder generation, `t=0`; base population, `t \leq 0` | | "We begin at the founder generation, $t=0$." `tab:am-recursion` column "$t \leq 0$ base pop.", caption: "its ancestors mated at random, so $\gamma$ and both disequilibrium coefficients take these values at every $t \leq 0$" | index value; term | L1630, L1906-L1965 | partial: psgs's founders (generation 0) or the generation of a scenario's `generation_origin`; which one is the document's `t = 0` is V16 |
| S121 | transmission edges and the segregation residual as a path-diagram source | | "we can model transmission by drawing an edge from each parental allele to their respective inherited allele in the offspring and adding an exogenous source of variance, the segregation residual. The directed edges have a coefficient of $\tfrac12$" | graph object (path model) | L1682-L1683, `fig:am-offspring` L1685-L1696 | n/a (pathMgr); the residual variance is S55/S115 |
| S122 | autonomous, second-order, nonlinear difference equation; fixed point; contraction | | "\emph{autonomous} because the update rule is the same at every generation, and second-order because it reaches back two of them"; "a \emph{fixed point}: a $\gamma$ that the update leaves unchanged" | terms | L1901-L1904 | n/a |
| S123 | intergenerational equilibrium; the `(\mathrm{eq})` quantities `\gamma^{(\mathrm{eq})}_k`, `D^{(\mathrm{eq})}_{kl}`, `D^{(\mathrm{eq})}_{k/l}`, `\VAeq`, `\VYeq`, `\hsqeq`, `\rhogeq` | `\VAeq`, `\VYeq`, `\hsqeq`, `\rhogeq` | AM-equilibrium: "the covariances have stopped changing from one generation to the next"; "we look for a $\gamma$ satisfying $\gamma^{(t+1)}_k = \gamma^{(t)}_k = \gamma^{(t-1)}_k$, which we write $\gamma^{(\mathrm{eq})}_k$" | equilibrium values (site, site pair, population) | L1969-L1975, L1977-L2140 | no: the design's equilibrium window (design 4.5, `on: {generation: eq}`) is not implemented (G19). `theory.am.predict_*` give the closed forms |
| S124 | `\mueq`, co-path coefficient at equilibrium | `\mueq` = `\mu^{(\mathrm{eq})}` | "We write $\mueq := \rho_y/\VYeq$ for the co-path coefficient at equilibrium, so that $\rhogeq = \mueq\,\VAeq$" (inside `\add{}`) | population parameter (equilibrium) | L1977 | derivable: measured `rho_y / var(y)` over the equilibrium window (G19) |
| S125 | `M_e`, effective number of variants | | `M_e \;:=\; \frac{\big(\VAo\big)^2}{\sum_k \big(2 p_k q_k \beta_k^2\big)^2}`; "$M_e = M$ when all variants \add{explain the same share of the additive variance}" | population parameter | `eq:Me-def` L2003-L2005 (inside Large-Me), L2006 | yes: registered quantity `M_e` (`quantities/site.py`, standardized at the reference frequencies over the causal sites) and `theory.am.effective_n_variants` |

#### Existing symbols with new uses

| ID | New use at 4bfcd8a | Where |
|---|---|---|
| S105, S107 | `\rhogo` is now defined only through `eq:rhog-t` at `t = 0` (old Result 3 removed); "rearranging Equation~\eqref{eq:rhog-t} to $\rho_y/\VYo = \rhogo/\VAo$" | L1719, `tab:am-recursion` |
| S107, S114 | written without macros: `V_A^{(1)}`, `V_Y^{(1)}`, `V_Y^{(t-1)}`, `\rho_g^{(t-1)}`, `h^2_{(1)}` (= `\hsqt` expanded at `t = 1`) | `tab:am-recursion`, L1891, L1896 |
| S110, S111 | literal generations `D^{(0)}`, `D^{(1)}`, `D^{(2)}`, offsets `D^{(t+1)}`, `D^{(t-1)}`, and `D^{(\mathrm{eq})}` | L1640-L2140 |
| S113 | `\gamma^{(0)}_k`, `\gamma^{(1)}_k`, `\gamma^{(t\pm1)}_k`, `\gamma^{(\mathrm{eq})}_k` | L1644-L2033 |
| S115 | `x^{\perp(u)\;(t+1)}_{ik}` as an underbrace of `eq:gamma-recursion` and a row of `tab:am-recursion` | L1881, L1906-L1965 |
| S20, S21 | with individual literals: the parents' alleles `x^{(u)}_{mk}`, `x^{(v)}_{pl}` and genotypes `x_{mk}`, `x_{pl}`; offspring `i`, `j` | L1674, L1708-L1710, `tab:am-relatives-gen1` |
| S118 | co-path coefficient instances `\rho_y/\VYo` (L1668, L1715), `\rho_y/\VYt` (L1814), `\rho_y/V_Y^{(1)}` (L1805), `\mueq` (S124) | |
| S88 | relations of `tab:am-relatives-gen1`: "self" `(i, i)`, "full siblings" `(i, j)`, "parent--offspring" `(m, i)`, the parent in generation 0 and the offspring in generation 1 | L1769 |

Not in force: `B^{(m)}_{ok}`, v1's transmission indicator, appears only inside the deleted
Unlinked box (L1825).

#### Notation clashes (continuing 1-10)

11. `j` is a **site** index in `eq:gamma-closed` (L1895-L1897) and in "$\VAt = \sum_j 2 p_j q_j
    \beta_j \gamma^{(t)}_j$" (L1891). Everywhere else `j` is the second **individual** of a pair,
    including `tab:am-relatives-gen1` in the previous subsection ("full siblings is $(i, j)$").
    The translation's templates type an index by its slot, so `p_j` is a site there. A claim
    that binds `j` in `for` cannot also use `j` as a site.
12. In `eq:D-gametic-recursion`, `i` is the **generation-$t$ parent** ("where $i$ is the
    generation-$t$ parent", L1835). The left side `D^{(t+1)}_{kl}` belongs to the offspring, and
    in the rest of the subsection `i` is the offspring (e.g. `x^{(m)}_{ik}`, L1704-L1708).
13. "Founders". In Section 1.6 the founders are the baseline generation `t_B` of the IBD
    definitions (S71, S78; Outbred-founders). In Section 3 they are the generation `t = 0` that
    first mates assortatively (S120; Founder-equilibrium). The two coincide only if the baseline
    is placed at the start of assortative mating (V16).

Counts: 6 new numbered symbols and terms (S120-S125), 8 existing symbols with new uses, 3 new
notation clashes (11-13), and 1 symbol that is not in force.

### 6.3 Assumptions and approximations (Part 2 continued)

#### 6.3.1 The new boxes

**7 new boxes** in the source, numbered `A35`-`A41` in document order: 5 assumptions and 2
approximations. One of the assumptions (A36) sits inside a tracked deletion and is never in
force. No existing box changed its statement (`changed_statement` 0).

##### A35 `[Founder-equilibrium]` assumption, "Founders are in Hardy--Weinberg and linkage equilibrium" (4bfcd8a)
- **Statement** (L1633-L1637): "All founder alleles within an individual $i$ are uncorrelated with
  each other, within or across variants:" `\Cov\big[x^{(u)}_{ik},\, x^{(v)}_{il}\big] \;=\; 0
  \qquad \text{unless } u = v \text{ and } k = l .`
- **Related**: "Hardy--Weinberg equilibrium (same variant, different gametes) and linkage
  equilibrium (different variants); founders descend from many generations of random mating."
- **Introduced** `sec:am-first-gen-mates` L1633. **Revoked**: never. It puts the old implicit I2
  in a box (I2's anchor sentence is gone, E4). It also covers the within-individual half of I3
  (C4); I3's other half, no correlation between founders (no structure), stays implicit.
- **Type**: S then D. Which one decides depends on V16:
  - If the document's `t = 0` is psgs's founder generation, the check is structural:
    `founders.in_equilibrium` and `genome.is_unlinked`.
  - With a random-mating burn-in (`am_from_rm` today, `generation_origin: {phase: 1}`), the
    `t = 0` generation is in Hardy-Weinberg and linkage equilibrium only up to drift and
    finite-sample LD. The check is then derived: at `t = 0`, `D^{(0)}_{k/l}` (all `k, l`) and
    `D^{(0)}_{kl}` (`k \neq l`) against 0 (R65), and `V_A` against the genic `\VAo` (the old I2
    checks).

##### A36 `[Unlinked]` assumption, "Variants are independently segregated" (4bfcd8a; deleted, never in force)
- **Statement** (L1824-L1828): "The transmission indicators of different variants are
  independent: for $k \neq l$, $B^{(m)}_{ok} \perp B^{(m)}_{ol}$, and likewise on the paternal
  side. Equivalently, every pair of causal variants recombines with probability $\tfrac12$ in
  every meiosis."
- **Related**: "free recombination, no physical linkage".
- **Introduced** L1824, inside `\begin{removed}` (L1821-L1829), together with its lead-in "To
  make derivations easier, we also assume ...". config.sty defines `removed` as the block form of
  `\remove`, that is, text being taken out. The box is therefore deleted text and never in force.
  Its content is already A15 Independent-assortment, which L1831 cites instead. It still uses
  v1's `B` for the transmission indicator (v2 uses `T`).
- **Type**: S (`genome.is_unlinked`), moot. The sync tool reports it as an untranslated box
  (G17).

##### A37 `[AM-equilibrium]` assumption, "Intergenerational equilibrium" (4bfcd8a)
- **Statement** (L1972-L1975): "Assortment has been operating at the same strength for long
  enough that the covariances have stopped changing from one generation to the next."
- **Related**: "equilibrium assortative mating; reached after roughly six to ten generations
  \citep{Sunde2024NatComm}."
- **Introduced** `sec:am-equilibrium` L1972. **Revoked**: never. By the scope rule it is in force
  to the end of the document, including Appendix B's first-generation caption (C9).
- **Type**: D + Sens.
  - Derived: over an equilibrium window (design 4.5, `equilibrium: {from: t}`), no trend in
    `\gamma^{(t)}_k` (per site), `D`, `\VAt` or `\rhogt` across the window's generations. This is
    the automatic no-trend check of design 4.5.
  - Sensitivity: the generation at which the window starts.
  - Sizing from theory (psgs `theory.am.am_trajectory`, `h^2_0 = 0.5`, `r = 0.5`): `V_A` is
    3.5% from its equilibrium at `t = 6`, 0.9% at `t = 10`, 0.4% at `t = 12` and 0.03% at
    `t = 20`, and the gap shrinks by a factor of about 0.7 per generation. An exact claim at the
    2% tolerance therefore needs the window to start at `t >= 9`, and `t >= 12` leaves a
    margin.
  - Not evaluable today (G19).

##### A38 `[Large-Me]` assumption, "The additive variance is spread across many variants" (4bfcd8a)
- **Statement** (L2001-L2018):
  - It defines `M_e` (`eq:Me-def`, S125) and then: "Specifically, we assume that the effective
    number of variants is large:" `M_e \;\gg\; 1 .` "Equivalently, no single variant explains an
    appreciable share of the additive variance."
  - It derives `eq:Me-bound`, `\frac{2 p_k q_k \beta_k^2}{\VAo} \;\leq\; \frac{1}{\sqrt{M_e}}`
    "for every $k$", so "$M_e \gg 1$ forces every variance share below $M_e^{-1/2} \ll 1$".
- **Related**: "the polygenic, or infinitesimal, model with large $M$; $M_e$ is estimable from
  summary statistics \citep{OConnor2019AJHG}."
- **Introduced** L2001. **Revoked**: never. Justifies A40 and A41 together with A39.
- **Type**: Sens (+ D). As with A22 Large-Ne, "$\gg 1$" has no threshold (V21). The assumption is
  as good as the approximations it justifies, whose stated errors are
  `\frac{2\rhogeq}{1-\rhogeq} \cdot \frac{2p_kq_k\beta_k^2}{\VAo}` (A40) and
  `\frac{\rhogeq}{2(1-\rhogeq) M_e}` (A41).
  - Check: sweep the number of causal sites (and the effect distribution), find where A40 and
    A41 trip, and report the scenario's `M_e` (psgs `M_e`).
  - The box holds two labeled displays: `eq:Me-def` is a definition and `eq:Me-bound` a self
    check (R87).

##### A39 `[Moderate-AM]` assumption, "Assortment is not maximal" (4bfcd8a)
- **Statement** (L2020-L2023): "The genetic correlation between mates stays bounded away from its
  ceiling, $\rhogeq < 1$, so that $1 - \rhogeq$ is not close to zero."
- **Related**: "any trait that is not both highly heritable and highly assorted."
- **Introduced** L2020. **Revoked**: never. Justifies A40 and A41.
- **Type**: Sens (+ D). "Bounded away" has no threshold (V21).
  - Derived: the measured `\rhogeq`.
  - Sensitivity: sweep `r` (and `h^2_0`), with A40 and A41 as targets.
  - By `eq:rhog-eq`, `\rhogeq` reaches 1 only when `\rho_y = 1` and `h^2_0 \geq \tfrac12`. The
    related text says exactly this.

##### A40 `[Uniform-inflation]` approximation, "Assortment inflates every variant's marginal effect size alike" (4bfcd8a)
- **Statement** (L2025-L2034): `eq:gamma-eq-approx`, `\gamma^{(\mathrm{eq})}_k = \frac{2\beta_k}{(1-\rhogeq) +
  \sqrt{(1-\rhogeq)^2 + 4\,\mueq\, p_k q_k\,\beta_k^2}} \approx \frac{\beta_k}{1-\rhogeq}`, with
  the term under the root marked "negligible". "Every variant is therefore inflated above its
  base-population value $\beta_k$ by the same factor $1/(1-\rhogeq)$, whatever its effect size."
- **Justification** (L2035-L2040):
  - The neglected term, relative to the one it sits beside, is
    `\frac{4\,\mueq\, p_k q_k\,\beta_k^2}{(1-\rhogeq)^2} = \frac{2\,\rhogeq}{1-\rhogeq} \cdot
    \frac{2 p_k q_k \beta_k^2}{\VAo}`, "using $\mueq = \rhogeq/\VAeq$ together with the $\VAeq =
    \VAo/(1-\rhogeq)$ that this approximation itself yields below".
  - "The first factor is bounded by Moderate-AM and the second is small by Large-Me via
    Equation~\eqref{eq:Me-bound}, so neither alone suffices. All that's required is that the
    product of the two is close to 0."
- **Introduced** L2025. **Revoked**: never.
- **Type**: D + Sens. Derived at equilibrium: per site, `\gamma^{(\mathrm{eq})}_k` against
  `\beta_k/(1-\rhogeq)`, judged as a regression across sites (slope 1). Its `error_scale` is the
  per-site term above, which is at most `\frac{2\rhogeq}{1-\rhogeq} M_e^{-1/2}` by
  `eq:Me-bound`.
  - Numerically (exact recursion, `\rhogeq \approx 0.29`): with 200 variants (`M_e \approx 78`),
    `\gamma (1-\rhogeq)/\beta` lies in [0.9926, 1.0000]; with 5 variants (`M_e \approx 2.6`) it
    lies in [0.906, 0.993].
  - The justification sizes the term with A41's own result (acknowledged in the text; see Q3).

##### A41 `[VA-inflation]` approximation, "The additive variance inflates by a single factor" (4bfcd8a)
- **Statement** (L2081-L2085): "The bracketed correction in Equation~\eqref{eq:VA-eq-correction}
  is negligible, leaving the additive variance at equilibrium as the base-population value scaled
  by one factor that depends on nothing but the genetic correlation between mates:" `\VAeq \;=\;
  \frac{\VAo}{1-\rhogeq}` (`eq:VA-eq`).
- **Justification** (L2086-L2090): a relative error of `\frac{\rhogeq}{2(1-\rhogeq)} \cdot
  \frac{1}{M_e}`, "small by Large-Me and bounded by Moderate-AM. The error is signed: dropping
  the term \emph{overstates} $\VAeq$".
- **Introduced** L2081. **Revoked**: never.
- **Type**: D + Sens.
  - Derived at equilibrium: `\VAeq` against `\VAo/(1-\rhogeq)`, relation `≈` (the box writes `=`,
    C10). `error_scale` is `\rhogeq/(2(1-\rhogeq)M_e)`, and a sign check that the prediction
    exceeds the measurement.
  - Numerically: the relative overstatement is 0.00266 against a predicted 0.00267 with 200
    variants, and 0.0722 against 0.0747 with 5 variants.
  - `\VAo` is the genic variance (convention V3, C5).

#### 6.3.2 Scope events at 4bfcd8a

| ID | Event | Where | Effect | Translation now |
|---|---|---|---|---|
| E1 | The sentence "which breaks \assumptionid{GE-indep-across} and \assumptionid{GE-joint-indep-across}" is gone. Item 2 now reads "One mate's environment is correlated with the other's genetic value and environmental value; [...] Despite one mate's genotype or environment not causally affecting the other's, the two still become correlated due to the phenotypic matching." | L1675-L1676 | The mates-only partial revocation (D-0034) has lost its anchor, while the text still states the covariances that violate both boxes (C12, V18) | `partial_ends`: stale |
| E2 | "breaking \assumptionid{Env-indep}" is gone; `\Cov[e_m, e_p] = V_E^2\rho_y/\VYo` is still stated | L1675 | As E1, for Env-indep | `partial_ends`: stale |
| E3 | New: "Our earlier result that genetic and environmental values become correlated across mates causes the same genetic-environmental value correlation to appear in parent-offspring pairs", with `\Cov[e_m, g_i] = \rho_y\VAo V_E/(2\VYo)` (L1781) | L1787 | Contradicts GE-indep-across, and at the allele level GE-joint-indep-across, for parent-offspring pairs. No id is cited, so no tool flags it | Not represented (the entries' notes already expect these rows to fail) |
| E4 | Implicit I2 put in a box as A35 Founder-equilibrium | L1633 | A35 is in force from L1633; I2's anchor is gone | I2: stale |
| E5 | Implicit I12 (two variants, temporarily) withdrawn. Only the captions keep it: "For clarity, only two variants are shown" (L1659) and "for two variants, $k$ and $l$" (L1689, L1802) | L1659 | I12 no longer exists | I12 and its `until`: stale |
| E6 | A36 Unlinked introduced inside a `removed` block | L1821-L1829 | Never in force | untranslated box |
| E7 | `\toself{I haven't fully revised the next two sections}` just before `sec:am-compounding` | L1789 | Not an end of scope, but the user marks Compounding and Equilibrium as unrevised, so entries anchored there are provisional (V19). The sync tool blanks `\toself`, so nothing reports it | none |
| E8 | A37 AM-equilibrium starts | L1972 | In force to the end, including the first-generation caption of Appendix B (R63, C9) | untranslated box |
| E9 | A section-scoped convention: "Throughout this section, assume all quantities are their expectations conditioned on $\Pinfo$ and $\bbeta$ unless stated otherwise." | L1511-L1513 | Implicit I14, scoped to "this section" (V17) | none |

#### 6.3.3 In-force timeline, new sections

| ID | Tag | Kind | Introduced | Ends | Primary type |
|---|---|---|---|---|---|
| A35 | Founder-equilibrium | assumption | L1633 | | S, D |
| A36 | Unlinked | assumption | L1824 | deleted text (inside `removed`): never in force | S |
| A37 | AM-equilibrium | assumption | L1972 | | D, Sens |
| A38 | Large-Me | assumption | L2001 | | Sens, D |
| A39 | Moderate-AM | assumption | L2020 | | Sens, D |
| A40 | Uniform-inflation | approximation | L2025 | | D, Sens |
| A41 | VA-inflation | approximation | L2081 | | D, Sens |

The boxes of Part 2 keep their lines (A1-A34 all lie before L1500). The rule is still
mechanical. From L1633 on, the set in force is A1-A12, A14-A20 and A22-A35 (A13 replaced, A21
revoked). The translation also revokes A28 and I4 together with A21, provisionally (D-0034).
Then:

| position | adds | in force there |
|---|---|---|
| `eq:D-gen0` (L1640) to `tab:am-recursion` (L1964) | A35 | the set above. The partial ends of A3, A4, A25 for mates (and for parent-offspring from L1787) depend on V18 |
| `eq:gamma-eq-quadratic` (L1979) on | A37 | + A37 |
| `eq:Me-bound` (L2013) on | A38 | + A38 |
| `eq:gamma-eq-approx` (L2026) on | A39, A40 | + A39, A40 |
| `eq:hsq-eq` (L2093) to the end, appendices included | A41 | + A41 |

Implicit assumptions in force over the new sections: I1, I3, I5-I11, I13 (Part 2.4), I14 and
I15 (below). I2 is replaced by A35; I12 is withdrawn.

#### 6.3.4 Implicit assumptions (continuing I1-I13)

| ID | Claim the text relies on (verbatim where it exists) | Where | Used by | Type and check |
|---|---|---|---|---|
| I14 (4bfcd8a) | "Note that derivations from path analysis are akin to conditioning on the pedigree, $\Pinfo$, and effect sizes, $\bbeta$, but averaging across genotypes, $\Ginfo$, environments, $\Einfo$, and transmission states, $\Tinfo$. Throughout this section, assume all quantities are their expectations conditioned on $\Pinfo$ and $\bbeta$ unless stated otherwise." | L1511-L1513 | every result of `sec:am-dynamics` (or of all of `sec:am`: V17) | A reading that settles I1/V5 for Section 3. In one simulated population, `\bbeta` is fixed (psgs draws effects once per trait), and a moment over the individuals (or the pairs of a named relation) of one generation averages over `\Ginfo`, `\Einfo` and `\Tinfo`; "given `\Pinfo`" is the relation the claim names. This is the existing convention `expectation: within_population`, so nothing extra is measured |
| I15 (4bfcd8a) | The individuals who mate carry their generation's within-individual covariances: matching decides who pairs with whom, not who mates. f0d1518 stated this with the removed table ("the covariance between two variables belonging to the same individual remains unchanged", old L1520); 4bfcd8a uses it without saying so | L1674 (`\Cov[x^{(u)}_{mk}, y_m] = p_kq_k\gamma^{(0)}_k`), L1812-L1814 (the parents' `\gamma^{(t)}_k`) | R52, R70, R72, R75 | S: every individual mates (monogamous matching, balanced sexes), or A20 Constant-fitness when some do not. D: `\gamma` and `D` among mates against the whole generation |

**Withdrawn** at 4bfcd8a: I2 (now the box A35) and I12 (the temporary two-variant genome).

#### 6.3.5 Conflicts (continuing C1-C7)

- **C8. `eq:gamma-closed` does not start where the text says (possible document error).**
  - L1899: the closed form holds "with $\gamma^{(t)}_k = \beta_k$ for every $t \leq 0$", and the
    caption of `tab:am-recursion` repeats that this "is what lets the second-order
    Equation~\eqref{eq:gamma-closed} start".
  - At `t = 0` the closed form replaces `D^{(0)}_{k/k}` by
    `(\rho_y/V_Y^{(-1)})(p_kq_k\gamma^{(-1)}_k)^2 = \rho_y(p_kq_k\beta_k)^2/\VYo \neq 0`. But
    generation `-1` mated at random, and `eq:D-gen0` says `D^{(0)}_{k/k} = 0`.
  - So with the stated start the closed form gives
    `\gamma^{(1)}_k = \beta_k(1 + \tfrac12\rhogo) - \rho_y p_kq_k\beta_k^3/(2\VYo)`, not
    `eq:gamma-gen1`.
  - It is exact for every `t \geq 1`, that is, started from the pair `\gamma^{(0)} = \beta`,
    `\gamma^{(1)} = \beta(1+\tfrac12\rhogo)`. Equivalently, `\rho_y` in its last term must be 0
    when `t - 1 < 0`.
  - Verified numerically: with 5 variants the error is 0.00612, equal to the predicted term; from
    `t = 1` on it is 0 to `1e-16`.
  - psgw's `make_figures.py::check_am_dynamics_numeric` checks the closed form only from `t = 1`,
    so it cannot see this.
- **C9. `AM-equilibrium` is in force where the text is about the first generation.**
  - A37 (L1972) has no end, so by the scope rule (L48, L100) it and A38-A41 are in force
    throughout the appendices.
  - Appendix B's `fig:path-diagram-example` caption (R63, L2318) is a first-generation result
    (`t = 0` to 1), when the population is not at equilibrium.
  - The appendix itself says it "may refer to content established after its original reference";
    the translation needs `scope_as_of` on R63. The same value now appears in the body as the
    parent-offspring genetic-value cell of `tab:am-relatives-gen1`,
    `\tfrac12\VAo(1+\rhogo) = \tfrac12\VAo + \tfrac12\rho_y(\VAo)^2/\VYo`.
- **C10. `=` where the document's own rule asks for `≈`.**
  - L50-L52: "Equations that follow directly from approximations use the approximation symbol
    ($\approx$)".
  - These displays follow from A40 or A41 but write `=`: `eq:VA-eq` (the statement of the
    approximation box A41 itself), `eq:hsq-eq` from its third expression on, `eq:rhog-quadratic`
    and `eq:rhog-eq`, the last two lines of `eq:D-eq` (after its `\approx`), and the second
    equality of `eq:covx-eq`.
  - `eq:gamma-eq-approx` (inside A40) and `eq:VA-eq-correction` do use `\approx`.
  - The relation of a claim decides its default tolerance (2% for exact, 5% for approximate), so
    the translation has to choose (V20).
- **C11. Revision markup the tools read as content.**
  - 20 `\add{}`, 8 `\remove{}` and one `removed` block (L1821-L1829) are scaffolding (config.sty
    L61-L63).
  - The sync tool counts the deleted Unlinked box as an untranslated box.
  - It would match quotes against struck text.
  - A quote written through an `\add{...}` goes stale when the user strips the markup. The
    affected sentences include L1803-L1804, L1813, L1831, L1835, L1838, L1977 and L2006.
  - Fix: G17.
- **C12. Covariances stated without a revocation.**
  - With the "breaks" sentences gone (E1, E2), L1675 still states `\Cov[e_m, g_p] \neq 0` and
    `\Cov[e_m, e_p] \neq 0` for mates. L1787 states `\Cov[e_m, g_i] \neq 0` for parent-offspring
    pairs (E3).
  - Under the literal scope rule, GE-indep-across, GE-joint-indep-across and Env-indep stay in
    force for those pairs, and the document contradicts them.
  - D-0034 made "breaks" a revocation for the named pairs, but the sentences it applied to no
    longer exist (V18).

Unboxed `≈` steps added (each inherits the boxes it cites): `eq:VA-eq-drag` (A40, with A41's value
to size the term), `eq:VA-eq-correction` (A40), `eq:D-eq` (A40, then A41), and, under C10,
`eq:hsq-eq`, `eq:rhog-eq` and `eq:covx-eq` (A41). That is **6 new**, 14 in all.

Counts for 6.3:
- **Boxes**: 7 new. In force: 4 assumptions (A35, A37, A38, A39) and 2 approximations (A40,
  A41); A36 is deleted text. The source now has 41 boxes, 40 of them not deleted.
- **Primary type of the 6 in force**: S 1 (A35), D 3 (A37, A40, A41), Sens 2 (A38, A39). All six
  have a derived component and five a sensitivity component.
- **Scope events**: 9 (E1-E9).
- **Implicit assumptions**: 2 new (I14, I15) and 2 withdrawn (I2, I12).
- **Conflicts**: 5 new (C8-C12).
- **Unboxed `≈` steps**: 6 new.

### 6.4 Checkable results (Part 3 continued)

#### 6.4.1 Existing results that changed (4bfcd8a)

| ID | Item | Change at 4bfcd8a |
|---|---|---|
| R49 | `tab:am-pair-within` | **Removed** (the table and "the covariance between two variables belonging to the same individual remains unchanged"). Its `x` rows survive as A35/R65; its `g`, `e`, `y` cells are the `t \leq 0` column of `tab:am-recursion` (R84); the "unchanged" statement is now implicit (I15) |
| R50 | `eq:leg-rule` | Text unchanged; it moved to L1667, after A35 and the segregation paragraph (the three `reordered` notes). It now rests on A33, I5, I15 and A35. The Random-mating and Independent-assortment justification of the base generation is gone |
| R51 | `tab:am-pair-between` | **Removed.** Its cells follow from R50 and are restated only in R52 and R53 |
| R52 | Result 1 | **Changed** (L1673-L1674), now at the allele level: "Causal alleles become correlated across mates." `\Cov[\,x^{(u)}_{mk},\, y_m\,] = p_k q_k \gamma^{(0)}_k = p_k q_k \beta_k` and `\Cov[\,x^{(u)}_{mk},\, x^{(v)}_{pl}\,] = p_k q_k\,p_l q_l\,\beta_k\beta_l\,\rho_y/\VYo`, "non-zero for every pair of variants $k$ and $l$ where $\beta_k , \beta_l \neq 0$ (and if $\rho_y \neq 0$)". Re-derived: the leg rule with `\Cov[x^{(u)}_{mk}, y_m] = p_kq_k\gamma^{(0)}_k` (`eq:gamma-def`) and `\gamma^{(0)} = \beta` (R66). The old genotype-level form is the sum over `u, v`, 4 times this, so the two are consistent. Rests on A33, I5, I15, A35, A24 |
| R53 | Result 2 | **Changed** (L1675-L1676). The same two covariances, `\Cov[\,e_m,\, g_p\,] = \VAo V_E \,\rho_y/\VYo` and `\Cov[\,e_m,\, e_p\,] = V_E^2\,\rho_y/\VYo`, without "\neq 0" and without the "breaks" sentences (E1, E2) |
| R54 | Result 3 (`item:rhog-hsq`) | **Removed.** `\rhogo = \rho_y\hsqo` is now `eq:rhog-t` at `t = 0` (L1591: "holds for any $t$") and the `t \leq 0` cell of `tab:am-recursion` |
| R59 | `\VYt = \VAt + V_E` | Text unchanged at L1581, but the same string now also occurs at L1891: the quote anchor needs `near: eq:hsq-t` |
| R63 | `fig:path-diagram-example` caption | Text unchanged, now L2318. A37-A41 are in force there by the scope rule (C9). The body now gives the same value: `tab:am-relatives-gen1`, parent-offspring genetic values, `\tfrac12\VAo(1+\rhogo)` |

#### 6.4.2 New definition labels

`eq:Me-def` (inside A38, S125). `\mueq` (L1977) is defined inline, without a label. Total: 42
definition labels.

#### 6.4.3 New results (R65-R99), in document order

All are in the AM regime. "(G20)" marks a result that needs measurements from two generations
(`t` and `t+1`) in one claim. "(G19)" marks one that needs the equilibrium window.

| ID | Result (source LaTeX, condensed) | Where | Rests on | Symbols | Kind | psgs today | Re-derived |
|---|---|---|---|---|---|---|---|
| R65 | `D^{(0)}_{kl} = 0 \quad (k \neq l) , \qquad D^{(0)}_{k/l} = 0 \quad \text{for all } k, l` | `eq:D-gen0` L1640-L1642 | A35 | S110, S111 | sim at `t = 0` (site pairs, mean against 0 on the scale `p q`) | derivable (`D_matrix` on a sample of sites; reduced `D_*_beta`) | confirmed (A35 with `u \neq v`, and with `u = v`, `k \neq l`) |
| R66 | `\gamma^{(0)}_k = \beta_k` | L1643-L1644 | A35, A24 (via `eq:gamma-from-D`) | S113 | sim (regress `\gamma` at `t = 0` on `\beta`: slope 1) | yes (`gamma`) | confirmed (R57 with R65) |
| R67 | "Our subsequent derivations will show that this is the equilibrium state of the population under random mating ($\rho_y = 0 $)." | L1645 | A37 | S113, S123 | sym (`eq:gamma-eq` at `\rho_y = 0` gives `2\beta/(1+1) = \beta`, `eq:D-eq` gives 0) and sim (`rm`, late generations) | derivable | confirmed |
| R68 | `fig:am-offspring` caption: each offspring allele's self-loop `\tfrac12 p_k q_k` "is its segregation variance, Equation~\eqref{eq:seg-var-allele} evaluated at $D^{(0)}_{k/k} = 0$"; transmission edges of `\tfrac12` | L1688-L1692 | A14, A15, A35 | S55, S115, S121 | sim (R61 at `t = 0`) and sym | derivable (`x_perp_var`) | confirmed |
| R69 | `D^{(1)}_{kl} = 0 \qquad (k \neq l)` | `eq:D-gen1-gametic` L1698-L1701 | A35, A14, A15 | S111 | sim at `t = 1` (site pairs, against 0) | derivable (G20 not needed) | confirmed (`\tfrac14(D^{(0)}_{kl} + D^{(0)}_{k/l})\cdot 2 = 0`; the residual terms vanish because `T` at `k` and `l` are independent) |
| R70 | four chains, each `\tfrac{p_kq_kp_lq_l\beta_k\beta_l\rho_y}{4\VYo}`; `D^{(1)}_{k/l} = \frac{p_k q_k \beta_k\, p_l q_l \beta_l\, \rho_y}{\VYo} = p_k q_k\, p_l q_l\,\frac{\beta_k\beta_l}{\VAo}\,\rhogo` | L1703-L1723, `eq:D-gen1` | A33, I5, I15, A35, A14, A15, A24; `eq:rhog-t` at `t = 0` for the second form; `\VAo` genic (C5) | S110, S104, S108 | sim (regress `D^{(1)}_{k/l}` over site pairs on `p_kq_kp_lq_l\beta_k\beta_l`: slope `\rho_y/\VYo`) and sym | derivable (G20) | confirmed (`D^{(1)}_{k/l} = \tfrac14\Cov[x_{mk}, x_{pl}]`, the leg rule gives `4 p_kq_k\beta_k p_lq_l\beta_l\rho_y/\VYo`, and the residuals add nothing) |
| R71 | `\gamma^{(1)}_k = \beta_k(1 + \tfrac12\rhogo)`; "Every variant's marginal effect size is inflated above its effect size by the same factor." | `eq:gamma-gen1` L1725-L1735 | R69, R70, A24; `\VAo` genic | S113 | sim (regress `\gamma^{(1)}` on `\beta`: slope `1 + \tfrac12\rhogo`) and sym | derivable (`gamma`; G20) | confirmed (`\frac{\rhogo}{\VAo}\sum_l p_lq_l\beta_l^2 = \tfrac12\rhogo`); numerically exact |
| R72 | `tab:am-relatives-gen1`, 12 cells: rows "genotypes, $k = l$", "genotypes, $k \neq l$", "genetic values", "phenotypes" × columns self `(i,i)`, full siblings `(i,j)`, parent-offspring `(m,i)`, e.g. `\tfrac12\VAo(1 + \rhogo)` (full siblings, genetic values) and `\tfrac12\VAo(1 + \rho_y)` (parent-offspring, phenotypes). L1738: "Every entry there turns out to be its random-mating value plus a term proportional to $\rhogo$ (or $\rho_y$)". L1776: parent-offspring and full siblings "only differ at the phenotypic level" | L1737-L1776 | R70, R71, A33, I5, I15, A35, A14, A15, A2, A4 (the offspring's own `e`), A20 | S21, S6, S2, S88 | sim per relation (genotype rows by site and over site pairs; `g`, `y` rows scalar) and sym | partial: per-relation pair covariances exist (cross-generation pairs with `members=anchored`); the `k \neq l` rows need a site-pair statistic across two individuals (as R52); G20 | confirmed all 12: self `2(D_{kk} + D_{k/k})`; full siblings `\tfrac14(\Var x_m + \Var x_p + 2\Cov[x_m, x_p])`; parent-offspring `\tfrac12\Var x_m + \tfrac12\Cov[x_m, x_p]`; phenotypes add `\Cov[e_m, g_i]` for parent-offspring only |
| R73 | `\Cov[y_m, y_i] = \Cov[g_m, g_i] + \Cov[e_m, g_i] = \tfrac12\VAo + \frac{\rho_y (\VAo)^2}{2\VYo} + \frac{\rho_y\VAo V_E}{2\VYo} = \tfrac12\VAo(1+\rho_y)`, "where the last step uses $\VYo = \VAo + V_E$"; L1787: the parent's environment correlates with the offspring's genetic value | L1776-L1787 | R53, A33, I5, A14, A2, A4 | S2, S6, S7 | sim (mother-offspring and father-offspring; `\Cov[e_m, g_i]` on its own) | derivable (`cov(e[i], g[j]; pairs=parent_offspring)`) | confirmed (`\Cov[e_m, g_i] = \tfrac12\Cov[e_m, g_p] = \tfrac12\VAo V_E\rho_y/\VYo`). It contradicts A3 and A25 for parent-offspring pairs (E3, C12) |
| R74 | `fig:am-reduced` caption: "No bidirected edge joins two alleles on the same gamete because $D^{(1)}_{kl} = 0$"; the cross-gamete edges carry `D^{(1)}_{k/l}`; "The co-path still carries the correlation $\rho_y$, but contributes $\rho_y/V_Y^{(1)}$, since $V_Y$ has grown." | L1798-L1808 | R69, R70 | S118 | sym (`check_am_compounding`); its content is R69, R70 and R75 | n/a (figure) | consistent |
| R75 | `D^{(t+1)}_{k/l} = \frac{\rho_y}{\VYt}\; p_k q_k \gamma^{(t)}_k\; p_l q_l \gamma^{(t)}_l`; "Setting $t=0$ recovers Equation~\eqref{eq:D-gen1}" | `eq:D-nongametic-recursion` L1811-L1818 | A33, I5 (the leg rule in every generation), I15, A14, A15, A24, I6 | S110, S113 | sim per generation (site pairs: slope `\rho_y/\VYt` on `p_kq_k\gamma_k p_lq_l\gamma_l`) and sym | derivable (`D_matrix`, `gamma`; G20) | confirmed (`\tfrac14\Cov[x_{mk}, x_{pl}]` with `\Cov[x_{mk}, y_m] = 2p_kq_k\gamma^{(t)}_k`) |
| R76 | `D^{(t+1)}_{kl} = \tfrac14 \Cov[x_{ik}, x_{il}] = \tfrac12(D^{(t)}_{kl} + D^{(t)}_{k/l}) \quad (k \neq l)`, "where $i$ is the generation-$t$ parent" (clash 12); the interpretation (L1836-L1837) and the `k = l` exception (L1838) | `eq:D-gametic-recursion` L1820-L1838 | A14, A15, I6 | S111 | sim (site pairs, `t+1` against `t`) and sym | derivable (G20) | confirmed (each of the four parental pairs has probability `\tfrac14`; the cross-gamete terms give `2D_{k/l}` under I6) |
| R77 | `D^{(2)}_{kl} = \tfrac12 D^{(1)}_{k/l} = p_k q_k\, p_l q_l\, \beta_k\beta_l\,\rho_y/(2\VYo)` | L1840 | R69, R70, R76 | S111 | sim at `t = 2` (site pairs) | derivable | confirmed |
| R78 | `p_k q_k\, \gamma^{(t+1)}_k = \sum_{l=1}^{M} \beta_l(D^{(t+1)}_{kl} + D^{(t+1)}_{k/l})`, split into across- and same-gamete sums | `eq:gamma-split` L1842-L1848 | as R57 | S113 | self (R57 at `t+1`, times `p_kq_k`) | yes, as R57 | a restatement of `eq:gamma-from-D` |
| R79 | `\sum_{l} \beta_l\,D^{(t+1)}_{k/l} = \frac{\rho_y}{\VYt} p_k q_k \gamma^{(t)}_k \sum_l \beta_l p_l q_l \gamma^{(t)}_l = \tfrac12\rhogt\, p_k q_k \gamma^{(t)}_k` | `eq:gamma-part-across` L1849-L1857 | R75, R58, R60 | S110, S113 | sim per site (`D_nongametic_beta` at `t+1` on `p_kq_k\gamma^{(t)}_k`: slope `\tfrac12\rhogt`) | derivable (G20) | confirmed (`\sum_l\beta_lp_lq_l\gamma_l = \VAt/2`) |
| R80 | `\sum_{l} \beta_l\,D^{(t+1)}_{kl} = \tfrac12\,p_k q_k \gamma^{(t)}_k + \tfrac12\,\beta_k(p_k q_k - D^{(t)}_{k/k})` | `eq:gamma-part-same` L1859-L1870 | R76, R56, R57 | S111, S113 | sim per site (`D_gametic_beta`) | derivable (G20) | confirmed (add and subtract the `l = k` term of the recursion) |
| R81 | `\gamma^{(t+1)}_k = \tfrac12(1 + \rhogt)\gamma^{(t)}_k + \frac{\beta_k}{p_k q_k}\tfrac12(p_k q_k - D^{(t)}_{k/k})`, the last factor being `\Var[x^{\perp(u)\;(t+1)}_{ik}]`; "Under random mating $\rhogt = 0$ and only the $1$ remains" | `eq:gamma-recursion` L1871-L1884 | R79, R80, R61 | S113, S115 | sim per site per generation and sym | derivable (G20) | confirmed; numerically exact |
| R82 | `eq:gamma-closed` (the second-order closed form in `\beta`, `p`, `\rho_y`, `V_E` and the two previous `\gamma`), "with $\gamma^{(t)}_k = \beta_k$ for every $t \leq 0$" | L1890-L1899 | R81, R60, R58, R59, R75 at `t-1` | S113 | sym (iterate against the exact recursion) and sim | derivable (G20) | **confirmed for `t \geq 1` only; wrong at `t = 0` with the stated start (C8)** |
| R83 | "autonomous second-order difference equation", "\emph{nonlinear}"; "The leading factor $\tfrac12\big(1 + \rhogt\big)$ is less than one whenever $\rhogt < 1$, which makes the update a contraction near such a point, so the approach to it is geometric rather than oscillatory or divergent" | L1901-L1904 | R82 | S122 | qual (operational: the distance to the fixed point shrinks by a roughly constant factor per generation; sym by iteration, sim by a log-linear fit of `\|\VAt - \VAeq\|`) | derivable | plausible, not a proof: the update's derivative also acts through `\VAt` in `\rhogt` and through the second-order term. psgs `am_trajectory` shrinks the gap by about 0.7 per generation, between `\tfrac12(1+\rhogeq) \approx 0.65` and 1 |
| R84 | `tab:am-recursion`: 9 rows (`\gamma`, `D_{k/l}`, `D_{kl}`; `\Var[x_{ik}]`, segregation variance, `\VAt`, `\VYt`, `\hsqt`, `\rhogt`) × 3 columns (`t \leq 0`, `t = 1`, general `t`), and its caption | L1906-L1965 | R58-R62, R65, R66, R69-R71, R75, R76, R81 | S107, S110, S111, S113-S115 | sim per generation and sym | derivable (G20) | every cell confirmed, e.g. at `t = 1`: `\Var[x_{ik}] = 2p_kq_k + 2(p_kq_k\beta_k)^2\rhogo/\VAo`, segregation variance `\tfrac12p_kq_k - (p_kq_k\beta_k)^2\rhogo/(2\VAo)`, `V_A^{(1)} = \VAo(1+\tfrac12\rhogo)`. Readings: the `t \leq 0` cell of `\rhogt` holds at `t = 0` only (V23); the caption's "only $\gamma$ is a recursion" against "the three recursions" (Q4) |
| R85 | `eq:gamma-eq-quadratic`: with `D^{(\mathrm{eq})}_{k/k} = \mueq(p_k q_k \gamma^{(\mathrm{eq})}_k)^2`, `0 = \mueq\, p_k q_k\,\beta_k (\gamma^{(\mathrm{eq})}_k)^2 + (1-\rhogeq) \gamma^{(\mathrm{eq})}_k - \beta_k` | L1976-L1987 | A37, R81, R75 | S113, S123, S124 | sim (equilibrium window) and sym | no (G19) | confirmed |
| R86 | `eq:gamma-eq`: the root `\frac{-(1-\rhogeq) \pm \sqrt{\cdots}}{2\mueq p_k q_k\beta_k} = \frac{2\beta_k}{(1-\rhogeq) + \sqrt{(1-\rhogeq)^2 + 4\mueq p_k q_k\beta_k^2}}`; "Only the positive root is admissible" | L1989-L1999 | R85 | as R85 | sim (per-site regression over the window) and sym | no (G19) | confirmed (rationalized root; the other root has the sign opposite to `\beta_k` and diverges as `\mueq \to 0`); numerically exact |
| R87 | `eq:Me-bound`: `\frac{2 p_k q_k \beta_k^2}{\VAo} \leq \frac{1}{\sqrt{M_e}}` for every `k`; "$M_e = M$ when all variants explain the same share of the additive variance" | L2006, L2010-L2016 | `eq:Me-def` | S125 | self (any effects: the largest share against `M_e^{-1/2}`) | derivable (`M_e`, `beta_std`) | confirmed. The "smaller by a factor of three" than O'Connor et al. (L2006) is a literature claim, not checkable here (Q5) |
| R88 | A40's statement and its justification identity `\frac{4\mueq p_k q_k\beta_k^2}{(1-\rhogeq)^2} = \frac{2\rhogeq}{1-\rhogeq}\cdot\frac{2p_kq_k\beta_k^2}{\VAo}` (given A41) | `eq:gamma-eq-approx` L2025-L2040 | A37-A41 | S113, S123-S125 | sim (A40's derived check) and sym | no (G19) | confirmed |
| R89 | `eq:VA-eq-exact`: `\VAeq = \sum_k\sum_l \beta_k\beta_l \Cov[x_{ik}, x_{il}] = \cdots = \frac{\VAo - 2\sum_k \beta_k^2 D^{(\mathrm{eq})}_{k/k}}{1-\rhogeq}` | L2041-L2059 | A37, R75, R96, R58, R60, R55 | S123 | sim (exact claim over the window; A37 must hold to the tolerance) | partial: `theory.am.predict_VA_eq_exact(VA_0, sum_beta2_a, rho_g)`, and the bundle's `sum_beta2_a` is `sum(beta**2 * D_nongametic)`, v2's sum; G19 | confirmed; numerically exact |
| R90 | "half of this numerator, $\tfrac12\big(\VAo - 2\sum_k \beta_k^2 D^{(\mathrm{eq})}_{k/k}\big)$, will come up again as the variance of the deviation of offspring genetic values from their parents' average" | L2061 | A14, A15 | S57 | sim (`segregation_variance` against half the numerator) | yes (`segregation_variance`; `theory.am.predict_seg_var_exact`) | confirmed, and it holds in every generation: `\Var[g^{\perp\,(t+1)}] = \sum_k\beta_k^2(p_kq_k - D^{(t)}_{k/k})`, since the residuals at different sites and of the two meioses are uncorrelated (A15). The subsection it points to (`sec:am-g-inheritance`) is still empty |
| R91 | `eq:VA-eq-drag`: `2\sum_k \beta_k^2 D^{(\mathrm{eq})}_{k/k} = 2\mueq\sum_k\beta_k^2(p_kq_k\gamma^{(\mathrm{eq})}_k)^2 \approx \cdots = \frac{\rhogeq}{2\VAo(1-\rhogeq)}\sum_k(2p_kq_k\beta_k^2)^2`; L2073: "the error in this discarded term is guaranteed to be smaller than the error in the term we are approximating" | L2062-L2074 | A40, A41 (to size the term), R75 | S123-S125 | sim and sym | no (G19) | algebra confirmed; the "guaranteed" sentence is not shown (Q3) |
| R92 | `eq:VA-eq-correction`: `\VAeq \approx \frac{\VAo}{1-\rhogeq}[1 - \frac{\rhogeq}{2(1-\rhogeq)}\cdot\frac{\sum_k (2 p_k q_k \beta_k^2)^2}{(\VAo)^2}]`; "The last factor [...] is exactly $1/M_e$" | L2075-L2079 | R89, R91, A40 | S123, S125 | sim | partial: `theory.am.predict_VA_eq_corrected`; G19 | confirmed; relative error -1.4e-5 (200 variants) and -7.9e-3 (5 variants) |
| R93 | A41's statement `\VAeq = \frac{\VAo}{1-\rhogeq}` (`eq:VA-eq`); "dropping the term \emph{overstates} $\VAeq$" | L2081-L2090 | A37-A41 | S123 | sim (A41's derived check, with `error_scale` and sign) | partial: `theory.am.predict_VA_eq`; G19 | confirmed (overstatement 0.00266 against a predicted 0.00267) |
| R94 | `eq:hsq-eq`: `\hsqeq = \frac{\VAeq}{\VAeq + V_E} = \frac{\VAo}{\VAo + (1-\rhogeq)V_E} = \frac{\hsqo}{1 - \rhogeq(1-\hsqo)}` | L2092-L2101 | A41, A2, I8 | S123 | sim | partial: `theory.am.predict_h2_eq`; G19 | confirmed (the first two equalities exact, the rest through A41; written `=`, C10) |
| R95 | `eq:rhog-quadratic`, `eq:rhog-eq`: `\rhogeq = \frac{1 - \sqrt{1 - 4\rho_y\hsqo(1-\hsqo)}}{2(1-\hsqo)}`; "The negative root is the admissible one and the discriminant is never negative." | L2103-L2116 | R94 (A41), R60 | S104, S123 | sim and sym | partial: `theory.am.predict_rho_g_eq`; G19 | confirmed: the discriminant is non-negative because `4\rho_y h(1-h) \leq 1` for `\|\rho_y\| \leq 1`; the "−" root is 0 at `\rho_y = 0` |
| R96 | `eq:D-eq-gametic`: `D^{(\mathrm{eq})}_{kl} = D^{(\mathrm{eq})}_{k/l} \quad (k \neq l)`; "at equilibrium, the covariance between alleles on the same gamete vs opposite gametes is the same" | L2117-L2126 | A37, R76 | S110, S111, S123 | sim (site pairs over the window) | no (G19) | confirmed (exact; numerically 1e-19) |
| R97 | `eq:D-eq`: `D^{(\mathrm{eq})}_{k/l} = \mueq p_kq_k\gamma^{(\mathrm{eq})}_k p_lq_l\gamma^{(\mathrm{eq})}_l \approx \cdots = \frac{p_kq_k\beta_k\, p_lq_l\beta_l}{\VAo}\cdot\frac{\rhogeq}{1-\rhogeq}` | L2127-L2136 | R75 at equilibrium, A40, A41 | S110, S123 | sim (site pairs: slope `\rhogeq/(\VAo(1-\rhogeq))`) | no (G19) | confirmed; largest relative error over site pairs 1.1% (200 variants) and 8.2% (5 variants) |
| R98 | `eq:covx-eq`: `\Cov[x_{ik}, x_{il}] = 4D^{(\mathrm{eq})}_{k/l} = \frac{4 p_kq_k\beta_k\, p_lq_l\beta_l}{\VAo}\cdot\frac{\rhogeq}{1-\rhogeq} \quad (k \neq l)` | L2137-L2140 | R96, R97, R55 | S21, S123 | sim (site pairs) | no (G19) | confirmed (the first equality exact, the second inherits R97's `≈`; written `=`, C10) |
| R99 | A37's related text: equilibrium "reached after roughly six to ten generations \citep{Sunde2024NatComm}" | L1974 | A37 | S123 | qual (operational: the first generation at which the no-trend check holds) | derivable over generations | theory at `h^2_0 = 0.5`, `r = 0.5`: `V_A` within 3.5% of equilibrium at `t = 6` and 0.9% at `t = 10`, consistent with "roughly" |

#### 6.4.4 Counts for 6.4

- **New**: 35 results (R65-R99) and 1 definition label (`eq:Me-def`).
- **Changed existing results**: 8 rows of 6.4.1.
  - 3 removed (R49, R51, R54) and 2 rewritten (R52, R53).
  - 1 moved (R50).
  - 1 with an ambiguous anchor (R59) and 1 with a scope problem (R63).
- **By kind** (first listed): sim 28 (R65, R66, R68-R73, R75-R77, R79-R81, R84-R86, R88-R98),
  sym 3 (R67, R74, R82), self 2 (R78, R87), qual 2 (R83, R99).
- **By psgs status**:
  - yes 3 (R66, R78, R90);
  - derivable 18 (R65, R67-R71, R73, R75-R77, R79-R84, R87, R99), 10 of them (R70, R71,
    R73, R75, R76, R79-R82, R84) needing G20 to put two generations in one claim;
  - partial 6 (R72, R89, R92-R95);
  - no 7 (R85, R86, R88, R91, R96-R98, all G19);
  - n/a 1 (R74).
- **Totals**: 96 results in force (R1-R99 less the 3 removed) and 42 definition labels.

### 6.5 Existing verification code (Part 4 continued)

`simulation/` is unchanged (v1-era).

`figures/make_figures.py` gained 453 lines at 4bfcd8a: two path-model builders
(`am_offspring`, `am_reduced`) and three checks.

| Check | v2 items asserted | Inventory rows |
|---|---|---|
| `check_am_offspring` | `eq:D-gen1` and its four-chain derivation, `eq:D-gen1-gametic`, `eq:gamma-gen1`, every entry of `tab:am-relatives-gen1`, the parent-offspring phenotype decomposition | R69-R73 |
| `check_am_compounding` | `eq:D-nongametic-recursion`, `eq:D-gametic-recursion`, `eq:gamma-recursion` one generation on, and `fig:am-reduced`'s claim that segregation keeps the offspring allele variance at `p_k q_k` | R74-R76, R81 |
| `check_am_dynamics_numeric` | exact allele-level recursion over 400 generations against `eq:gamma-recursion`, `eq:gamma-closed` (**from `t = 1` only**, C8), `eq:gamma-eq` (exact), `eq:VA-eq-exact`, `eq:D-eq-gametic`; `eq:VA-eq`, `eq:rhog-eq` and `eq:gamma-eq-approx` within a few times their stated errors | R81, R82 (partly), R86, R88, R89, R93, R95, R96 |

Two stale points in that script:
- The docstring of `check_am_dynamics_numeric` lists `eq:D-eq`, but the code has no assertion on
  it.
- `check_am_pair` still asserts the removed `tab:am-pair-within`, `tab:am-pair-between` and
  Result 3 against the diagram. It is harmless, but it now checks text the document no longer
  has.

**Symbolic coverage of the new rows**: 16 of 35 (R69-R76, R81, R82, R86, R88, R89, R93, R95, R96;
R82 only for `t >= 1`). Not covered: R65-R68, R77-R80, R83-R85, R87, R90-R92, R94, R97-R99 (19).
No new row has a simulation check in psgw.

### 6.6 Gaps and readings (Part 5 continued)

#### 6.6.1 psgs gaps (G)

| ID | Missing | Needed by | Notes |
|---|---|---|---|
| G16 (changed, 4bfcd8a) | (Reverse gap, narrowed) v2 now contains `eq:rhog-eq`, `eq:VA-eq`, `eq:VA-eq-exact`, `eq:VA-eq-correction`, `eq:hsq-eq`, `eq:Me-def` under the same labels `theory.am` cites, and the recursion under new labels | `theory.am`, `cohort/measure.py`, `compare_to_theory` | Still to re-point: `am_trajectory`'s docstring cites v1's `eq:c-recursion`, `eq:VA-from-as` and "Table as-recursion", whose v2 counterparts are `eq:gamma-recursion`, `eq:VA-from-gamma` and `tab:am-recursion`. `predict_VA_eq_exact` describes `a_kk` as standardized, while the bundle passes `sum(beta**2 * D_nongametic)`, which is v2's `\sum_k\beta_k^2 D_{k/k}`, so the docstring needs the v2 wording. Still absent from v2: `eq:g-seg-var` (pointed to by R90, `sec:am-g-inheritance` empty), `eq:chain-weight`, `eq:proband-correction`, `eq:path-product`, `tab:relationship-classes` |
| G17 (4bfcd8a) | The sync tool (`checks/core/texdoc.py`) does not understand the revision markup. It should blank `\begin{removed}...\end{removed}` and `\remove{...}` (deleted text) and unwrap `\add{...}` (inserted text kept, wrapper dropped), so that anchors are written against the accepted text | A36, C11; every quote through an `\add{}` | Small change beside the existing note blanking (`NOTE_COMMANDS`). Until then the translation carries a `status: skip` entry for Unlinked |
| G18 (4bfcd8a) | `texdoc.FLOAT_ENVS` lacks `sidewaysfigure` (and `sidewaystable`) | R68, R74 | `fig:am-offspring` and `fig:am-reduced` are invisible to the coverage count and cannot be label anchors. One-line fix |
| G19 (4bfcd8a) | The equilibrium window of design 4.5 (`equilibrium: {from: t}` on a scenario, `on: {generation: eq}` for `(eq)` symbols, and the automatic no-trend check) is not implemented: the engine has no `eq` generation | A37, R85-R98, S123, S124 | The `(eq)` symbols of the translation are `to_do` for this reason |
| G20 (4bfcd8a) | Per-symbol measurement generations (`on_symbol`, design 5.8) are not implemented | R70-R72, R75-R84 and the old R63 | Every compounding result relates generation `t+1` to generation-`t` parameters. Today a claim has one `on` |

#### 6.6.2 Readings and questions for the user (V, Q)

| ID | What is vague | Where | Options (my reading first) |
|---|---|---|---|
| V16 (4bfcd8a) | What is the document's `t = 0`? L1630 says "We begin at the founder generation, $t=0$", and A35 says the founders are in HWE and LE ("founders descend from many generations of random mating"). L1498 says "starting with a randomly-mating population that then switches to primary assortative mating at generation $t=0$" (I11). In psgs, `am_from_rm` puts `t = 0` at absolute generation 2, after two generations of random mating, so its `t = 0` generation is not psgs's founders and is in equilibrium only up to drift and finite-sample LD. Section 1.6 also calls the baseline generation `t_B` "founders" (clash 13) | A35, S120, I11, `scenarios.yaml` | (a) **My reading:** document founders = psgs founders: `generation_origin: {generation: 0}` with assortment from the first mating. A35 then holds by construction (independent founders, unlinked genome), and I11 is read as "the founders' ancestors mated at random". (b) Keep the random-mating burn-in and judge A35 by its derived check at `t = 0` |
| V17 (4bfcd8a) | "Throughout this section, assume all quantities are their expectations conditioned on $\Pinfo$ and $\bbeta$" (I14): is "this section" `sec:am-dynamics` (the subsection it sits in) or all of `sec:am`? | L1511-L1513 | Scope I14 until the end of `sec:am` (Section 3.3 will speak about relatives "given the path"). Either way, the reading for checks stays `expectation: within_population` |
| V18 (4bfcd8a) | The "breaks" sentences that D-0034 turned into mates-only revocations are gone (E1, E2), while the text still states the violating covariances for mates (L1675) and now for parent-offspring pairs (L1787, E3) | A3, A4, A25, C12 | (a) **My reading:** keep the partial revocations, anchored at the sentences that state the covariances: for mates at L1675 (A3, A25, A4) and for parent-offspring at L1787 (A3, A25), provisional until the user writes explicit statements. This is D-0034's intent ("likely their ancestors" too). (b) Drop them: the boxes stay in force for those pairs, and every assortative claim rests on an assumption that is expected to be violated |
| V19 (4bfcd8a) | `\toself{I haven't fully revised the next two sections}` (L1789): how should findings in Compounding and Equilibrium be reported? | E7, C8 | Mark those entries `provisional: "unrevised (L1789)"`, and report C8 as a finding for the user's revision, not as a verified error of a finished section |
| V20 (4bfcd8a) | `=` against `≈` in displays derived from A40 or A41 (C10) | R93-R95, R97, R98 | Treat them as `≈` (5%, with A41's `error_scale`), and say so in each entry's note |
| V21 (4bfcd8a) | "$M_e \gg 1$" and "$1 - \rhogeq$ is not close to zero" have no thresholds | A38, A39 | As for Large-Ne (V7): sensitivity sweeps, over the number of causal sites for A38 and over `r` for A39, with A40 and A41 as targets |
| V22 (4bfcd8a) | When is a simulated population at equilibrium (A37)? | A37, R85-R98 | A window from `t = 12` (theory: `V_A` within 0.4%). The full `am_from_rm` profile then needs about 16-20 assortative generations; it has 10 today |
| V23 (4bfcd8a) | `tab:am-recursion`'s "$t \leq 0$" column: `\gamma` and `D` take those values at every `t \leq 0`, but the `\rhogt` cell (`\rho_y\hsqo`) holds at `t = 0` only (`\rho_g^{(t)} = 0` for `t < 0`). The segregation-variance row is labeled `x^{\perp(u)\;(t+1)}` while the caption says each column gives "that generation's own value" | R84 | Read column `t` of that row as the residual of generation `t+1` in terms of generation-`t` quantities, and the `\rhogt` cell of the first column as `t = 0` |
| Q3 (4bfcd8a) | "the error in this discarded term is guaranteed to be smaller than the error in the term we are approximating" (L2073): not shown | R91, A40 | Numerically consistent (the `eq:VA-eq-correction` residual is 1.4e-5 against `eq:VA-eq`'s 2.7e-3), but not a proof. Ask whether the user wants it checked or reworded |
| Q4 (4bfcd8a) | The caption of `tab:am-recursion` says "only $\gamma$ is a recursion the others do not feed: the two disequilibrium coefficients are read off it", and also "The three recursions therefore reach back to $t-1$". `D^{(t)}_{kl}` follows its own recursion (`eq:D-gametic-recursion`) | R84 | `D^{(t)}_{kl}` is read off the history of `\gamma` (`\sum_{s<t}2^{-(t-s)}D^{(s)}_{k/l}`), so the sentence is loose rather than wrong; wording only |
| Q5 (4bfcd8a) | "ours is smaller by a factor of three" than O'Connor et al.'s `M_e` (L2006) | R87 | A literature claim; listed as not checkable |

### 6.7 Possible document errors and loose statements

In order of weight. None was edited.

1. **`eq:gamma-closed` and its start (C8).** With "$\gamma^{(t)}_k = \beta_k$ for every $t \leq
   0$" (L1899), the closed form gives the wrong `\gamma^{(1)}`. The error per site is
   `-\rho_y p_kq_k\beta_k^3/(2\VYo)`, which is `-\tfrac12\rhogo\beta_k \cdot p_kq_k\beta_k^2/\VAo`,
   of the order of `\rhogo\beta_k/\sqrt{M_e}`. The `tab:am-recursion` caption repeats the claim.
   It holds from `t = 1`. Verified with the exact recursion (machine precision from `t = 1`; at
   `t = 0` the error equals the predicted term), and the figure script's own check starts at
   `t = 1`.
2. **`=` after approximations (C10)** in `eq:VA-eq`, `eq:hsq-eq`, `eq:rhog-quadratic`,
   `eq:rhog-eq`, `eq:D-eq` and `eq:covx-eq`, against the document's own rule (L50-L52).
3. **Stated covariances against boxes still in force (C12)**, now that the "breaks" sentences are
   gone (L1675, L1787).
4. **AM-equilibrium has no end (C9)**: by the rule it applies to the first-generation caption in
   Appendix B.
5. **Loose sentences**: L2073 "guaranteed" (Q3); the `tab:am-recursion` caption (Q4); the
   segregation-variance row label against "that generation's own value" (V23); the contraction
   argument (R83) is heuristic.
6. **Notation**: `j` as a site index (clash 11); `i` as the parent in `eq:D-gametic-recursion`
   (clash 12); v1's `B` inside the deleted Unlinked box.
7. **Revision scaffolding** left in the source (C11): 20 `\add`, 8 `\remove` and one `removed`
   block. This is expected while the revision is open (L1789).

### 6.8 Updated summary of counts

| Category | f0d1518 | 4bfcd8a |
|---|---|---|
| Symbols and terms in force | 119 (S1-S119), 10 clashes | 125 (S1-S125), 13 clashes |
| Boxes in the source | 34 (31 assumptions, 3 approximations) | 41: 40 not deleted (35 assumptions, 5 approximations) plus 1 deleted (A36) |
| by primary type (not deleted) | S 27, D 6, Sens 1 | S 28, D 9, Sens 3 |
| Explicit end-of-scope events | 2 | 2. The 3 "breaks" partial ends are gone; 9 scope events at 4bfcd8a (E1-E9) |
| Implicit assumptions / unboxed `≈` steps | 13 / 8 | 13 (I1, I3-I11, I13-I15) / 14 |
| Conflicts | 7 (C1-C7) | 12 (C1-C12) |
| Results | 64 (R1-R64) and 41 definition labels | 96 in the text (R1-R99 less R49, R51, R54) and 42 definition labels |
| New results by kind | | sim 28, sym 3, self 2, qual 2 |
| New results by psgs status | | yes 3, derivable 18, partial 6, no 7, n/a 1 |
| Symbolic coverage in `make_figures.py` | 20 rows | 20 - 3 removed (R49, R51, R54) + 16 new = 33 |
| psgs gaps / decisions | G1-G16 / V1-V15, Q1-Q2 | G1-G20 (G16 narrowed) / V1-V23, Q1-Q5 |
| Sync findings (translation at `c5f1dbc` against 4bfcd8a) | 0 errors, 0 warnings, 14 notes | 21 errors, 35 warnings, 9 notes (65) |

---

## Part 7. Translation work list for 4bfcd8a

This is the work for the follow-up task that updates psgw `verification` (`c5f1dbc`) to
4bfcd8a. It is ordered by dependency: each step needs only the steps above it. File names are
those of `writeups/statistical_genetics/relative_covariance/verification/`. "W" items are
translation edits; "P" items are psgs changes that some W items wait for. Readings the user has
not ruled on (V16-V23, Q3-Q5) are written in as the defaults below and marked `provisional`, so a
ruling changes one line.

**Size**: 106 entry-level translation edits in five files, plus 4 psgs packages (P1-P4) and a
verification step.
- `document.yaml`: 3.
- `symbols.yaml`: 11.
- `assumptions.yaml`: 17.
- `claims.yaml`: 12 removals, 6 changes, 48 new claims, 5 skips, 1 definition (72).
- `scenarios.yaml`: 3.
- psgs: 4 packages.

### Step 0. psgs preconditions (popstatgensim; can run in parallel with steps 1-3)

- **P1 (G17).** `texdoc.py`: blank `removed` blocks and `\remove{}`, and unwrap `\add{}`. Add a
  test with a box inside `removed`.
- **P2 (G18).** Add `sidewaysfigure` and `sidewaystable` to `FLOAT_ENVS`, with a test.
- **P3 (G20).** `on_symbol` per claim (design 5.8): generations as `t`, `t+1`, `t-1` per symbol.
  The compounding claims need it.
- **P4 (G19).** The equilibrium window: a scenario's `equilibrium: {from}`, `on: {generation: eq}`,
  and the automatic no-trend check. The equilibrium claims need it.
- Without P1 and P2 the sync keeps one coverage warning (Unlinked) and cannot anchor the two
  sideways figures. Without P3 and P4 the corresponding claims are written now with `status:
  todo` and a reason naming the package.

### Step 1. `document.yaml` (3)

1. Add the conventions:
   - `document_time: founders` (V16, option a);
   - `approx_after_approximation: approx` (V20);
   - `section3_expectation: within_population` (V17), with a comment that points to I14.
2. `notes:`
   - Founder-equilibrium: how psgs's founders satisfy it.
   - Env-indep, rewritten: the "breaking" sentence is gone (E2), and the entry follows V18.
3. `relation_sets`: `nuclear_family_gen1: [self, full_siblings, parent_offspring]` for
   `tab:am-relatives-gen1` (or use psgs's `nuclear_family` if it is exactly these).

### Step 2. `symbols.yaml` (11)

1. Add `M_e` (S125): `tex: 'M_e'`, `psgs: M_e`.
2. Add `\mueq` (S124): `define: '\rho_y / \VYeq'`, with the comment that it is S118 at equilibrium.
3. The `(eq)` symbols `\rhogeq`, `\VAeq`, `\VYeq` and `\hsqeq`:
   - Once P4 lands, remove these four `to_do` entries. The generation templates (`\rhogt`,
     `\VAt`, `\VYt`, `\hsqt`) then match them with the literal `\mathrm{eq}`, and `on:
     {generation: eq}` follows.
   - Until then, rewrite their notes ("not yet in the v2 text" is no longer true: L1977-L2140).
   - Counts as 4 edits.
4. `\hsqt`, `\hsqo`: replace `to_do` with `define: '\VAt / \VYt'` and `define: '\VAo / \VYo'`
   (design 5.2 prefers `define`; `eq:hsq-eq` and `eq:rhog-eq` use them). `\mu`: `define: '\rho_y
   / V_Y'`. Counts as 3 edits.
5. `\gamma^{(t)}_{k}` and `D^{(t)}_{\cdot}`: notes on the literal generations `0`, `1`, `2`, the
   offsets `t\pm1`, and `\mathrm{eq}` (counts as 1).
6. Add clash notes 11 (`j` as a site index in `eq:gamma-closed`) and 12 (`i` as the parent in
   `eq:D-gametic-recursion`) where `p`, `\gamma` and `x` are declared (counts as 1).

### Step 3. `assumptions.yaml` (17)

Removals and replacements first, because claims cite these ids.

1. **I2**: remove the entry. Its checks move to `box: Founder-equilibrium` (3.4).
2. **I12**: remove the entry (withdrawn at 4bfcd8a, E5).
3. **Unlinked**: add `box: Unlinked`, `status: skip`, `reason: 'inside a removed block (tracked
   deletion, tex/config.sty); never in force; content is Independent-assortment'`. Drop the entry
   once P1 lands.
4. **Founder-equilibrium** (A35), new.
   - `structural: {all: [{named: founders.in_equilibrium}, {named: genome.is_unlinked}]}`.
   - `path_model: assumed`.
   - `derived`, all at `{generation: 0}`: I2's two checks, plus the off-diagonal `D^{(0)}_{kl}`
     and `D^{(0)}_{k/l}` on a sample of sites.
   - `decided_by: structural` under V16 option a.
5. **AM-equilibrium** (A37), new: `derived` is the no-trend check over the window; `sensitivity`
   is the window start; `status: todo` until P4; `provisional` (V19, V22).
6. **Large-Me** (A38), new.
   - `justifies: [Uniform-inflation, VA-inflation]`.
   - `derived`: report `M_e`.
   - `sensitivity`: `population.genome.n_sites` over about [20, 50, 100, 200, 2000], targets
     `Uniform-inflation.derived`, `VA-inflation.derived`.
   - `provisional` (V19, V21). Its displays `eq:Me-def` and `eq:Me-bound` are covered by the box
     entry.
7. **Moderate-AM** (A39), new.
   - `justifies` as above.
   - `derived`: `\rhogeq` measured.
   - `sensitivity`: `schedule[-1].mating.assortment.r` over about [0.2, 0.5, 0.8, 0.95], same
     targets.
   - `provisional`.
8. **Uniform-inflation** (A40), new.
   - `kind: approximation`.
   - `derived`: `gamma` at `eq` against `beta / (1 - rho_g_eq)` over sites, `aggregate:
     regression`.
   - `error_scale: '2*rho_g_eq/(1-rho_g_eq) * 2*p*q*beta**2 / V_A0'`.
   - `status: todo` until P4; `provisional`.
9. **VA-inflation** (A41), new.
   - `kind: approximation`.
   - `derived`: `V_A_eq` against `V_A0 / (1 - rho_g_eq)`, `relation: '≈'`.
   - `error_scale: 'rho_g_eq/(2*(1-rho_g_eq)*M_e)'`, plus a sign check that the prediction
     exceeds the measurement.
   - `status: todo` until P4; `provisional`.
10. **GE-indep-across**: re-anchor `partial_ends` for `[mates]` at `{quote: 'One mate''s
    environment is correlated with the other''s genetic value and environmental value'}` (L1675).
    Add a second partial end for `[parent_offspring]` at `{quote: 'causes the same
    genetic-environmental value correlation to appear in parent-offspring pairs'}` (L1787). Mark
    `provisional` (V18) and update the note.
11. **GE-joint-indep-across**: the same two partial ends. Its relation-indexed derived checks
    already cover both relations.
12. **Env-indep**: re-anchor the mates' partial end at L1675 (same quote). No parent-offspring end:
    the text states none, and the offspring's `e` is independent.
13. **I5**: note that the leg rule is now used in every generation (L1814) as well as at `t = 0`.
14. **I14**, new implicit: `quote: 'Throughout this section, assume all quantities are their
    expectations conditioned on'`, `until: {section_end: 'sec:am'}` (V17), `path_model:
    assumed`, and a note saying it is the within-population reading.
15. **I15**, new implicit: `quote: 'We can trace chains between any two variables in order to
    obtain their covariance.'` (L1665), with the statement of 6.3.4.
    - `structural`: every individual mates, or `{named: mating.no_selection}`.
    - `derived`: `\gamma` among mates against the whole generation.
16. Header comment: update the counts to 40 boxes plus 1 deleted, and the implicit list to I1,
    I3-I11, I13-I15.
17. `expect:` for the new boxes in the scenarios built to break them (if 5.3 adds any): an
    `am_few_sites` scenario is expected to violate Uniform-inflation and VA-inflation.

### Step 4. `claims.yaml` (72)

**4a. Removals (12)**, all stale:
- `tab:am-pair-within` and its five sub-claims (6);
- `tab:am-pair-between` and its three sub-claims (4);
- `R54` and `R54/variant-sum` (2).

**4b. Changes (6)**:
1. `R52`: new quote at L1674. `lhs: '\Cov[\,x^{(u)}_{mk},\, x^{(v)}_{pl}\,]'`, `rhs: 'p_k
   q_k\,p_l q_l\,\beta_k\beta_l\,\rho_y/\VYo'`, `for: {u: origins, v: origins, k: sites, l:
   sites, t: generations}`, `rests_on: [Primary-AM, I5, I15, Founder-equilibrium]`. Add `R52/leg`
   for `\Cov[\,x^{(u)}_{mk},\, y_m\,] = p_k q_k \gamma^{(0)}_k = p_k q_k \beta_k` (counted under
   new).
2. `R53`, `R53/environments`: new quotes without "\neq 0"; `rests_on` replaces I2 with
   Founder-equilibrium and adds I15.
3. `R59`: `near: 'eq:hsq-t'`.
4. `eq:leg-rule`: `rests_on: [Primary-AM, I5, I15, Founder-equilibrium]`; update the note (the
   tables it pointed to are gone).
5. `fig:am-pair` (skip): new reason. The diagram's content is now `eq:leg-rule`, R52 and R53.
6. `fig:path-diagram-example`: `scope_as_of: {section: 'sec:am-first-gen-offspring'}` (C9); and,
   once P3 lands, `on_symbol` for the parents' `V_A`, `V_Y`, `rho_y` at `t = 0`, replacing the
   note's workaround.

**4c. New claims (48)**, in document order. Ids follow the file's rule (label, or `R<n>` for a
quote). `rests_on` as in 6.4.3. Entries in `sec:am-compounding` and `sec:am-equilibrium` are
`provisional` (V19).

| # | id | anchor | form | status until P3/P4 |
|---|---|---|---|---|
| 1-2 | `eq:D-gen0`, `eq:D-gen0/nongametic` | label | `D^{(0)}_{kl} = 0` (k≠l) and `D^{(0)}_{k/l} = 0`, `aggregate: mean`, scale `p*q`, at `t = 0` | active |
| 3 | `R66` | quote `$\gamma^{(0)}_k = \beta_k$` | regression over sites | active |
| 4 | `R67` | quote L1645 | `methods: [symbolic]` (`\gamma^{eq}` at `\rho_y = 0`) and a simulation instance on `rm` | active |
| 5 | `R52/leg` | quote L1674 | `\Cov[x^{(u)}_{mk}, y_m] = p_kq_k\beta_k`, regression | active |
| 6 | `eq:D-gen1-gametic` | label | predicted zero over site pairs at `t = 1` | active |
| 7-8 | `eq:D-gen1`, `eq:D-gen1/rhog` | label, `sides` [0,1] and [0,2] | site-pair regression at `t = 1` | todo (P3) |
| 9 | `eq:gamma-gen1` | label, sides [0, last] | regression of `\gamma^{(1)}` on `\beta` | todo (P3) |
| 10-21 | `tab:am-relatives-gen1/<row>-<column>` | label | 12 escape-hatch cells: self at `t = 1`; `full_siblings` at `t = 1`; `parent_offspring` with the parent at 0 and the offspring at 1 (`members=anchored`) | todo (P3) |
| 22-23 | `R73`, `R73/e-g` | quote L1779-L1783, quote L1787 | `\Cov[y_m, y_i] = \tfrac12\VAo(1+\rho_y)` and `\Cov[e_m, g_i]` on `parent_offspring` | todo (P3) |
| 24 | `eq:D-nongametic-recursion` | label | site-pair regression, `t+1` against `t` | todo (P3) |
| 25 | `eq:D-gametic-recursion` | label | `individuals: {i: parent}` (clash 12) or the escape hatch | todo (P3) |
| 26 | `R77` | quote L1840 | site pairs at `t = 2` | active |
| 27 | `eq:gamma-part-across` | label | `D_nongametic_beta` against `\tfrac12\rhogt p q \gamma` | todo (P3) |
| 28 | `eq:gamma-part-same` | label | `D_gametic_beta` | todo (P3) |
| 29 | `eq:gamma-recursion` | label | regression per site | todo (P3) |
| 30 | `eq:gamma-closed` | label | `generations: {from: 1}` (C8), with a note giving the `t = 0` finding | todo (P3) |
| 31 | `R83` | quote L1904 | `kind: qualitative` (geometric approach) | active |
| 32-37 | `tab:am-recursion/<cell>` | label | the six `t = 1` cells not already claimed: `\Var[x]`, segregation variance, `V_A`, `V_Y`, `h^2`, `\rho_g` | todo (P3) |
| 38 | `eq:gamma-eq` | label, sides [0, last] | regression over sites over the window | todo (P4) |
| 39-40 | `eq:Me-bound`, `R87` | label (inside A38), quote L2006 | `methods: [self]` | active |
| 41 | `eq:VA-eq-exact` | label, sides [0, last] | over the window | todo (P4) |
| 42 | `R90` | quote L2061 | `segregation_variance` against half the numerator. It holds in every generation, so it can be active now in `t` form | active |
| 43 | `eq:VA-eq-drag` | label | `≈` | todo (P4) |
| 44 | `eq:VA-eq-correction` | label | `≈` | todo (P4) |
| 45 | `eq:hsq-eq` | label | `≈` (V20) | todo (P4) |
| 46 | `eq:rhog-eq` | label | `≈` (V20) | todo (P4) |
| 47 | `eq:D-eq-gametic` | label | site pairs over the window | todo (P4) |
| 48 | `eq:covx-eq` | label | site pairs, `≈` (V20). `eq:D-eq` is claimed through it, or separately if preferred | todo (P4) |

`eq:gamma-eq-approx` and `eq:VA-eq` sit inside A40 and A41 and are those entries' derived checks,
so they get no separate claim. R99 is a note on AM-equilibrium, not a claim.

**4d. Skips (5)**, `status: skip` with a reason:
- `fig:am-offspring` and `fig:am-reduced` (path diagrams whose content is R61 at `t = 0`, R69,
  R70 and R75), once P2 lands;
- `eq:gamma-split` (R57 at `t+1`);
- `eq:gamma-eq-quadratic` (carried by `eq:gamma-eq`);
- `eq:rhog-quadratic` (carried by `eq:rhog-eq`).

**4e. Definitions (1)**: add `eq:Me-def`. It is inside the Large-Me box, so the box entry also
covers it; listing it states that it is a definition.

### Step 5. `scenarios.yaml` (3)

1. `am_from_rm`:
   - Under V16 option a, drop the random-mating phase and set `generation_origin: {generation:
     0}`. Under option b, keep the phase.
   - Lengthen the full profile's assortative phase to 20 generations and add `equilibrium:
     {from: 12}` (V22). The toy profile needs at least 6 generations to exercise the window.
2. A sensitivity scenario `am_few_sites` (few causal sites, small `M_e`), as a violation study
   for Uniform-inflation and VA-inflation. It can instead be the `n_sites` sweep of Large-Me.
3. Header comment: update the "Not here yet" list (equilibrium window, the `M_e` sweep), and point
   out that `generation_origin` now encodes V16.

### Step 6. Verify

1. Run `check sync DIR --tex <4bfcd8a .tex>`. Target: 0 errors, and coverage warnings only for
   what P1 and P2 have not fixed yet.
2. Then `check sync --accept` against 4bfcd8a, so the lock records this version. Commit
   `sync.lock` with the translation.
3. Then `check compile` and `make toy`.
4. Then report to the user the readings marked `provisional` (V16-V23, Q3-Q5) and the possible
   document errors of 6.7.
