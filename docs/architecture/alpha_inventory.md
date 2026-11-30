# Alpha inventory: what popstatgensim does today, precisely

Input to the beta rewrite. This is the checklist of behaviours a from-scratch rewrite must keep,
change on purpose, or drop on purpose. It is not a tutorial.

- **Source read:** branch `audit-scaling` at `f3a74a5` (= `beta` + 22 commits: diploid-only, `no_linkage`
  rename, `generate_chromosomes` fix, standalone `meiosis.py`, lazy imports, round-1 mating skip).
  Paths are relative to `src/popstatgensim/` unless they start with `notebooks/` or `docs/`.
- **Performance** problems are in `docs/architecture/scaling_audit_2026-11.md` (audit-scaling
  branch) and are not repeated here; this file cites its item numbers where relevant.
- **Layout:** 0 conventions, 1 trait model, 2 simulation loop, 3 pedigree, 4 estimation, 5 I/O and
  plotting, 6 downstream callers, 7 warts, 8 the ten behaviours easiest to lose.
- **Markers:** **[DOC != CODE]** the docstring and the code disagree; **[WART]** something to drop or
  change; **[KEEP]** a behaviour that is easy to lose and that downstream results depend on.

## 0. Cross-cutting conventions

- **Diploid only.** `H` is `(N, M, 2)` `uint8` alleles; `G = H.sum(2)` as `uint8`; `p = G.mean(0)/2`.
  Haplotype index 0 is maternal, 1 is paternal (offspring `H[:,:,0]` is copied from `parents[:,0]`).
- **Randomness** is the global `np.random` state almost everywhere (`Population(seed=)` calls
  `np.random.seed`). Exceptions with their own `Generator`: every `RandomEffect` (a fixed integer
  seed, see 1.5), `prune_sibs(seed=)`, `simulate_pgs_standardized_weights`, `meiosis.py`.
- **Variances** are `np.var` (ddof 0) everywhere in the simulator; `Trait.get_vcov` uses `np.cov`
  (ddof 1). [WART] mixed conventions.
- **dtypes:** `Population.X` and the cached `G_std`/`G_par_std` are `float32`; the per-allele effects
  that trait generation uses are therefore derived from float32 SDs.

## 1. Trait model

### 1.1 Trait object (`traits/trait.py`)

`Trait(effects: dict, inputs: dict, var_Eps=None, pop=None, name=None)` (`trait.py:25`), normally built
by `Population.add_trait(name, effects=..., inputs=..., var_Eps=...)` (`population.py:1204`), which
fills `inputs['G']=pop.G`, `inputs['G_std']=pop.get_G_std()` when `'A'` is an effect, and
`inputs['G_par']=pop.get_Gpar()`, `inputs['G_par_std']` when `'A_par'` is.

- State: `y` (total), `y_` (dict component -> values), `var` (realized `np.var` per component),
  `var_initial`, `effects`, `inputs`, `type in {'composite','fixed','permanent'}`, back-reference `pop`.
- Effects and inputs are **deep-copied** at construction, so one `Effect` passed to two traits (or to
  every subpopulation by `SuperPopulation.add_trait`) becomes independent copies.
- Naming rules (`_validate_effect_definitions`, `trait.py:163`): key must equal `effect.name`; keys
  `'A'`, `'A_par'` must be `GeneticEffect`; `'Eps'` must be `NoiseEffect` (so at most one noise term);
  every other key must be a `FixedEffect` or `RandomEffect`. `var_Eps=` appends `NoiseEffect('Eps')`.
- `y = sum_k y_[k]`, generated in **dict insertion order** (order matters: later effects may read
  earlier components). `validate()` moves `'Eps'` to the end of `y_` (not of `effects`).
- There is **no trait-level variance or h2 target.** Nothing rescales `y`; `Var(y)` is the sum of the
  component variances plus whatever covariances arise. h2 is an output (1.8), never an input.
- `var_initial` [WART, name]: for genetic effects it is `var_indep`, for random/noise effects their
  `var`, otherwise the realized variance at the last regeneration. It is recomputed on every
  `generate_trait`, so it is not "initial" for fixed effects.
- `type='fixed'` vs `'permanent'` (`Trait.from_fixed_values`, `trait.py:393`): identical behaviour in
  code; the only `'permanent'` user is `subpop`. [WART] two names, one meaning.

### 1.2 Genetic effects (`GeneticEffect`, `effects.py:45`; sampling in `traits/effect_sampling.py`)

**Two scales.** `effects_standardized` (beta, per standardized allele) and `effects_per_allele` (b).
Conversion `b_j = beta_j / s_j`, `beta_j = b_j * s_j` (`get_standardized_effects`), where `s_j` is
`get_G_std_for_effects(G, p_min=0.05, n_hap)` (`effect_sampling.py:217`): the **observed** column SD
(`G.std(0)`, ddof 0) of the current genotypes, with monomorphic columns set to
`sqrt(n_hap * 0.05 * 0.95)` (`n_hap=2` for `G`, `4` for `G_par`).

**Sampling** `GeneticEffect(var_indep, M, M_causal=None, dist='normal', name='A', force_var=False,
G=None, G_std=None)` calls `generate_causal_effects(M, M_causal, var_indep, dist)` (`:33`):
- causal set `j_causal = np.random.choice(M, M_causal, replace=False)` (uniform over variants; no
  frequency or position dependence in selection); non-causal effects are exactly 0;
- `normal`: `beta_j ~ N(0, var_indep / M_causal)`; `constant`/`point_mass`:
  `beta_j = sqrt(var_indep/M_causal)`; `constant_symmetric`: same magnitude, `floor(M_causal/2)`
  random entries negated.

**Frequency dependence.** There is no alpha parameter. Effects are drawn on the standardized scale,
which is the alpha = -1 model `Var(b_j) prop. to 1/(2p_j(1-p_j))`, with the observed rather than the
binomial SD. The only alternative is `GeneticEffect.from_effects(effects, is_standardized=False)`,
i.e. user-supplied per-allele effects.

**`from_effects(effects, is_standardized=True, G=None, G_std=None, name='A', force_var=False,
var_indep=None)`** (`effects.py:82`): `j_causal` = nonzero entries; `var_indep` defaults to
`sum(beta^2)`. If `force_var=False` and `var_indep` is given, the standardized effects are rescaled
once so `sum(beta^2) = var_indep` (immediately, or on the first `G_std` if only per-allele effects were
given: the one-shot `_rescale_to_var_indep` flag).

**Per-generation refresh** [KEEP] (`refresh_from_inputs` -> `update_G_std`, `effects.py:163`): the
**per-allele effects are the invariant across generations.** On the first refresh `b = beta / s`; on
every refresh after that `beta <- b * s_current`. So `effects_standardized` silently changes units
every generation (the motivation for `traits/standardization.py`, 1.9). `update_G_std(update_var=True)`
sets `var_indep = M * var(beta)` [WART: `M*var` is not `sum(beta^2)` unless mean(beta)=0].

**Realized component** (`generate_component`, `effects.py:220`): `g = G @ b` on **raw dosages, not
centered** [KEEP]: `mean(g) = sum_j 2 p_j b_j`, so trait means are nonzero and drift. With
`force_var=True`: `g <- g * sqrt(var_indep / Var(g))` every generation (exact, still not centered).
That pins V_A and cancels assortative-mating inflation; `simulate_generations` calls
`warn_if_variance_pinned_under_AM` (`effects.py:917`) when AM is active. Default `force_var=False`.

**Parental genetic effect `A_par`.** Input `G_par` = sum of the two parents' genotypes (0..4)
(`Population.get_Gpar`, `population.py:1733`); `g_par = G_par @ b_par`; SD fallback uses `n_hap=4`.
`generate_genetic_effects(var_A, var_A_par, r, M, M_causal=None, dist='normal', force_var=False, G,
G_std, G_par, G_par_std)` (`effect_sampling.py:70`) returns `{'A','A_par'}` on a **shared causal
set**: `normal`: per causal variant `(beta, beta_par) ~ BVN(0, [[vA, r sqrt(vA vP)], [., vP]] /
M_causal)`; `constant`: fixed magnitudes, `beta_par` negated if `r<0`; `constant_symmetric`: shared
random sign pattern, flipped for `A_par` if `r<0`. Requires `r=0` when either variance is 0. If only
`G`/`G_std` is given, `G_par_std ~= sqrt(2) * G_std` [approximation]. Warnings from `from_effects` are
suppressed here.

**Cross-trait genetic correlation is not a feature.** The only correlated-effect draw is direct vs
parental within one trait. Two traits share effects only if the user passes related arrays to
`from_effects` for each.

`Trait.set_force_var(force_var, names=None, force_scale_effects=False)` (`trait.py:622`): optionally
rescales per-allele effects so the unforced current `Var(G b) = var_indep`, sets the flag, then
regenerates the **whole** trait (new noise draw included).

### 1.3 Noise (`NoiseEffect`, `effects.py:852`)

`NoiseEffect('Eps', var=0.0, force_var=True)`: `e ~ N(0, var)` iid via `np.random.normal`; with
`force_var`, `e <- e * sqrt(var / Var(e))` (no extra centering). Redrawn on every `generate_trait`
(each generation, `set_force_var`), copied on subsetting, concatenated (not redrawn) on joins.
`force_var=True` on noise is intended (V_E fixed) and is not flagged by the AM warning.

### 1.4 Fixed effects (`FixedEffect`, `effects.py:247`)

`FixedEffect(name, beta=None, var=None, input_name=None, is_trait=None, input_component=None,
relation='self', reduce='mean', weights=None)`. `input_name` defaults to `name`; `beta` defaults to 1
when neither `beta` nor `var` is given; `weights` raises (not implemented).

- **Source resolution** (`_infer_is_trait`, `:289`): explicit `is_trait` wins; otherwise a name found
  both in `inputs` and in `pop.traits` is an error; a population trait wins; `relation != 'self'`
  requires a trait; otherwise an external 1D covariate from `inputs`.
- **Source values x:** external array; or trait `y` (or `y_[input_component]`) from the source
  population. `relation='self'`: current population, and the source must be an **earlier** trait
  (not itself). `relation='parents'`: `pop.past[1]` when `relations['parent_source']=='past'`
  (simulated generations), or the same population when `'current'` (flattened/joined objects; then
  self-reference is an error). Then `apply_relation_to_values` (`pedigree/relations.py:32`): mean (or
  `reduce='sum'`) over valid parents; missing parents (-1) are excluded; no valid parent gives 0.
- **Value:** `v = beta * x` (or `x` if `beta is None`); if `var` is set, `v <- v * sqrt(var/Var(v))`
  every generation (exact, not centered). [DOC != CODE] the constructor warns "var overrides beta",
  but `beta` is applied before rescaling, so its **sign** survives.
- **Vertical transmission** is `FixedEffect(name, beta=b, input_name=<trait, possibly the same trait>,
  relation='parents')` [KEEP]: offspring component = `b * mean(parents' y)` from the previous
  generation's realized phenotypes. If the parent generation is not stored (founders at t=0, or
  `keep_past_generations=0`) it returns **zeros with a warning** (`:417`), so the founder generation
  has no VT component. With `var=` set, VT variance is pinned each generation (changes equilibrium
  dynamics). `requires_per_generation_trait_updates` is True for these, which makes
  `simulate_generations(trait_updates=False, generations>1)` raise.
- `traits/fixed_effects.py:scale_binary_FE(x, variance)`: standalone helper, centers and scales a
  two-level covariate.

### 1.5 Random effects (`RandomEffect`, `effects.py:453`; kernels in `traits/random_effects.py`)

`RandomEffect(name, var, force_var=True, source=None, source_kind='relation', type='categorical',
seed=None, r=0.0, reference_component=None, reference_trait=None, Z=None, A=None, K=None)`;
`RandomEffect.from_matrix(name, var, K, ...)`. At most one of `source`, `Z`, `K`.

**Kernel** (`_resolve_kernel`, `:639`), covariance up to scale:
- `K` given: must be unit-diagonal PSD (`_standardize_correlation_matrix`); covariance `K`.
- `Z` given: `K = Z A Z^T`, `A` default `I` (unit-diagonal PSD).
- nothing given: `A` or `I_N` (iid per-individual effect).
- `source` string, `source_kind='relation'`: `pop.relations[source]` (e.g. `'full_sibs'` family IDs =
  a sibship effect); `'trait'`: `pop.traits[source].y` (e.g. `'subpop'`); `source` array: fixed values.
  `type='categorical'`: `Z` = one-hot of the unique labels (label -1 = unassigned, all-zero row),
  `A=I` -> shared cluster effect. `type='continuous'`: `K_ij = 1 - |x_i-x_j| / max|x_i-x_j|`, then
  projected to the nearest correlation matrix (eigenvalues clipped at 1e-12, diagonal re-normalized);
  dense N x N.

**Uncorrelated draw** (no reference). Identity-cluster fast path (`A ~= I` and `Z` one-hot or absent,
`:723`): one `N(0,1)` per cluster, broadcast to members, 0 for unassigned. General path: `u =
psd_sqrt(K) z` or `u = Z chol(A) z`. Then `scale_random_effect` (`random_effects.py:175`): center; if
`force_var`, `u <- u sqrt(var/Var(u))` (exact); else `u <- u sqrt(var/E)` with
`E = (tr K - 1^T K 1 / N) / N`, the expected centered variance (variance matched in expectation only).
A positive `var` with `E = 0` (e.g. a categorical source with one populated cluster) raises.

**Correlated with a reference** (`reference_component` = earlier component of the same trait, or
`reference_trait` [+ component] = an earlier trait; target observed `Corr(u, ref) = r`):
- fast path: `y_f = (ref - mean)/sd`; `prop = K^{1/2} y_f` with `K^{1/2}x` = cluster sum /
  sqrt(cluster size); `t = r` clipped to `+-|max_corr|`, `max_corr = Cov(u_f, prop)/sqrt(Var u_f Var
  prop)`; loading `rho^2 = t^2 tr / (Cov^2/Var(u_f) - t^2 (Var(prop) - tr))` clipped to [0,1]
  (`rho = sign(t)` if the denominator is <= 0), `tr` = fraction of individuals assigned to a cluster;
  `u = K^{1/2}(rho y_f + sqrt(1-rho^2) eps)`, centered and scaled **exactly** to `var`.
- general path: `get_random_effects(Zs=[None,Z], As=[I,A], variances=[Var(ref), var],
  C=[[1,r],[r,1]], replace_random=[ref, None])`.
- [WART] `force_var=False` is ignored whenever a reference is set (always exact), and also in the
  zero-variance-reference branch.

**`get_random_effects(Zs, As, variances, C=None, names=None, replace_random=None, debug=False,
rng=None)`** (`random_effects.py:433`): public multi-effect generator. `K_i = Z_i A_i Z_i^T`,
`S_i = K_i^{1/2}`, attainable correlation `kappa_ij = clip(tr(S_i S_j)/sqrt(tr K_i tr K_j), 0, 1)`;
latent targets `C_ij / kappa_ij` clipped to [-1,1] (warns), projected to nearest correlation;
`replace_random` vectors are pseudo-inverse-whitened and enter as fixed latent fields with calibrated
loadings; residual latent covariance `C_latent - R G_fixed R^T`; `u_i = S_i Y_i`, centered and scaled
exactly. Only the reference path of `RandomEffect` uses it inside the simulator.

**RNG reuse** [KEEP]: `_make_rng()` returns `np.random.default_rng(self.seed)` on **every** call, and
`seed` is fixed at construction (drawn from `SeedSequence` if `None`). Every regeneration therefore
reuses the same latent normals: cluster k gets the same score in every generation (a stable
subpopulation effect for `subpop`), and any re-derivation after subsetting reproduces the same draw
given the same cluster ordering. Labels are compacted by `np.unique`, so dropping a cluster shifts
the scores of the clusters after it.

**Dynamic vs fixed definitions** (`has_dynamic_definition`, `:547`): dynamic = no kernel input at all,
or a string `source` of kind relation/trait without `A`. Dynamic effects are regenerated every
generation and on subsetting. Effects defined by `K`, `Z`, `A` or an array `source` are **dropped
with a warning** (with their same-trait dependents) at every new generation, subset and join
(`Trait._drop_random_effects_for_population_reshape`, `trait.py:497`).

`Trait.add_popstrat(variance, force_var=True, name='popstrat')` = `RandomEffect(source='subpop',
source_kind='trait', type='categorical')`; needs `SuperPopulation.add_subpop_trait()` first.

### 1.6 Variance targeting, per component

| component | target | rescaled when | centered |
|---|---|---|---|
| `A`/`A_par`, `force_var=False` (default) | `sum(beta^2)=var_indep` in expectation at the generation whose SDs set `b` | never | no |
| `A`/`A_par`, `force_var=True` | `Var = var_indep` exactly | every regeneration | no |
| `Eps` (`force_var=True` default) | `Var = var` exactly | every regeneration | no (mean ~ 0) |
| `FixedEffect(var=...)` | `Var = var` exactly | every regeneration | no |
| `FixedEffect(beta=...)` only | none | never | no |
| `RandomEffect`, `force_var=True` (default) | `Var = var` exactly | every regeneration | yes |
| `RandomEffect`, `force_var=False`, no reference | expected centered var = `var` | every regeneration | yes |

### 1.7 How traits interact

- **Trait as input to another trait:** `FixedEffect(input_name=<earlier trait>)` (same generation,
  `y` or one component); `FixedEffect(relation='parents')` (parents' trait, previous generation,
  own trait allowed); `RandomEffect(source=<trait>, source_kind='trait')` (kernel from another trait's
  values: clusters or continuous similarity); `RandomEffect(reference_trait=...)` (target correlation
  with another trait's component). The order of `pop.traits` is the generation order and is enforced:
  sources must be earlier traits.
- **Mate choice on a trait:** `PopulationParams.AM_trait` (trait name or a raw array),
  `AM_type='phenotypic'` (`y`) or `'genetic'` (`y_['A']` only: not `A_par`, not the total genetic
  value), `AM_r`. **One trait only**; no multi-trait or cross-trait assortment. An array `AM_trait` is
  reused as-is every generation [WART: meaningless after generation 1].
- `sex` is itself a trait (`'fixed'` type) and `subpop` a `'permanent'` trait.

### 1.8 What is recomputed when a generation advances (`Population.update_traits`, `population.py:1239`)

For each trait in insertion order:
- composite: `update_inputs(G=pop.G, G_std=pop.get_G_std())` (+ `G_par`, `G_par_std` if `'A_par'`),
  then `generate_trait()`: for each effect in order, `refresh_from_inputs` (genetic: `beta <- b*s_new`)
  then `generate_component`. Result: genetic values from new genotypes (fixed `b`), **new noise**, fixed
  effects recomputed (VT reads `past[1]`), random effects redrawn from the **same seed**, `var` and
  `var_initial` recomputed.
- `'sex'`: `assign_sex()` redraws it.
- any other `'fixed'`/`'permanent'` trait: untouched. Its array now indexes the new, unrelated
  offspring. Harmless for `subpop` (constant within a population); [WART, bug-like] a user
  `'fixed'` trait is silently carried row-wise into the next generation.
- Before this, `_drop_nondynamic_random_effects` runs (1.5).

Other trait-changing paths:
- `add_effect` generates only the new component; `remove_effect` refuses if same-trait dependents.
- `index_trait(i_keep)` (subset, `trait.py:1011`): **copies** all component values (noise, genetic,
  fixed) row-wise, subsets per-individual inputs, drops non-dynamic random effects, regenerates the
  dynamic ones. A `force_var` genetic component is not re-rescaled, so its variance in the subset is
  no longer `var_indep`.
- `concatenate_traits(traits, G, G_par, pop)` (join, `trait.py:908`): effects from the **first** trait;
  genetic components recomputed on the joined genotypes (so `force_var` rescales on the pooled
  population and per-allele effects of the other populations are discarded, with warnings); noise
  concatenated; fixed and dynamic random effects regenerated; non-dynamic random effects dropped.

Trait analyses (all methods on `Trait`):
- `get_h2(method, force_independence=False)`: `'additive_covariance'` = `Cov(Y,A)^2 / Var(A) /
  Var(Y)`; `'additive_variance'` = `Var(A)/Var(Y)`; `'additive_effects'` = `sum(beta^2)/Var(Y)` with
  the **current-generation** `beta`. `force_independence=True` replaces `Var(Y)` by the sum of
  component variances.
- `simulate_PGS_weights(R2=None | N=None, h2_method='additive_effects', rng, seed)` ->
  `traits/pgs.py`: `beta_hat = beta + eps`, `eps ~ N(0, V)`, `V = (h2/M)(h2/R2 - 1)` or `V = 1/N`
  (Daetwyler; `M` counts all variants, not causal ones).
- `run_GWAS(covariates, adjust_PCs=0, within_family=None|'Gpar', standardize_y, standardize_geno,
  ...)`: wraps `estimation.gwas.run_GWAS`; PCs from `pop.X`; within-family uses the **true** `G_par`.
- `get_components_matrix`, `get_vcov(exclude, include_y, prettify=True, corr, scale_by_y_var)`
  [WART: `prettify=True` default returns strings].

### 1.9 Pinned standardization (`traits/standardization.py`, theory diagnostics)

`BaseStandardization.from_population(pop, method='observed'|'binomial', p_min=0.05)` freezes `p0`,
`s0` and `t_base`; `standardize(G) = (G - 2 p0)/s0`; `to_standardized_effects(b) = b * s0`.
`var_A_pinned` = `Var(G b)` in pinned units (ignores `force_var` rescaling: a gap from
`var_A_observed = Var(y_['A'])` flags it); `var_A_from_effects = sum(beta^2)` (current or pinned);
`effective_n_variants` `M_e = (sum beta^2)^2 / sum beta^4`; `hardy_weinberg_departure`:
`a_kk = Cov(h_m, h_p) / (2p(1-p))`, returns `sum beta^2 a_kk` (needs `pop.H`);
`allele_freq_drift` (mean/max `|dp|`, relative SD change, signed heterozygosity change, lost
variants). All re-exported at package top level.

## 2. Simulation loop

### 2.1 Founders

`Population(N, M, p_init=None, params=None, seed=None)` (`population.py:72`): `p_init` defaults to
`Uniform(0.05, 0.95)` per variant (scalar -> constant); `H ~ Bernoulli(p)` iid per allele (HWE,
linkage equilibrium). `Population.from_H(H, params)` takes given haplotypes. Initialization sets
`t=0`, `T_breaks=[0]`, `BPs=arange(M)`, `R` from `R_type`, `past=[self, None...]`, draws sex, initial
relations (all -1), and records metric `p`. No coalescent or real-data founders, no founder LD.

`SuperPopulation.from_FST(n_pops, N, FST=0, p0=None, **pop_kwargs)` (`superpopulation.py:48`):
`p0` defaults to `Uniform(0.05,0.95)`; scalar `FST` -> each subpopulation drawn with `FST/2` from `p0`
(so pairwise divergence ~ FST); array `FST` -> per-population values passed undivided (warns).
`genome/structure.py:draw_p_FST(F, p0, dist='beta')`: `Beta(p0(1-F)/F, (1-p0)(1-F)/F)` at polymorphic
sites, or `Normal(p0, F p0 (1-p0))` clipped to [0,1]. Then `add_subpop_trait()`.
[WART] array `F` with monomorphic `p0` breaks (unmasked `F` against masked `p0`).

### 2.2 Parameters (`PopulationParams`, `population.py:33`)

Set permanently with `set_params(params=None, **kw)`; one run only with
`simulate_generations(..., params=..., **overrides)`. A Python `dict`/dataclass is applied in a fixed
field order by `_apply_param_updates`.

| field | default | meaning |
|---|---|---|
| `R_type` | `'no_linkage'` | `'no_linkage'` (`R=0.5` everywhere), `'blocks'`, `'uniform'`, `'custom'` |
| `R` | from `R_type` | length-M switch probabilities; setting it makes `R_type='custom'` |
| `related_offspring` | True | False = unrelated offspring drawn from allele frequencies (2.7) |
| `s` | 0.0 | selection coefficient(s) |
| `mu` | 0.0 | mutation rate(s) |
| `n_offspring_dist` | `'constant'` | `'constant'` or `'poisson'` (only when `offspring_f` is None) |
| `AM_r`, `AM_trait`, `AM_type` | 0, None, `'phenotypic'` | assortative mating (2.4) |
| `mate_q` / `mate_pmf` | None | non-monogamy survival array / pmf (2.4) |
| `offspring_f` | None | offspring-per-mate-pair pmf (2.4) |
| `forbid_mate_cycles` | True | forest constraint on the mate graph |
| `keep_past_generations` | 1 | history depth (2.9) |
| `track_pedigree` | False | only requires `keep >= 1` and invalidates the cached graph |
| `track_haplotypes` | False | carry founder haplotype IDs `Haplos` |
| `metric_retention`, `metric_last_k` | `'store_every'`, None | allele-frequency history policy |
| `trait_updates` | True | regenerate traits every generation |

Recombination maps (`genome/structure.py`): `'blocks'` = `generate_LD_blocks(M)`: base rate
`1/(100M)`, `max(2, M//10) - 1` hotspots at random sites with `R ~ Exp(mean 1/M)`; `'uniform'` =
`generate_chromosomes(M, chrs=1, meioses_per_chr=1)`: `R = 1/M` per site (one expected crossover);
multi-chromosome maps set the first site of each later chromosome to 0.5. Chromosomes are
**inferred** from `R == 0.5` (`get_chrom_idx`), so under `no_linkage` every variant is its own
chromosome [WART, scaling audit item 9/10]. `'blocks'` draws hotspots from the global RNG when the
parameter is set.

### 2.3 One generation (`simulate_generations`, `population.py:1428`)

Before the loop: resolve parameters; if AM is active, warn about variance-pinned genetic effects;
refuse `trait_updates=False` with `generations > 1` when AM is active or any effect needs per-generation
updates. Per generation, in this order [KEEP the order]:
1. `generate_offspring(...)` (related) or `next_generation(s, mu)` (unrelated). Mating reads the
   **current** traits of the parent generation.
2. `_update_obj(H, update_past=True, relations, Haplos, update_pedigree)`: `_update_past` deep-copies
   the parent generation into `past[1]` (shifting older ones; `t += 1`); then sets `H`, `G`, `p` and
   clears every cache (`G_par`, SDs, `X`, GRM/DGRM, pedigree graph); then `_update_relations`.
3. `_drop_nondynamic_random_effects`.
4. metric `p` from the new `G`.
5. `update_traits()` (all traits), or only `sex` when `trait_updates=False`.

After the loop: `T_breaks.append(t)`; if `trait_updates=False`, `update_traits()` once; metric history
committed under the retention policy. The only built-in metric is allele frequency `p`.

### 2.4 Mating (`generate_offspring` `:1935`, `_pair_mates` `:1558`, `simulation/mating.py`)

**AM values.** If `AM_r != 0` and `AM_trait` is set: trait `y` (phenotypic) or `y_['A']` (genetic), or
the given array; centered and scaled to **exact** variance 1. Otherwise zeros and `rho=0`.

**Mate graph by matching rounds** (`build_mate_graph`, `mating.py:286`; decisions D-0005/D-0006):
- Survival array `q` (`mate_q`), or `mate_pmf` converted by `q_k = sum_{j>=k} pmf_j` (`pmf[0]` must
  be 0). `None` -> `[1]` (monogamy). Validation: `q_1 = 1`, `q` non-increasing in [0,1], trailing zeros
  dropped. `kappa = sum q`; `U ~= kappa N / 2` pairs.
- Round 1: all females (`sex==0`) against all males, truncated to the smaller count by **index
  order** (with `N//2` males, at most one female is left out when N is odd).
- Round k >= 2: a random sex-balanced subset, `n = min(round(q_k n_f), round(q_k n_m))` of each sex,
  without replacement.
- `_match_one_round` (`:261`): if `rho=0`, random permutations paired. Otherwise noise `eps ~ N(0,1)`
  for **all N** individuals, centered and scaled to exact variance `1 - rho^2`; mate value
  `m = rho a + eps`; females sorted by `a`, males by `m`, paired by rank. A rank copula: realized
  correlation is close to but not exactly `rho`; negative `AM_r` gives disassortative mating. Each
  round draws fresh noise, so two mates of one individual correlate at `~rho^2` (checked by
  `measure_mate_chain_correlation`, which also returns per-round realized `rho`).
- Constraints (`_apply_constraints`, `:423`), skipped in round 1 because they cannot fire: no
  self-pairing, no repeat pair across rounds (`forbid_repeat_mates=True`, **not exposed** in
  `PopulationParams`), no mate-graph cycle (`forbid_mate_cycles`, union-find), no close relatives
  via a `relative_of(i, j)` callable. A rejected pair swaps its male with the first acceptable male
  among the next 32 ranked, unprocessed pairs; if none, the pair is dropped. `MateGraph` records
  `edges` (female, male), `round_id`, `rejections`, `round_rho_y`, `dropped`.
- [WART] **Relative exclusion is unreachable from the simulator:** `_pair_mates` never passes
  `relative_of`, so only direct callers of `build_mate_graph` get it.

**Selection weights** (fecundity). `W_i = prod_j (1 + s_j G_ij)` (`exp(sum log1p(G s))`, so a
homozygote gets `1+2s`, not `(1+s)^2`); pair weight `W_f W_m`; `P_mate` proportional.

**Offspring allocation.** Population size is constant: exactly `N` offspring.
- `offspring_f` given: `allocate_offspring(U, N, f, weights=P_mate)` (`mating.py:703`): counts iid from
  `f`, then repaired to sum to N (shortfall added to pairs drawn proportional to weights with
  replacement; excess removed from random pairs with count > 0); `tv_distortion` and `n_repaired`
  stored in `pop._last_offspring_allocation`. [WART] selection weights act only through the repair;
  `f` is not checked against `mean = 2/kappa` here (`validate_offspring_pmf` exists, never called).
- otherwise `_sample_offspring_pair_counts` (`:1626`): `'constant'` (default) = `floor(N P)` plus the
  remainder given without replacement proportional to fractional parts, so **under default monogamy
  with even N every pair has exactly 2 offspring** [KEEP]; `'poisson'` = `Multinomial(N, P)`.
- Offspring order is shuffled; `full_sibs` = mate-pair index; `parents` = `(mother, father)`.
- `offspring_pmf(dist, m, n_max=None, overdispersion=2, f_zero=0.2)` (`:572`) builds `f` for
  `'poisson'`, `'deterministic'` (mass on floor/ceil), `'negative_binomial'` (`var = m *
  overdispersion`), `'zero_inflated_poisson'` (`lambda = m/(1-f_zero)`), truncated at
  `max(8, ceil(6m)+4)` and exponentially tilted to mean exactly `m` (`_retarget_mean`). It is reachable
  only by passing its output as `offspring_f`; `n_offspring_dist` accepts only constant/poisson.
  Helpers: `mean_n_mates`, `mean_offspring_per_pair = 2/kappa`, `pmf_mean`,
  `pmf_dispersion D = (E[n^2] - m)/m^2`, `predict_halfsib_fullsib_ratio = 2 E[K(K-1)] / (kappa D)`
  with `E[K(K-1)] = 2 sum_k (k-1) q_k`.

**UK-fitted presets** [KEEP] live **only in notebooks**, not in the package:
`notebooks/fit_uk_mating.ipynb` (generated by `notebooks/build_uk_mating.py`) recommends
`mate_q = [1.0, 0.1630, 0.0323, 0.0095]` (`kappa = 1.2048`) and an `offspring_f` derived by allocating
the ONS 1969-cohort per-woman parity distribution across each woman's mate pairs (Monte Carlo, seed
0), then tilting to mean `2/kappa` (`f_0 ~ 0.209`, `D ~ 1.051`). Fitted to BCS70 multi-partner
fertility (measured, not nominal); the sibling composition is a prediction. A rewrite should ship
these as named presets with the derivation, or they will be lost.

### 2.5 Meiosis and recombination

In-loop kernel (`generate_offspring`, `population.py:2047`): per offspring and parent, a switch at
site j with probability `R_j` (drawn at every site, including j=0), cumulative XOR, starting copy
`Bernoulli(0.5)`. So `R_j = P(copy at j differs from copy at j-1)`, `R_j = 0.5` = independent
(chromosome start), `R_0` irrelevant, no interference. `Haplos` (founder haplotype IDs) are transmitted
with the same draws.

`simulation/meiosis.py` (audit-scaling only, not in `beta`): an event-based kernel with the same law
(Poisson events at Haldane rate `-log(1-2R)/2` for `R < 0.25`, explicit Bernoulli for larger `R`, one
bit per site for no-linkage; numba and numpy back ends; explicit `Generator`; `(N, 2, M)` layout).
**Not wired into `Population`.** See scaling audit item 1.

### 2.6 Mutation and selection

Mutation is a **symmetric flip**: related path XORs each allele with `Bernoulli(mu)`; unrelated path
uses `p' = p(1-mu) + (1-p) mu`. [DOC != CODE] docstrings say "flipping to its alternate". M is fixed:
no new sites. Selection differs between paths: related offspring use fecundity weights on mate pairs
(above); unrelated offspring use haploid genic selection `p' = p(1+s)/(1+ps)` before mutation.
D-0009 puts selection out of scope; both forms exist.

### 2.7 Unrelated offspring (`related_offspring=False`, `next_generation`, `:1397`)

`H ~ Bernoulli(p')` afresh. [WART, bug-like] `relations` are **not updated** (`relations=None`), so the
previous generation's `parents`, `full_sibs`, `spouses` remain and `get_Gpar` or a VT effect would use
them silently. `Haplos` reset to -1.

### 2.8 Sex

`assign_sex` (`:1274`): exactly `N//2` individuals chosen uniformly as male (1), the rest female (0),
redrawn every generation (independent of parents). Mating pairs females with males.

### 2.9 History (`past`, `keep_past_generations`, `t`)

`past[0] is self` (a population contains itself); `past[k]` is a deep copy of generation `t-k` with
`past=None` (traits, relations, caches included). Default `keep_past_generations=1`. [KEEP] **Mating
relations live on the parent generation:** after a step, `spouses`, `mate_edges`, `mate_round_id` are
written to `past[1].relations`; the current generation has `spouses=-1` and no edges until it mates.
`keep=0` discards the mate graph, makes `G_par`, VT and pedigree work impossible. Changing `keep`
truncates or pads `past` with `None`.

### 2.10 `flatten_generations(generations=1)` (`population.py:2095`)

Joins `past[0..g]` into one `Population` via a temporary `SuperPopulation`: rows are current
generation first, then parents, then grandparents. `relations['parent_source']='current'`; parent
indices are offset to the later row blocks; the oldest block's parents are -1; `spouses`, `full_sibs`
(renumbered), `mate_edges` shifted per block. Traits concatenated with `Trait.concatenate_traits`
(1.8): genetic recomputed on the pooled genotypes, noise kept, VT re-read from parent rows in the same
object (the oldest block, having no parents, gets 0). Haplotype IDs are shared. Used for pedigree
analyses that span generations. `get_Gpar` also guesses `parent_source='current'` for old objects
when every parent index exceeds its row index.

### 2.11 `SuperPopulation` and population structure (`simulation/superpopulation.py`)

State: `pops` list, `active` flags, `era` counter, `active_history` (era x pops), lineage `graph`
(`graph[i, j] = 1` when j derives from i).
- `simulate_generations(verbose, **kw)`: each active population independently (**no migration**).
  [WART] any **Python list** kwarg is read as per-population values (`utils/misc.get_pop_kwargs`), so
  `mate_q=[1, .2]` is misread; arrays pass through.
- `add_trait(name, effects=..., **kw)`: the same effects to each active population; each deep copy
  derives its own per-allele effects from its own SDs unless `G_std` was stored (warns), so
  **standardized effects are shared and per-allele effects differ** across subpopulations [KEEP or
  decide].
- `add_subpop_trait(pop_i=None, override=False)`: permanent trait = index in `pops`.
- `join_populations(pop_i=None, shared_haplotypes=False, keep_past_generations=None, Ns=None,
  N_new=None, admix_fractions=None, return_obj=False)`: optional subsampling (`Ns`, even total) or
  admixture (`N_new` even, fractions -> largest-remainder counts, sampling without replacement);
  admixture is **pooling of individuals**, admixed genomes arise only from later mating. Concatenates
  `H`, takes params from the first population (warns if they differ), shifts haplotype IDs unless
  shared, recursively joins stored past generations, shifts relations, concatenates traits. The
  joined population is added and the sources inactivated.
- `split_population(pop_i, N_new=2)`: random partition (an int k gives k parts of `N//k`); each part
  is `subset_individuals(..., keep_past_generations=0)` (history dropped).
- `compute_PCA`/`plot_PCA` across populations, `print_attributes`.

Forms of structure supported: FST-drawn founder frequencies; split then independent drift; join or
admix by pooling; a `subpop` random effect (`add_popstrat`); PC covariates in GWAS. Not supported:
migration, spatial or isolation-by-distance structure, population-size change within a population
(N changes only by split, join or subset).

### 2.12 Subsetting (`population.py:872`)

`subset_individuals(i_keep, keep_past_generations=None)`: new `Population.from_H` (draws a fresh sex
vector, then overwritten by the subset `sex` trait; consumes global RNG), recursively subsets the
parent generation to referenced ancestors, remaps `spouses`, `full_sibs` (renumbered), `mate_edges`
(both ends kept), `parents`; subsets cached `X`, GRM, DGRM; traits via `index_trait`.
`prune_sibs(max_n_sibs, min_n_sibs, seed)` (family sizes count the focal individual),
`find_unrelated_individuals` / `prune_related_individuals(threshold, source='GRM'|'IBD')` (greedy,
section 3).

## 3. Pedigree and relatives

### 3.1 Compact relations (`pedigree/relations.py`)

`initialize_relations(N, N1=None, parent_source='past')` returns the per-generation dict every
reader relies on: `parents` `(N,2)` int32 (mother, father; -1 missing), `parent_N`, `parent_source`
(`'past'`: indices into `past[1]`; `'current'`: rows of the same object), `full_sibs` (mate-pair index
= family id, -1 none), `spouses` (first mate only, lossy), `mate_edges` `(U,2)`, `mate_round_id`.
`get_relation_matrix(relations, 'parents'|'spouses'|'full_sibs', N)` densifies one relation.
`Population.get_ancestors(base_gen, end_gen)` returns nested parent-index lists (Python loops).
`Population.get_spouse_corr(trait, type)` refuses under non-monogamy (D-0013) and points to
`estimation.measure_mate_correlations`.

### 3.2 `PedigreeGraph` (`pedigree/graph.py`, D-0007)

Local structure only: `parents`, `generation` (0 = **oldest** retained), `mate_edges`,
`mate_round_id`, `mate_pair_id` (= `full_sibs`, renumbered globally), CSR reverse indices for
offspring and mates. `PedigreeGraph.from_population(pop, generations=None)` walks `pop.past` (oldest
first), shifts parent indices into the previous block (out-of-range -> -1), takes mate edges from the
generation that mated. Cached as `pop.pedigree_graph`, invalidated every generation. Methods:
`offspring_of`, `mates_of`, `mate_edges_of`, `parents_of`, `n_mates`, `ancestors(i, max_up=4)`
(shortest meiosis distance), `mating_chain(a, b, max_len=6)` (BFS on the mate forest; returns
`N_mu`, `members`, `round_ids`), `mate_graph_is_forest`. Truncation is the design: a path through a
dropped generation is unreachable and reports unrelated, so first cousins need
`keep_past_generations >= 2`.
[WART, bug-like, from reading] `from_population` only assigns parents for blocks with `g > 0` in the
`past` chain and ignores `parent_source='current'`, so the graph of a **flattened** population
(`past[1] is None`) has mate edges but **no parent edges**.

### 3.3 Path signatures and predicted covariance (`pedigree/paths.py`, theory)

A path = lineal chains + at most one mating chain here. `PathSignature(sum_N_lin, sum_N_o,
mating_chains=((N_mu, N_o),...), proband_A_case, proband_B_case, mating_round_ids)`, cases in
`{'sink','source','terminal_mating'}`; `key` sorts chains and cases; `systematic_name()` e.g.
`Lin6-Mu[2/0,3/2]-src+snk`. Closed forms (writeup `relative_covariance` section 2.3):
- `implied_covariance`: `c(0)=1`, `c(N_mu) = rho_g rho_y^(N_mu-1)` (or `rho_g` times the product of
  per-mating realized `rho_y` when given).
- `chain_weight(N_mu, N_o) = 2^-N_o sum_{n=0}^{N_o} C(N_o,n) c(|N_mu-n|)` (D-0008: the binomial form is
  the single source of truth; full sibs `(1+rho_g)/2`, half `(1+2rho_g+rho_g rho_y)/4`, step
  `rho_g((1+rho_y)/2)^2`). `N_S` deliberately not implemented.
- `proband_correction`: sink 1, source `(1+rho_y)/(1+rho_g)`, terminal mating `rho_y/rho_g`.
- `predicted_cov(sig, V_A, rho_y, rho_g, phenotypic=True, rho_y_by_round=None) =
  V_A ((1+rho_g)/2)^(sum_N_lin - sum_N_o) prod_j w_j [* C_A C_B]`; raises on an `(N_mu=1, N_o=1)` chain
  (double-counted meiosis) and on a chain crossing several rounds unless `rho_y_by_round` is a
  mapping or `'pooled'` (D-0014). `predicted_corr` divides by `V_Y`. Works with sympy symbols.

### 3.4 `relate()` and enumeration (`pedigree/relate.py`)

`relate(graph, A, B, rho_y, rho_g, V_A=1, V_Y=1, floor=0.005, max_up=4, max_mating_chains=1,
rho_y_by_round=None, return_all=False) -> RelateResult(A, B, signature, name, cov, corr, label_name,
label_agrees, n_expanded, all_paths)`. Algorithm as implemented:
1. Raise if the graph has >1 matching round and `rho_y_by_round is None` (D-0014).
2. Endpoints of each proband: itself, ancestors up to `max_up` ("up", proband is a sink),
   descendants up to `max_up` ("down", proband is a source).
3. For each endpoint pair: identical node with one endpoint being a proband -> lineal signature;
   identical node with both `n > 0` is **skipped** (siblings and cousins are found only through the
   parents' or grandparents' mate edge). Otherwise BFS mating chain; containment rule for each "up"
   endpoint (the chain must contain both parents of the second-oldest individual on that lineal
   chain: separates full from half sibs); `N_o` = number of "up" endpoints; `(N_mu=1, N_o=1)` skipped.
4. Score `predicted_corr`; drop `corr < floor`; take the maximum. Name via `KNOWN_SIGNATURES` (13
   names: self, parent-offspring, grandparent, great-grandparent, full/half/step/step-step siblings,
   avuncular full/half, first cousins, parent--parent (mates), parents of a married couple) else
   systematic. Separate parameter-free label (fewest total steps, fixed tie-breaks); disagreement is
   reported as `label_agrees=False`.
[DOC != CODE] the docstrings describe best-first expansion with admissible pruning; the code
enumerates every candidate and then takes the maximum (same answer, no pruning). `max_mating_chains`
is documented as having no ceiling (D-0010) but only 0 or 1 chain is ever generated. The floor is on
the **signed** correlation, so negative predicted correlations (disassortative mating) report
unrelated. Dead condition `... or True` in `_chain_contains_parent_pair`.

`enumerate_class(graph, spec, limit=None)` generates pairs constructively for `full_sibs`,
`half_sibs`, `step_sibs`, `parent_offspring`, `grandparent`, `avuncular` (via parents' full sibs
only), `first_cousins`, `parent_parent`, `married_couple_parents`.

### 3.5 True IBD and haplotype origin (`pedigree/ibd.py`)

`Haplos` `(N, M, 2)` int32 carries founder haplotype IDs through the same meioses as `H`.
[KEEP, gotcha] `track_haplotypes=True` at construction fills `-1` (unrelated); IDs exist only after
`set_founding_haplotypes()` (founder i gets IDs `2i`, `2i+1`; sets tracking on). Unrelated-offspring
generations reset IDs to -1. IBD is measured **per variant** (not genetic length).
- `get_true_IBD1(h_i, h_j)` (equal IDs, -1 never IBD); `get_true_IBD_tensor` `(M,2,2)`;
  `get_true_IBD_arr` 0/1/2 (IBD2 = (00 and 11) or (01 and 10)); `get_coeff_kinship` = mean over variants
  of (count of IBD haplotype pairs)/4; `get_coeff_relatedness` = 2 x kinship; `get_coeff_inbreeding`
  = IBD between own haplotypes.
- `compute_K_IBD(Haplos, standardize=False)`: N x N relatedness, diagonal `1+F`, Python double loop;
  `standardize` = `(K - mean K)/(1 - mean K)` (Young et al. 2018) and **prints** the mean.
- `Population.extract_IBD_segments(i_idxs, j_idxs, i_chrs, j_chrs)` -> `IBDSegment(start, end, i_chr,
  j_chr)` (inclusive variant indices) with `.i`, `.j` set; `extract_crossover_points`.
- `greedy_unrelated_subset(K, max_relatedness)`: repeatedly keep the active vertex with lowest
  (degree, weighted degree, index) in the "relatedness > threshold" graph, drop its neighbours.
  Used by `Population.find_unrelated_individuals` / `prune_related_individuals` (GRM or IBD).

## 4. Estimation and analysis

| function | kind | inputs -> outputs |
|---|---|---|
| `run_REML` | estimator | `y`, `Rs`/`Zs`, `X` -> variance components |
| `run_HEreg` | estimator | same inputs -> variance components |
| `run_GWAS`, `Trait.run_GWAS` | estimator | `y`, `G`, covariates, `G_par` -> per-variant effects |
| `run_EO_AM` | estimator | `X`, PGS weights, chromosome starts -> AM coefficient |
| `compute_PCA`, `Population.compute_PCA`, `SuperPopulation.compute_PCA` | analysis | genotypes -> `PCAResult` |
| `store_neighbor_matrix`/`store_LD_matrix`, `genome/ld.py` | analysis | `X`, `BPs` -> sparse corr, r^2 |
| `compute_GRM`, `get_GRM`, `get_DGRM`, `get_RDR_SNP_GRMs`, `get_relatedness_matrix` | analysis | genotypes -> N x N kernels |
| `impute_Gpar` | estimator | `G` (+sibs/PCs) -> imputed `G_par` + error metrics |
| `get_FST` | estimator | two frequency vectors -> FST |
| `measure_am_quantities`, `measure_mate_correlations`, `measure_segregation_variance` | measurement of truth | simulated population -> realized quantities |
| `predict_*` (AM), `compare_to_theory`, `predicted_cov`/`chain_weight`, `predict_halfsib_fullsib_ratio`, `get_exp_PGS_R2`, `get_PGS_N_for_R2` | **theory** | closed forms |
| `simulate_PGS_weights`, `simulate_pgs_standardized_weights` | **simulation**, not estimation | noisy weights |

**REML** (`estimation/reml.py:1230`, `run_REML(y, Rs=None, Zs=None, X=None, init=None,
method='AI_stochastic', tol=1e-4, max_iter=30, constrain=False, std_y=False, verbose=2, n_probes=50,
seed=42, dtype=float32, safety_checks=True)`): model `V = sum_k theta_k V_k + theta_e I`,
`V_k = R_k` (N x N) or `Z_k R_k Z_k^T` (`R_k` default `I`). `y` is always centered (optionally
standardized); covariates get an automatic intercept `[1|X]`. Methods: `AI_stochastic` (Rademacher
antithetic probes, float32), `AI`, `EM`, `NR`, `FS`. Warm start: dense-GRM HE moments clipped to
[0.02, 0.9] and rescaled to `Var(y)`, or general HE. With `safety_checks`, an unchecked run is
monitored; on trouble it reruns with per-iteration PSD checks, then falls back
`AI_stochastic -> AI -> FS`, `AI/NR -> FS`. Output dict: `var_comps{est,se,vcov}`,
`var_y{before_FE,after_FE,sum_comp,sum_comp_se}`, `fixed_effects{est,se,vcov}` (intercept first),
`algorithm{method,iterations,converged,...}`, `log_likelihood`. [DOC != CODE] docstring says
`tol` default 1e-5; code 1e-4. Duplicates `fast_greml` (audit item 23).

**HE** (`estimation/he.py`, `run_HEreg(y, Rs, Zs, X, constrain, std_y, pair_relatedness_threshold,
pair_filter_matrix, verbose=1)`): residualize `y` on `[1|X]` by OLS; regress `y_i y_j` on
`V_k[i,j]` over the upper triangle, **no intercept**; optional pair exclusion where
`pair_filter_matrix[i,j] > threshold` (default filter `V_0`); `theta_e = Var(resid y) - sum beta`;
SEs from OLS on pairs (treats pairs as independent [WART: anti-conservative]). `constrain` clips at 0.
`plotting.plot_HE_regression` instead plots binned squared differences `(y_i-y_j)^2` (classic HE), a
different formulation from the estimator.

**GWAS** (`estimation/gwas.py`): per variant, OLS `y ~ 1 + covariates [+ G_par_j] + x_j`
(`fit_linear_regression`); `standardize_y` standardizes `y`; `standardize_geno` is **metadata only**
(the caller chooses `G` or `X`). `GWASresult` holds `beta_est/se`, `gamma_est/se` (parental),
optional intercepts, covariate effects, `coef_vcov`, `residual_var`, `rss`, `get_exp_PGS_R2(h2)`.
`Trait.run_GWAS` passes `pop.X` (standardized) or `pop.G`, PCs from `pop.X`, and the **raw** true
`G_par` even when genotypes are standardized [WART: mixed scales in the within-family model].

**PGS:** `get_exp_PGS_R2(h2, N, M) = h2^2/(h2 + M/N)`; `get_PGS_N_for_R2 = R2 M / (h2 (h2 - R2))`.

**EO-AM** (`estimation/am.py:run_EO_AM(X, pgs_weights, chrom_idx, adjust_PCs=0,
even_against_odd=True, standardized_geno=False)`): PGS on odd and on even chromosomes, each
standardized; regress one on the other (+ PCs computed from the predictor-side variants only);
returns `theta_est/se`. Chromosomes come from `chrom_idx` (`get_chrom_idx`), so under `no_linkage`
"chromosomes" alternate variant by variant.

**PCA** (`genome/pca.py:compute_PCA(X=None, G=None, p=None, n_components=2, impute, std_method)`):
eigen-decomposition of `X X^T` (N <= M) or `X^T X`; `scores = U S` (unscaled); each PC's sign fixed so
its largest-magnitude score is positive; `explained_variance_ratio = eigenvalue / ||X||_F^2`.

**LD** (`genome/ld.py`): neighbour pairs within `LDwindow` of `BPs` (default the whole span);
`corr_jk = X_j . X_k / N` for neighbours only (Python double loop); `LD = corr^2`; stored on the
population as `neighbor_matrix`, `corr_matrix`, `LD_matrix`.

**GRMs.** `compute_GRM(X, w=None) = X X^T / M` (or weighted). `Population.get_GRM(std_method=
'observed'|'binomial')` cached per method; `standardize_G` centers on `n_hap p`, divides by observed
SD or `sqrt(n_hap p(1-p))`, monomorphic SD -> 1. `get_DGRM(method='genome_wide', std_method=
'binomial')`: `H = K K - (N/M) K`, `D = H / (tr H / N)`; `'between_chroms'` replicates `makeDGRM.cpp`:
`B = ((M K)(M K) - sum_k Z_k Z_k^T Z_k Z_k^T) / (N M^2)`, `D = (1 - sum_k pi_k^2) / mean(diag B) * B`.
`get_RDR_SNP_GRMs(G_par=None, std_method)`: `R_oo = X_o X_o^T/M`,
`R_pp = X_par X_par^T/(2M)` (`X_par` standardized to variance 2 with `p_par = mean(G_par)/4`),
`R_op = (X_o X_par^T + X_par X_o^T)/(2M)`.

**Parental genotype imputation** (`Population.impute_Gpar(method, compute_error=False)`):
`'sibs_linear'`: 2 x full-sib mean genotype (warns for singletons); `'AF_pop'`: `G + 2p`;
`'AF_PCs'`: `G + 2 p_adj`, `p_adj = clip(p + 0.5 sqrt(2p(1-p)) X_hat)`, `X_hat` = rank-k PCA
reconstruction of `X`; `compute_error` adds `utils.matrix_metrics.summarize_matrix_error` against the
true `get_Gpar()` (MSE, RMSE, MAE, Pearson, per-axis correlations).

**FST** (`genome/frequencies.py:get_FST(p1, p2, method='wright'|'hudson', N1, N2)`): ratio of means
over informative sites; Wright `(p1-p2)^2 / (pbar(1-pbar))`; Hudson with finite-sample correction.

**AM equilibrium theory** (`estimation/am_equilibrium.py`): `predict_rho_g_eq =
(1 - sqrt(1 - 4 rho_y h2_0 (1-h2_0))) / (2(1-h2_0))`; `predict_VA_eq = V_A0/(1-rho_g)`;
`predict_h2_eq = h2_0/(1 - rho_g(1-h2_0))`; `predict_seg_var = V_A(1-rho_g)/2`;
`predict_VA_eq_exact = (V_A0 - 2 sum beta^2 a_kk)/(1-rho_g)`; `predict_seg_var_exact =
(V_A0 - 2 sum beta^2 a_kk)/2`; `predict_VA_eq_corrected = V_A0/(1-rho_g) [1 - rho_g/(2(1-rho_g)M_e)]`.
Measurement: `measure_mate_correlations(parent_pop, trait, component)` reads `mate_edges` (falls back
to `spouses`); `measure_segregation_variance` = `Var(g_o - (g_m+g_p)/2)` [caveat: parent and offspring
values share units only when `force_var=False`]; `measure_am_quantities(pop, trait,
standardization, component, include_drift)` -> `AMMeasurements` (V_A realized, V_Y, h2, rho_y,
rho_g, Var eps_o, pinned and current effect-based V_A, M_e, sum beta^4, sum beta^2 a_kk, V_E,
covariance-free h2, Corr(g, e), parent V_A/h2, drift); `compare_to_theory(measured, VA_0, h2_0,
cov_free=True)` evaluates predictions at **measured** inputs (rho_g measured, not predicted) and
returns predicted/measured/relative error per equation label.

## 5. I/O and plotting

- **GCTA** (`io/gcta.py`): `export_GRM_GCTA(grm, M, prefix)` writes the lower triangle including the
  diagonal as float32 `.grm.bin`, constant `M` in `.grm.N.bin`, and `.grm.id` with **IDs 1..N**
  (FID = IID = row number). `read_GRM_GCTA(path, read_N, read_id)` returns a float32 matrix (or a
  dict). `read_table_GCTA(path, keep=None, standardize=False, discretize=None, skip_FID=False)`:
  FID/IID then 1-based data columns; rows with missing tokens in selected fields are dropped with a
  warning; `discretize` columns become dummies dropping the first sorted category; returns
  `values, iid, fid, columns, keep_columns, discretized_columns`. `export_trait(y, path,
  format='GCTA')` writes `i i y_i` with IDs 1..N.
- **Alignment** (`io/alignment.py`): `subset_grm_by_ids(grm, ids, target_ids)`;
  `align_samples(y, y_ids, X, X_ids, Rs, R_ids, keep)` -> intersection of IDs in the order of the
  first provided group, with a fast path when all ID vectors match exactly; `prepare_reml_inputs` is
  an alias with `y` and `Rs` required. [WART for real data] its warnings print up to five IDs.
- **Not on `beta`:** genotype export. Branch `sim-validation` (never merged; forked from old `main`)
  has `io/plink.py` (pgen via `pgenlib`, per-chromosome filesets, namespaced IIDs),
  `io/sim_export.py` (`ibd_pairs.tsv`, phenotype, `variants.base/effects.tsv`, JSON truth,
  relationship-class mapping built on the removed `Pedigree` layer) and `traits/environment.py`
  (class-keyed shared environment). simmgr's `generation_manifest.py` already expects that layout
  (`chr*.pgen`, `variants.tsv`, `ibd_pairs.tsv`, population truth JSON, IIDs `<alias>_<i>`).
- **Persistence** is pickling: simmgr's `population_store.py` pickles whole `Population` objects;
  `pedigree/pedigree.py` keeps an empty `Pedigree` class so old pickles load; `pedigree_graph` uses
  `getattr` for the same reason (audit item 24).
- **Plotting** (lazy matplotlib): `plot_over_time` (metric lines, vertical lines at `T_breaks`);
  `plot_freq_over_time` (allele-frequency trajectories, or mean plus quantiles; needs retained metric
  history); `plot_LD_matrix` (heat map of `LD_matrix` or `corr_matrix`, optional monomorphic skip);
  `plot_population_PCA` / `plotting.genome.plot_PCA` (scatter of two 1-based PCs, axis labels with %
  variance, coloured by a trait, `subpop` categorical); `plot_site_frequency_spectrum` (MAF or count
  histogram); `plot_HE_regression` (binned `(y_i-y_j)^2` against relatedness with 95% CIs).

## 6. Downstream callers

Counts are occurrences / files over code only (`.py`, notebook code cells; no outputs or data),
from a static scan of names defined in the alpha package. simmgr: 7 files; IRI:
`scripts/simulations` (2 scripts + 9 sandbox notebooks); h2est: 1 script; popstatgensim
`notebooks/`: 6.

| API | simmgr | IRI | h2est | notebooks |
|---|---|---|---|---|
| `Population(...)` | 8/6 | 22/9 | | 10/6 |
| `.add_trait` | 3/3 | 11/9 | | 8/6 |
| `.simulate_generations` | 3/3 | 17/10 | | 12/6 |
| `.set_params` | | 2/1 | | 3/3 |
| params by keyword: `R_type` / `related_offspring` / `AM_r` / `AM_trait` / `n_offspring_dist` | | 9/6, 7/4, 6/5, 6/5, 6/4 | | 3/1, 5/3, 5/3, 3/3, - |
| `mate_q` / `offspring_f` / `AM_type` / `forbid_mate_cycles` | | | | 16/3, 13/3, 3/3, 1/1 |
| `keep_past_generations` | 3/1 | 13/9 | | 7/4 |
| `R_type='indep'` (now raises) | | 9/6 | | |
| `generate_genetic_effects` | 3/3 | 7/7 | | 1/1 |
| `GeneticEffect` / `FixedEffect` / `RandomEffect` / `Trait` | | 3/3, 2/2, 2/2, 2/2 | | 6/3, -, -, - |
| `force_var=` / `M_causal` / `dist=` / `var_Eps=` | 3/3, 8/4, -, 3/3 | 7/7, 16/8, 7/4, 11/9 | | 1/1, 8/4, -, 4/4 |
| `.traits[...]` / `.y_` / `.y` | 3/3, 1/1, 2/2 | 65/9, 15/7, 19/9 | | 1/1, -, 1/1 |
| `.effects[...]` / `.effects_standardized` / `.j_causal` | 1/1, 1/1, 1/1 | 3/3, 5/4, - | | |
| `.get_h2` / `.get_vcov` / `.simulate_PGS_weights` / `.add_effect` / `.add_popstrat` | 1/1, -, -, -, - | 2/2, 17/8, 3/2, 1/1, 2/2 | | |
| `.G` / `.X` / `.p` / `.N` / `.M` / `.params` | 3/3, -, 1/1, -, 2/1, 2/1 | 4/3, 7/3, 7/3, 6/5, 1/1, - | | -, -, -, 9/3, -, - |
| `.past[...]` / `.relations[...]` | | 4/3, 2/2 | | 11/3, 15/3 |
| `.get_Gpar` / `.get_RDR_SNP_GRMs` / `.get_GRM` / `.get_DGRM` / `.get_G_std` | 3/3, 1/1, -, -, - | 1/1, 10/8, 2/2, 4/4, 1/1 | | -, 1/1, -, -, - |
| `.impute_Gpar` / `.prune_sibs` / `.prune_related_individuals` / `.get_spouse_corr` / `.get_chrom_idx` | | 3/1, 3/3, 3/3, 3/2, 1/1 | | |
| `SuperPopulation` / `.from_FST` / `.join_populations` / `.pops` / `.active_i` / `.add_subpop_trait` | | 15/4, 3/3, 4/4, 26/4, 10/3, 1/1 | | |
| `run_REML` / `run_HEreg` / `run_EO_AM` | 1/1 | 34/9, 2/2, 1/1 | | 13/3 |
| `compute_GRM` / `compute_PCA` / `get_FST` / `draw_p_FST` / `draw_p_init` / `compute_genetic_value` / `build_design_matrix_from_groups` | | 4/2, 1/1, 8/4, 2/1, 2/2, 4/3, 2/2 | | 12/2, -, -, -, -, -, - |
| `plot_PCA` / `plot_site_frequency_spectrum` | | 1/1, 1/1 | | |
| `compute_K_IBD` | | | 1/1 | |
| `PedigreeGraph(.from_population)` / `relate` / `enumerate_class` / `.flatten_generations` / `.assign_sex` | | | | 6/3 (3/3), 3/3, 6/3, 2/2, 3/3 |
| mating helpers (`normalize_survival`, `offspring_pmf`, `pmf_mean`, `pmf_dispersion`, `mean_n_mates`, `mean_offspring_per_pair`, `build_mate_graph`, `measure_mate_chain_correlation`, `predict_halfsib_fullsib_ratio`, `validate_offspring_pmf`) | | | | 17/3, 14/3, 18/3, 11/3, 11/3, 12/3, 3/1, 2/1, 3/1, 2/1 |
| pickling `Population` | 7/3 | | | |

Readings: simmgr is a thin consumer (build, simulate, pickle, `get_Gpar`, `get_RDR_SNP_GRMs`, `y_`,
`effects_standardized`, `j_causal`) plus an export contract that only exists on `sim-validation`.
IRI is the heaviest user: `SuperPopulation` structure and joins, trait component access (`y_`,
`get_vcov`), RDR and DGRM kernels, `impute_Gpar`, pruning, `run_REML`; it still passes
`R_type='indep'`, which audit-scaling now rejects. h2est only calls `compute_K_IBD` for truth
relatedness. The repo notebooks exercise the mating model, the pedigree layer and `flatten_generations`.

## 7. Warts (drop or change in the rewrite)

Already marked inline; consolidated here, grouped.

**State and randomness.** Global `np.random` with `Population(seed=)` reseeding it; `from_H` inside
subset/join draws a throwaway sex vector, shifting the stream. `past[0] is self` and per-generation
deep copies (audit item 2). `K` is an identity placeholder. `Tuple` used in `population.py` signatures
but never imported (harmless only because of postponed annotations).

**Silent wrongness, bug-like.** `related_offspring=False` leaves stale relations (2.7). A user
`'fixed'` trait is carried row-wise into unrelated offspring (1.8). `PedigreeGraph.from_population`
drops parent edges of flattened populations (3.2). `draw_p_FST` breaks with array `F` and monomorphic
`p0` (2.1). `relate` prunes negative correlations and ignores `max_mating_chains > 1` (3.4).
Within-family GWAS mixes standardized `x` with raw `G_par` (4). `measure_segregation_variance`
assumes shared units that `force_var=True` breaks (4).

**Doc != code.** "var overrides beta" (sign survives); "flipping to its alternate" (symmetric);
REML `tol`; `relate` "best-first pruning"; `max_mating_chains` "no ceiling"; `get_FST` error message
names `'exact'` instead of `'wright'`.

**Unreachable or half-wired.** `relative_of` relative exclusion; `forbid_repeat_mates`;
`FixedEffect(weights=)` raises; `meiosis.py` not wired in; `validate_offspring_pmf` never called;
`offspring_pmf` reachable only by hand; selection weights ignored by `offspring_f` except in repair;
the `sim-validation` export layer unmerged while simmgr depends on its file contract.

**Duplication and confusing names.** `'fixed'` vs `'permanent'`; `var_initial`; two selection models;
two HE formulations (estimator vs plot); `hardy_weinberg_departure`/`effective_n_variants` exported
from both `traits` and `estimation`; `estimation/_common.py` re-exports private REML helpers;
`reml.py` vs `fast_greml`; `P` once meant ploidy and still means the REML projection matrix;
`update_G_std(update_var=True)` uses `M var(beta)`; `get_vcov(prettify=True)` returns strings and uses
ddof 1; `n_offspring_dist` (constant/poisson) vs `offspring_pmf` dists vs `offspring_f`.

**Hidden coupling.** Effects read magic `inputs` keys (`G`, `G_std`, `G_par_std`,
`_trait_components`, `_current_trait_name`) and `pop` back-references (audit item 21); trait order in
`pop.traits` is a dependency graph; mating relations written into `past[1]`; chromosomes inferred from
`R == 0.5` and positions are `arange(M)` (audit items 9/10); SuperPopulation list-valued kwargs are
per-population (`mate_q=[...]` misread); `get_Gpar` guesses `parent_source` for old objects.

**Scale and I/O.** Python double loops (`compute_K_IBD`, LD, GWAS per variant, `get_ancestors`) and
dense N x N continuous kernels (audit item 7); `compute_K_IBD` prints; exports use row numbers as IDs;
alignment warnings print sample IDs; persistence by pickle with a compatibility shim.

## 8. The behaviours easiest to lose

1. Per-allele effects are the invariant across generations; `effects_standardized` is re-derived from
   each generation's **observed** SDs (float32), and genetic values are `G @ b` on **uncentered**
   dosages (1.2).
2. `force_var` semantics: default False on genetic effects (V_A free to inflate under AM), True on
   noise and random effects; exact empirical rescaling every regeneration with no centering; the
   pinned-variance warning under AM (1.2, 1.6).
3. `RandomEffect` reseeds from a fixed seed on every regeneration (stable cluster effects across
   generations), and kernels defined by matrices or arrays are silently dropped on every reshape (1.5).
4. Vertical transmission = `FixedEffect(relation='parents')` reading the parents' **realized**
   phenotype from `past[1]`, mean over valid parents, zero with a warning when no parent generation
   exists; effects and traits generate in insertion order and may read only earlier ones (1.4, 1.7).
5. Mating mechanics: AM values scaled to exact variance 1, rank matching against `rho a + eps` with
   `Var(eps)` exactly `1 - rho^2` over all N, fresh noise per round (so mates of one individual
   correlate at `rho^2`), index-order truncation in round 1, repair window of 32 with dropped pairs
   counted, per-round realized `rho_y` recorded (2.4).
6. Offspring allocation: N is constant; default `'constant'` gives exactly two offspring per pair
   under monogamy; `offspring_f` is iid plus repair with the distortion recorded (2.4).
7. The UK-fitted `mate_q` and `offspring_f`, which exist only in `notebooks/fit_uk_mating.ipynb` (2.4).
8. Mate relations live on the generation that mated (`past[1]`), and the relations dict format
   (`parents`, `parent_N`, `parent_source`, `full_sibs` = mate-pair id) is what every pedigree, VT,
   `G_par` and measurement reader assumes (2.9, 3.1).
9. The `relate` signature algebra: binomial chain weight, proband corrections, `(N_mu=1, N_o=1)`
   exclusion, the containment rule separating full from half sibs, and the D-0014 refusal to pool
   rounds (3.3, 3.4).
10. Join and flatten semantics: current generation first, `parent_source='current'`, traits
    re-generated on the pooled genotypes with the **first** population's effects while noise is kept;
    `SuperPopulation.add_trait` shares standardized effects but derives per-allele effects per
    subpopulation (1.8, 2.10, 2.11).
