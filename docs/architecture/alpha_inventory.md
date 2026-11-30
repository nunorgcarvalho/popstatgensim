# Alpha inventory: what popstatgensim does today, precisely

Input to the beta rewrite. This is the checklist of behaviours a from-scratch rewrite must keep,
change on purpose, or drop on purpose. It is not a tutorial.

- **Source read:** branch `audit-scaling` at `f3a74a5` (= `beta` + 22 commits: diploid-only, `no_linkage`
  rename, `generate_chromosomes` fix, standalone `meiosis.py`, lazy imports, round-1 mating skip).
  Paths are relative to `src/popstatgensim/` unless they start with `notebooks/` or `docs/`.
- **Performance** problems are in `docs/architecture/scaling_audit_2026-11.md` (audit-scaling
  branch) and are not repeated here; this file cites its item numbers where relevant.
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

_In progress._

## 4. Estimation and analysis

_In progress._

## 5. I/O and plotting

_In progress._

## 6. Downstream callers

_In progress._

## 7. Warts

_In progress._
