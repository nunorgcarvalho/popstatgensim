# Multi-dimensional assortative mating: design note

Status: **design only, nothing implemented.** Written 2026-12-02 against `integration` at `89ea322`.
Prototypes and every number quoted below are in scratch,
`/n/scratch/users/n/nur479/w011741/` (`mdam.py` plus `exp1`-`exp7`, each with an `.out` file);
they are throwaway numpy code, not a draft of the package code.

**Question.** Mates are correlated on several traits at once with different strengths (a focal
trait at about 0.4 and age at about 0.9, say). psgs today has *composite* assortment
(`mating/assortment.py`): one standardized weighted index per sex and one target correlation
$r$, realized by a rank copula (`mating/pairing.py`). Can composite assortment express this? If
not, what would, and how does it fit the existing pairing machinery?

**Short answer.**

1. Composite assortment always produces a **rank-1** cross-covariance between the mates' trait
   vectors. A multi-dimensional target reduces to composite assortment **if and only if** it has
   rank 1 (one nonzero canonical correlation). Uncorrelated traits do **not** make the two
   coincide. With uncorrelated traits, composite assortment forces the cross-trait mate
   correlation to $\pm\sqrt{\rho_1\rho_2}$ and caps $\rho_1+\rho_2$ at $r \le 1$. So "focal
   trait 0.4, age 0.9" is impossible as a composite (0.4 + 0.9 > 1), and any composite that
   includes age adds a spurious female-trait-to-male-age correlation.
2. The natural target is the cross-correlation matrix $C$ between the female and male trait
   vectors. It is feasible iff the canonical correlations, the singular values of
   $\Sigma_f^{-1/2} C\, \Sigma_m^{-1/2}$, are at most 1. If the user specifies only the
   like-with-like correlations $\rho_k$, the cross terms are filled by the
   **maximum-entropy** completion: each trait sorts only on itself, and cross-trait mate
   correlations arise only through the within-sex trait correlations.
3. **Recommended algorithm:** the **canonical serpentine rank copula**. Whiten, take the SVD of
   the target, build noisy male mate values exactly as the 1-D algorithm does, and pair the two
   sexes along a boustrophedon order of rank bins. Then make one calibration pass. It costs
   $O(p\,n\log n)$ (about 20-45 ms per round at $n=100{,}000$ in prototype numpy) and is
   unbiased to about 0.002-0.005 after calibration. **In one dimension it is exactly the current
   algorithm.** It keeps the rank-order structure that the repair window, rounds and demes
   rely on.

Notation. $x_f\in\mathbb R^{k_f}$ and $x_m\in\mathbb R^{k_m}$ are the trait vectors on the
female and male side, each trait standardized over the adults (or within the deme), as
`Assortment` already standardizes. $\Sigma_f, \Sigma_m$ are the within-sex covariance
(correlation) matrices. $C=\operatorname{Cov}(x_f,x_m)$ over unions is $k_f\times k_m$, and
$C_{ij}$ is the correlation of the female's trait $i$ with the male's trait $j$.
$\rho_k = C_{kk}$ is the like-with-like mate correlation of trait $k$. $n$ is the number of pairs
in a matching round.

---

## 1. The target: a cross-correlation matrix

**Joint constraint.** The $2k$-dimensional covariance of a couple's traits is

$$
\begin{pmatrix}\Sigma_f & C\\ C^\top & \Sigma_m\end{pmatrix}\succeq 0
\iff
\bigl\|\Sigma_f^{-1/2}\, C\, \Sigma_m^{-1/2}\bigr\|_2 \le 1 .
$$

Write $\tilde C = H_f^{-1} C H_m^{-\top}$ for any square roots $H H^\top=\Sigma$, with SVD
$\tilde C = U D V^\top$ and $D=\operatorname{diag}(d_1\ge\dots\ge d_p>0)$. The $d_j$ are the
**canonical correlations** between the female and male trait vectors, and $p=\operatorname{rank}C$.
Feasible means $d_1\le 1$. Examples with uncorrelated traits ($\Sigma=I$):

- $C=\operatorname{diag}(0.4,0.9)$ is feasible ($d=(0.9,0.4)$);
- $C=\begin{pmatrix}0.9&0.5\\0.5&0.9\end{pmatrix}$ is not ($d_1=1.4$).

Feasibility depends on $\Sigma$, which AM itself changes across generations. A user-specified
full $C$ therefore has to be checked at pairing time, every generation, not only at
construction.

**Finite samples and non-Gaussian traits.** In a round, the realized
$\hat C(\pi)=\frac1n X_f^\top P_\pi X_m$ ranges over the image of the permutation matrices.
For a trait whose female and male distributions differ (a discrete trait, or one with
sex-specific skew), the largest attainable like-with-like correlation is the sorted
(comonotone) one, below 1. The 1-D rank copula has the same limit today.

**Identifiability.** Data on couples identify $C$, $\Sigma_f$ and $\Sigma_m$ (second moments).
Whether a cross-trait mate correlation is *direct* (mates choose on the cross pairing) or
*induced* (they sort on each trait, and the traits are correlated within sex) is not a
moment-level fact. It is a model statement, identified only under a choice model. The standard
choice is the maximum-entropy (Choo-Siow / Dupuy-Galichon) model:

$$
P(\pi)\ \propto\ \exp\Bigl(\sum_i x_{f,i}^\top A\, x_{m,\pi(i)}\Bigr),
$$

with an **affinity matrix** $A$. For Gaussian marginals it has a closed form (Bojilov and
Galichon 2016). Whiten with $u=H_f^{-1}x_f$ and $v=H_m^{-1}x_m$, and take the SVD
$\tilde A = H_f^\top A H_m = U\,\operatorname{diag}(s)\,V^\top$. Then the coupling is Gaussian
with

$$
C = H_f\, U\,\operatorname{diag}(d)\, V^\top H_m^\top,\qquad s_j=\frac{d_j}{1-d_j^2},\qquad
d_j=\frac{\sqrt{1+4s_j^2}-1}{2s_j},
$$

and in one dimension $A=\rho/(1-\rho^2)$. $\tilde A$ and $\tilde C$ share singular vectors, so
the map between affinity and cross-covariance is one scalar function per canonical direction.

**Max-entropy completion of like-with-like targets.** The user will usually know $\rho_k$
(edu 0.4, age 0.9) and not the cross terms. The proposed default is a **diagonal affinity**
$A=\operatorname{diag}(\alpha)$: only like-with-like terms, with $\alpha$ solved numerically
(a $k$-dimensional root) so that $C_{kk}=\rho_k$. This is the precise sense of "mates sort on
each trait with its own strength, and on nothing else". The cross terms of $C$ are then whatever
the within-sex correlations induce:

- with $\Sigma=I$, $C=\operatorname{diag}(\rho)$ and $\alpha_k=\rho_k/(1-\rho_k^2)$;
- with within-sex correlation $s=0.3$ and $\rho=(0.4,0.9)$: $\alpha=(0.427, 4.717)$ and
  $C_{12}=C_{21}=0.285$ (E1).

The alternative completion, cross terms set to zero, needs negative off-diagonal affinities
when traits are correlated (active *dis*assortment across traits), and is not always feasible.
Offer it, but not as the default.

---

## 2. When multi-dimensional AM reduces to composite AM

Composite pairing sees $x$ only through the indices
$a_f = u^\top x_f/\sqrt{u^\top\Sigma_f u}$ and $a_m=v^\top x_m/\sqrt{v^\top\Sigma_m v}$. Here
$u=v=w$ for `on=`, and $u,v$ come from `female_on`/`male_on`. Two facts:

- (i) given the two indices of a pair, the rest of $x_f$ and $x_m$ is independent between the
  mates, because neither the noise nor the sort ever reads it;
- (ii) $E[x\mid a]=\Sigma w\,a/\sqrt{w^\top\Sigma w}$. This is exact for Gaussian (elliptical)
  traits and the best linear predictor otherwise.

By the law of total covariance,

$$
C_{\text{comp}}=\operatorname{Cov}\bigl(E[x_f\mid a_f],E[x_m\mid a_m]\bigr)+\underbrace{E\bigl[\operatorname{Cov}(x_f,x_m\mid a_f,a_m)\bigr]}_{=0}
= r\,\frac{\Sigma_f u\, v^\top\Sigma_m}{\sqrt{u^\top\Sigma_f u\;v^\top\Sigma_m v}},
\qquad\text{and for } u=v=w:\quad
C_{\text{comp}}= r\,\frac{\Sigma w w^\top\Sigma}{w^\top\Sigma w}.
$$

This is **rank 1**. Conversely, every feasible rank-1 target $C=c_f c_m^\top$ is a composite,
with $u=\Sigma_f^{-1}c_f$, $v=\Sigma_m^{-1}c_m$ and
$r=\sqrt{c_f^\top\Sigma_f^{-1}c_f\;c_m^\top\Sigma_m^{-1}c_m}=d_1$. A symmetric rank-1 target with
$c_f\propto c_m$ is the plain `on=` form. Hence:

> **Multi-dimensional AM reduces to composite AM exactly when $\operatorname{rank} C \le 1$**,
> i.e. when only one canonical correlation is nonzero.

**The user's question: uncorrelated sorted-on traits.** Take $\Sigma=I$ and
$w=(w_1,w_2)$. Then

$$
C_{\text{comp}}=\frac{r}{w_1^2+w_2^2}\begin{pmatrix}w_1^2 & w_1w_2\\ w_1w_2 & w_2^2\end{pmatrix},
\qquad
\rho_1+\rho_2=r\le 1,\qquad C_{12}=C_{21}=\operatorname{sign}(w_1w_2)\sqrt{\rho_1\rho_2}.
$$

The multi-dimensional target with these traits is $C=\operatorname{diag}(\rho_1,\rho_2)$. That
has rank 2 whenever both $\rho_k\ne0$, so **uncorrelated traits do not make them coincide.**
They coincide only if one of the two $\rho_k$ is 0, which is single-trait assortment.
Uncorrelatedness does simplify the multi-dimensional problem: the canonical variates are then
the traits themselves, so the matching is a joint "product" of two 1-D rank copulas. It is still
one matching, and not a composite.

Composite assortment on uncorrelated traits differs in two concrete ways:

- **budget:** like-with-like correlations share $r$. Focal 0.4 plus age 0.9 cannot be reached,
  and the reachable set is $\rho_1+\rho_2\le1$;
- **forced cross term:** the female's focal trait correlates with the male's age at
  $\sqrt{\rho_1\rho_2}$, for example $0.28$ for $\rho=(0.1,0.8)$, which real couples do not
  show.

**Correlated traits** ($\Sigma_{12}=s$). Composite can hit two given $\rho_k$ iff

$$
\frac{\rho_1+\rho_2-2|s|\sqrt{\rho_1\rho_2}}{1-s^2}\le 1 ,
$$

and the cross term is still forced to $\operatorname{sign}(s)\sqrt{\rho_1\rho_2}$, whatever $s$
is. For $\rho=(0.4,0.9)$ this needs $0.355\le|s|\le0.845$, with $r=1$ (perfect sorting on the
index) and cross term 0.6. The max-entropy multi-dimensional model at $s=0.3$ gives cross term
0.285.

**Checked numerically** (E1, $n=100{,}000$, standardized Gaussian traits; realized vs formula):

| setting | target or formula $C$ | realized |
|---|---|---|
| composite, $\Sigma=I$, $w=(1,1.5)$, $r=0.9$ | $\begin{smallmatrix}0.277&0.415\\0.415&0.623\end{smallmatrix}$ | $\begin{smallmatrix}0.276&0.415\\0.411&0.623\end{smallmatrix}$ |
| composite, $s=0.3$, $w=(0.5,1)$, $r=1$ | $\begin{smallmatrix}0.413&0.594\\0.594&0.853\end{smallmatrix}$ | $\begin{smallmatrix}0.409&0.591\\0.592&0.852\end{smallmatrix}$ |
| multi-dim, $\Sigma=I$, $\rho=(0.4,0.9)$ | $\begin{smallmatrix}0.4&0\\0&0.9\end{smallmatrix}$ | $\begin{smallmatrix}0.396&0.000\\0.000&0.899\end{smallmatrix}$ |
| multi-dim, $s=0.3$, $\rho=(0.4,0.9)$ (max-ent) | $\begin{smallmatrix}0.4&0.285\\0.285&0.9\end{smallmatrix}$ | $\begin{smallmatrix}0.397&0.285\\0.285&0.899\end{smallmatrix}$ |

(Uncalibrated serpentine in the multi-dim rows; §3 removes the remaining 0.003.)

**A non-solution worth naming.** Sorting half of the couples on trait 1 and half on trait 2
(across rounds or subsets) does give a rank-2 $C$. But it is a mixture: each like-with-like
correlation is at most $1/2$, and no couple is matched on both traits.

---

## 3. Algorithms that realize a target $C$ in one generation

All of them except the MCMC share one **construction**, a Gaussian copula in canonical
coordinates:

1. compute $\Sigma_f$, $\Sigma_m$ (sample, ddof 0, so whitening is exact in the sample), the
   whitened target $\tilde C$, and its SVD $U D V^\top$ (keep the $p$ dimensions with $d_j>0$);
2. female canonical variates $a = U^\top H_f^{-1}x_f\in\mathbb R^p$ and male variates
   $b=V^\top H_m^{-1}x_m$, both with identity sample covariance;
3. male mate values $m = D\,b + (I-D^2)^{1/2} e$, with $e$ standard normal made **exactly**
   uncorrelated with $b$ and exactly whitened in the sample;
4. an assignment $\pi$ that makes $a_i\approx m_{\pi(i)}$. If it were exact,
   $\operatorname{Cov}(a,b_\pi)=D$ and therefore $\operatorname{Cov}(x_f,x_{m,\pi})=C$, and the
   joint law is the Gaussian with cross-covariance $C$, which is the max-entropy coupling.

Step 4 is optimal transport with quadratic cost between two $p$-dimensional clouds. **For
$p=1$ it is sorting, and steps 1-4 are psgs's current algorithm exactly**: $a$ is the
standardized index, and $m=r\,\text{index}+e$ with noise of variance $1-r^2$. The algorithms
differ in how they solve step 4.

**(a) Exact assignment (Hungarian / Jonker-Volgenant), maximizing $\sum_i a_i^\top m_{\pi(i)}$.**
Optimal in the sample, with bias of about 0.001-0.004 at $n=2000$ (E2).
- Cost: $O(n^3)$ time and an $n\times n$ dense matrix. scipy took 2-3 s at $n=2000$ and 50 s
  at $n=5000$; $n=20{,}000$ means a 3.2 GB matrix and hours; $10^5$ is infeasible (80 GB).
- No rank order, so the repair window has nothing to work on. Relatives and repeat pairs could
  be forbidden as $+\infty$ cost, but cycles (global) could not.
- Use it as a **test oracle** at $n\le2000$, not in the simulator.

**(b) Sparse / kNN assignment.** Candidate edges are each female's $k$ nearest males in $m$
space, solved with `min_weight_full_bipartite_matching`: $n k$ edges, near-linear memory. A
full matching may fail to exist, which needs a fallback, and the bookkeeping is heavy for what
(e) gives. Not recommended.

**(c) Entropic OT / Sinkhorn** on the kernel $\exp(x_f^\top A x_m)$. This is precisely the
max-entropy model's expected plan. But it is $O(n^2)$ memory and time per iteration (3.2 GB
at 20k, 80 GB at 100k dense), and it yields a doubly stochastic matrix, not a permutation.
Rounding that to a matching is another assignment problem. Not recommended.

**(d) Iterative proportional matching on a grid.** Bin each sex into $B$ quantile cells per
canonical dimension, IPF the Gaussian-copula cell-pair masses to the actual cell counts,
integerize, and pair at random within cell pairs. Cost $O(n+B^{2p})$. Within-cell variance is
lost, so it attenuates like (e), with more machinery and no rank order. Not recommended.

**(e) Canonical serpentine rank copula (recommended).** Approximate step 4 by aligning two
**boustrophedon orders**. Cut canonical dimension 1 into $G=n^{1/p}$ equal-count rank bins,
recurse inside each bin on the next dimension, and sort the last dimension, alternating its
direction from bin to bin. Do the same for $m$, and pair position $t$ with position $t$. Both
sexes have identical bin counts by construction, so like is matched with like. It is a
space-filling-curve sort, and the 2-D case is one `np.lexsort` (E7).
- **Cost:** $O(p\,n\log n)$. Prototype timings, including the canonical setup: 1 ms at
  $n=2000$, 9 ms at 20k, 45 ms at 100k for $p=2$, and 74 ms at 100k for $p=3$ (E2). A
  calibration pass doubles this. Negligible next to meiosis.
- **Bias:** a small attenuation of the finer (later) canonical dimensions. Order them strongest
  first (E4: putting the weak one first moves the loss onto the strong one). For target
  $(0.4,0.9)$, the mean realized value of the 0.4 entry is:

  | $n$ | serpentine | + 1-step calibration | psgs 1-D rank copula at $r=0.4$ (reference) |
  |---|---|---|---|
  | 500 | 0.360 (sd 0.018) | **0.405 (sd 0.027)** | 0.395 (sd 0.036) |
  | 2,000 | 0.377 (0.007) | **0.4015 (0.010)** | 0.399 (0.018) |
  | 20,000 | 0.392 (0.001) | **0.3997 (0.002)** | — |

  The 0.9 entry is within 0.001 of target after calibration at every $n$.
- **Calibration:** after one matching, measure the realized canonical correlations
  $\hat d_j=\frac1n\sum_i a_{ij} b_{\pi(i)j}$, build the mate values with the inflated
  $d_j^{\text{use}}=d_j\cdot d_j/\hat d_j$ (target over realized, capped below 1), redraw $e$, and
  match again. It also corrects non-Gaussian marginals (E6: a
  5-level discrete trait with ties plus a gamma-skewed trait, $n=20{,}000$: uncalibrated
  $0.382$, calibrated $0.3995$; cross terms within 0.002 of 0).
- **Composability:** each position is a proposed pair, and neighbors in the serpentine order are
  neighbors in canonical space, including across bin boundaries, because the direction
  alternates. So `_constrain`'s "swap with one of the next `window` males" keeps its meaning and
  its small distortion. Rounds, demes and pooling are unchanged (§3.1).

**(f) Metropolis swaps on the max-entropy model.** The state is the permutation. Propose
exchanging the males of two random couples, with
$\Delta\log P=(x_{f,i}-x_{f,j})^\top A\,(x_{m,\pi(j)}-x_{m,\pi(i)})$, which costs $O(k^2)$.
This is an **exact sampler of a well-defined model for any marginals**; only the map between
$A$ and $C$ assumes Gaussianity.
- **Mixing (E3, $n=20{,}000$, numba):** from a random start it reaches $(0.39,0.89)$ in 20
  sweeps and $(0.398,0.898)$ in 100, with acceptance about 0.25. That is 0.1-0.3 s; about
  0.5-1.5 s at 100k, extrapolated. **From a serpentine start it is already at stationarity**,
  which confirms that (e) approximates the same coupling.
- **Spread:** the realized $\hat C$ under this model is genuinely random. At $n=500$ it has
  sd 0.036 and mean 0.391 for the 0.4 entry, like the 1-D rank copula's spread.
- **Constraints:** relatives and repeat pairs become hard rejections inside the chain. The
  cycle constraint needs the existing post-pass.
- Worth having later as `engine="mcmc"`, for non-Gaussian traits where "the max-entropy model
  with this affinity" is the scientific claim, and as a validation reference. It is not the
  default.

### 3.1 How (e) composes with psgs's pairing

- **Rounds and partners.**
  - The canonical directions $U,V,D$ are computed once per mating group, from the group, or
    from the population for `standardize="population"`.
  - Each round re-whitens its own participants and draws its own $e$ from the group's stream
    `("mating", g, deme)`, as `match_one_round` now rescales its noise per round.
  - The new function returns `(of, om)` in pair order, a drop-in for `match_one_round`.
- **Mate chains.** Fresh noise per round makes two mates of one individual conditionally
  independent given it. The scalar prediction $r^2$ (`measure.mate_chain_correlation`) becomes
  the matrix $C^\top\Sigma_f^{-1}C$ for two male mates of one female (and
  $C\Sigma_m^{-1}C^\top$ for the female mates of a male). E5 at round 0 vs a second independent
  round:
  - composite: predicted $0.325$ in every entry, realized $0.326$-$0.334$;
  - diagonal: predicted $\operatorname{diag}(0.160,0.161)$, realized $(0.162,0.167)$ with
    off-diagonals within 0.011.
- **Constraints.** `_constrain` is unchanged (see (e)).
- **Demes.** Pairing per mating deme and pooling are unchanged.
  - `standardize="deme"` whitens within each deme, so every deme realizes $C$.
  - `standardize="population"` uses population-level whitening and population-scale noise. The
    within-deme $C$ is then attenuated, by the matrix analog of the formula in the `Assortment`
    docstring. Derive it in the implementation task and test it numerically.
- **Fertility** (`Offspring(fertility=...)`) acts on the pairs afterwards and is untouched.
- **Cross-trait.** `female_on`/`male_on` generalize to two trait lists and a $k_f\times k_m$
  target. Asymmetric $C$ works (E2: a 3-trait asymmetric target is realized within 0.003-0.006
  at 100k, uncalibrated). Composite cross-trait assortment is the rank-1 case
  $C\propto\Sigma_f u v^\top\Sigma_m$.
- **Sources.** Values are read with `ctx.values_of(key)` exactly as `Assortment` reads them, so
  `"trait.component"` sources and the age source being added by task-20261201-233050 plug in
  unchanged.
- **Reproducibility.** A rank-1 target dispatches to the existing `Assortment` code path, so it
  is **bit-identical** to today. New stream consumption happens only when $p\ge2$.

---

## 4. Theory checks psgs could run

The existing `theory.am.am_trajectory` uses the infinitesimal recursion
$V_A^{(t+1)}=\tfrac12\bigl(V_A^{(t)}(1+\rho_g^{(t)})+V_A^{(0)}\bigr)$. Its matrix
generalization, for mating that depends only on phenotypes (Gaussian, no sex differences), is

$$
G_{t+1}=\tfrac12\,(G_t+G_0)+\tfrac14\,(K_t+K_t^\top),\qquad
K_t=\operatorname{Cov}(g_f,g_m)=G_t\,\Sigma_t^{-1}C_t\,\Sigma_t^{-1}G_t,\qquad \Sigma_t=G_t+E .
$$

$G$ is the additive covariance including AM-induced LD, and $G_0$ is the base (genic)
covariance. In one dimension $K=\rho_y h^2 V_A$, which recovers `am_trajectory`.
- **Composite:** $K_t=r\,G_t w w^\top G_t/(w^\top\Sigma_t w)$.
- **Max-entropy:** $C_t$ is re-solved from $\Sigma_t$ each generation.

Checks, each verified in prototype (E5: Gaussian infinitesimal model, two traits with
$h^2=0.5$, no pleiotropy, $N=40{,}000$, 12 generations):

1. **Realized vs target $C$**, per round and pooled, entrywise within Monte Carlo tolerance. Use
   the canonical $\hat d$ as a scalar summary.
2. **Diagonal multi-dimensional AM on uncorrelated, non-pleiotropic traits keeps them
   uncorrelated.** By induction: $G_t$ diagonal ⇒ $\Sigma_t$ diagonal ⇒ max-entropy $C_t$
   diagonal ⇒ $K_t$ diagonal. So each trait follows the **univariate** trajectory at its own
   $\rho_k$.
   - $\rho=(0.4,0.4)$: theory $V_A=0.6445$ at generation 12, simulated $0.641$ and $0.640$;
     the univariate equilibrium is $0.6455$.
   - Simulated $r_g$ is within $\pm0.013$ of 0.
3. **Composite AM on the same two traits creates a genetic correlation.**
   - $w=(1,1)$, $r=0.8$, so $\rho_k=0.4$ at the start. Theory $r_g$ at generations
     1/5/12: $0.091/0.259/0.345$; simulated $0.090/0.263/0.341$.
   - The like-with-like correlation also drifts up as $\Sigma$ becomes non-diagonal
     ($\rho_k=r(1+s)/2$), so $V_A$ overshoots the univariate value ($0.763$ vs $0.6455$).
   - This is the cross-trait AM mechanism by which AM inflates genetic-correlation estimates
     (Border et al. 2022).
4. **Mate-chain matrix**, $C^\top\Sigma_f^{-1}C$ (§3.1), generalizing the existing scalar check.
5. **Affinity round trip:** the solved affinity reproduces $C$ through
   the closed form (§1), and the MCMC engine (f), if built, reproduces it from a random start.
6. **Rank-1 regression:** for rank-1 targets, the joint engine and `Assortment` give identical
   unions under the same seeds.

Finite-locus corrections (`predict_VA_eq_corrected`, the $M_e$ terms) apply per trait as they
do now. The multivariate versions are not derived here.

**Literature to anchor the checks** (verify the citations before using them in writing):
- univariate AM equilibrium: Crow and Felsenstein 1968; Nagylaki 1982; Yengo et al. 2018;
- cross-trait AM and inflated $r_g$: Border et al. 2022, *Science* 378:754;
- genetic correlation under AM: Gianola 1982, *TAG*, to verify;
- multidimensional matching with an affinity matrix: Dupuy and Galichon 2014, *JPE*;
  Bojilov and Galichon 2016, *Economic Theory*, Gaussian closed form; Galichon and Salanié
  2022, *REStud*;
- single-index matching on anthropometric and socioeconomic traits: Chiappori, Oreffice and
  Quintana-Domeque 2012, *JPE*.

---

## 5. Relation to age-matched mating (task-20261201-233050, D-0055 option A)

That task makes birth year (age) a value source and uses the **existing composite**
`Assortment` on it, opt-in.

- **Age alone** (`on="age"`, `r` high) is a rank-1 target. The multi-dimensional engine would
  dispatch it to the same code and give bit-identical results, so nothing it builds is
  superseded.
- **A focal trait and age in one composite index** (`on={"edu": w1, "age": w2}`) hits exactly
  the limits of §2:
  - $\rho_{\text{edu}}+\rho_{\text{age}}\le r\le1$ when the two are uncorrelated;
  - a forced $\operatorname{Corr}(\text{edu}_f,\text{age}_m)=\sqrt{\rho_{\text{edu}}\rho_{\text{age}}}$.

  Under the forward birth-year draw, this cross term can leak into a spurious association
  between offspring trait and birth year, an artificial cohort effect. **This is the case
  multi-dimensional AM supersedes:** `rho={"edu": 0.4, "age": 0.9}` with the max-entropy
  completion.
- **Coexistence.** `Assortment` stays as the composite spec. It is the rank-1 special case, and
  it is also the right model when the hypothesis really is "people sort on one latent index"
  (Chiappori et al.). The joint spec is a superset. Nothing is deprecated. The `Assortment`
  docstring gains a pointer to the joint spec and the §2 formula, and the age source from
  233050 is reused as is.

---

## 6. Recommendation and proposed API

- **Engine:** (e), the canonical serpentine rank copula with one calibration pass, as the
  default. Rank-1 targets dispatch to the current code. (f) MCMC comes later as an option;
  (a) exact assignment serves only as a test oracle.
- **Spec:** a separate class rather than overloading `Assortment.r` with a dict. `on=` already
  takes a dict of *weights*, and a dict of *correlations* next to it invites mistakes. Sketch:

```python
psg.JointAssortment(
    rho={"edu": 0.4, "age": 0.9},      # like-with-like mate correlations, or:
    # C=np.array(...), female_on=["edu", "age"], male_on=["edu", "age"]   # full k_f x k_m target
    completion="max_entropy",          # or "zero" (cross terms 0; feasibility checked)
    hold="correlation",                # re-solve the affinity each generation (like composite's fixed r)
                                       # or "affinity" (fixed preferences; realized rho drifts)
    standardize="population",          # or "deme", as in Assortment
    calibrate=True,
)
```

- **Infeasible target at pairing time:** raise with the largest canonical correlation, or
  shrink it to $1-\varepsilon$ if the user opts in. Report the choice in the diagnostics.
- **Diagnostics** per round and pooled: realized $\hat C$, target $C$, canonical $\hat d$ vs
  $d$, the solved affinity.

**Decisions for the user** (each has a proposed default above):

1. The API shape: a separate `JointAssortment`, or `Assortment(r=dict)`.
2. How to complete unspecified cross terms: max-entropy (proposed), or zero.
3. What to hold fixed across generations: correlations (proposed), or affinity.
4. The scale of the target for non-Gaussian traits: Pearson on standardized values (proposed;
   calibration handles it, E6), or normal scores (a Gaussian-copula parameter).

---

## 7. Implementation task breakdown

**T1 — theory helpers (`theory/am.py`).**
- Add these functions:
  - `composite_cross_cov(Sigma_f, Sigma_m, u, v, r)`;
  - `canonical_correlations(C, Sigma_f, Sigma_m)` and a feasibility check;
  - `maxent_cross_cov(A, Sigma_f, Sigma_m)` and `fit_diagonal_affinity(rho, Sigma_f, Sigma_m)`;
  - `mate_chain_cov(C, Sigma)`;
  - `am_trajectory_multi(G0, E, rule, generations)`, implementing the §4 recursion for the
    composite and max-entropy rules.
- **Accept when:**
  - the trajectory for $k=1$ equals `am_trajectory`;
  - the diagonal rule on diagonal $G_0$ gives per-trait univariate trajectories and zero
    off-diagonals;
  - the composite rule reproduces E5's $r_g$ trajectory;
  - the affinity round trip has error $<10^{-10}$.
- Suggested model: sonnet, medium effort.

**T2 — the joint engine and spec (`mating/`).** Depends on T1.
- Build:
  - `JointAssortment` (§6);
  - a canonical setup with exact noise whitening and orthogonalization;
  - a vectorized serpentine order;
  - one-step calibration;
  - `match_one_round_joint` returning `(of, om)`;
  - dispatch in `Mating.pair`/`pair_group`, with rank-1 targets going to the existing path;
  - the feasibility check and diagnostics.
- **Accept when:**
  - (i) rank-1 targets give bit-identical unions to `Assortment` under the same seeds;
  - (ii) calibrated realized $C$ is within 0.01 of target (mean over seeds) at
    $n\in\{500, 2000, 20000\}$ for the E2 targets: diagonal, correlated traits, asymmetric 3-trait;
  - (iii) it works with `Partners.preset("uk_1970")`, a grid `Structure`, `avoid_relatives=2`
    and `forbid_cycles`: no new constraint failures, and drops are reported;
  - (iv) a round at $n=100{,}000$, $p=2$ takes under 0.2 s;
  - (v) the `standardize="population"` attenuation inside demes matches the derived formula.
- Suggested model: opus, high effort.

**T3 — checks and validation.** Depends on T1 and T2.
- Build:
  - a matrix form of `measure.mate_chain_correlation`;
  - a realized-vs-target-$C$ check in `checks`;
  - a multi-generation validation (two traits, $N=20$-40k, 10-12 generations) against
    `am_trajectory_multi`, covering §4 checks 2 and 3;
  - a scenario with a focal trait plus age once 233050 has landed.
- **Accept when:** results are within Monte Carlo tolerance, as in E5.
- Suggested model: sonnet, high effort.

**T4 (optional, later) — `engine="mcmc"`.**
- A numba Metropolis swap sampler of the max-entropy model, with hard constraints for repeat
  pairs and relatives.
- **Accept when:**
  - it is stationary from a serpentine start;
  - from a random start it converges to the same $\hat C$ within 50 sweeps at $\rho\le0.9$;
  - an $A$-calibrated target is met.

**T5 — documentation.**
- Update `beta_design.md` §8.
- Add the `Assortment` docstring pointer and the §2 formula.
- Write a user-facing "trait plus age" example after T2 and 233050.
- Suggested model: haiku or sonnet, low effort.
