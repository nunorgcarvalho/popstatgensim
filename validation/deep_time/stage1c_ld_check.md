# Long time scale, stage 1c: is the short-range LD excess the array's choice of sites?

Stage 1c of the long time scale (D-0152), item 5, 2026-12-11. Scripts:
`validation/deep_time/stage1c/` (`seq_ld.py`, `seq_ld.sbatch`, `sim_ld.sbatch`). Jobs imported
popstatgensim from a detached worktree pinned at abe0cbe. Raw JSON:
`/n/scratch/users/n/nur479/deep_time_stage1c/ld/` (prunable). Every number is an aggregate.

## Question

Stage 1b's UK-fitted history gives, on the sites rule `array/1` keeps, an LD Score of 7.2
against the UK Biobank array's 4.32, with about 1.5 times the array's r^2 at the shortest
distances (`stage1b_fit.md`, section 5). Stage 1b put that down to the array's choice of tag
sites, which rule `array/1` does not model (it matches the array's density and allele frequency
spectrum only), without a check. The review (thesisMgr notes, deep-time design review section
10) asked for one comparison against sequence-based LD at matched frequency.

## Method

A sequenced sample: **GoNL release 5.3, the phased haplotype panel** (`06_IL_haplotype_panel`:
499 unrelated Dutch parents, 998 haplotypes phased with their children, about 13x), PASS
biallelic SNVs. Two site sets per chromosome, each through the array table's LD recipe
(`docs/architecture/ukb_like_cohort.md`; as `stage1b/analyze.py ld`: MAF of at least 1%, thinned
at random to at most 166 sites per cM, r^2 minus 1/n_haplotypes by distance bin, mean LD Score
in a 1 cM window, HapMap II GRCh37 map):

- **at array positions**: the GoNL SNVs at the UK Biobank array's positions (86-90% of the
  array's sites are in the panel);
- **rule `array/1`**: every GoNL SNV, then rule `array/1` on the GoNL counts, exactly as the
  simulated founders' sites are chosen (`founders.sites`). Matched in frequency by construction.

Chromosomes 2, 8, 15 and 22, the array table's. The simulated side is stage 1b's UK-fitted
history on chromosome 22 (re-simulated with the same seeds, 5,000 people today; the same recipe
on all 5,000 and on the first 499, GoNL's sample size).

## Results

Mean r^2 by distance (cM); LD Score is the mean over sites. GoNL pooled over the four
chromosomes (pairs weighted); the simulation is chromosome 22.

| | 0-0.002 | 0.005-0.01 | 0.02-0.035 | 0.05-0.075 | 0.1-0.15 | 0.2-0.3 | 0.3-0.5 | 0.5-0.75 | 1-1.5 | LD Score |
|---|---|---|---|---|---|---|---|---|---|---|
| UK Biobank array (table) | 0.082 | 0.070 | 0.050 | 0.028 | 0.014 | 0.0057 | 0.0029 | 0.0014 | 0.0004 | 4.32 |
| GoNL at array positions | 0.083 | 0.072 | 0.052 | 0.030 | 0.015 | 0.0064 | 0.0034 | 0.0017 | 0.0005 | 4.29 |
| GoNL, rule `array/1` | 0.187 | 0.150 | 0.084 | 0.044 | 0.018 | 0.0067 | 0.0034 | 0.0017 | 0.0005 | 7.45 |
| UK-fitted, rule `array/1`, n 5,000 (seeds 1 / 2) | 0.207 / 0.185 | 0.147 / 0.152 | 0.080 / 0.090 | 0.039 / 0.050 | 0.019 / 0.022 | 0.0067 / 0.0075 | 0.0029 / 0.0028 | 0.0010 / 0.0010 | 0.0001 / 0.0001 | 7.20 / 7.38 |
| UK-fitted, rule `array/1`, n 499 (seeds 1 / 2) | 0.199 / 0.184 | 0.151 / 0.150 | 0.081 / 0.088 | 0.037 / 0.051 | 0.019 / 0.021 | 0.0070 / 0.0079 | 0.0034 / 0.0028 | 0.0010 / 0.0009 | 0.0001 / 0.0001 | 7.11 / 7.34 |

GoNL LD Score per chromosome, at array positions / rule `array/1` (sites per cM used): chr2
4.25 / 7.40 (166 / 166), chr8 4.26 / 7.93 (166 / 166), chr15 4.51 / 7.78 (130 / 122), chr22
4.15 / 5.20 (125 / 100).

## Reading

**The excess is the array's choice of sites.** At the array's own positions, the sequenced
sample reproduces the UK Biobank array's LD (within about 10% up to 0.3 cM, 20% beyond) and its
LD Score (4.29 against 4.32): the two populations and samples agree. With rule `array/1` on the
same sequenced haplotypes, the same recipe gives 2.2 times the array's r^2 below 0.002 cM, about 1.5
times at 0.05-0.075 cM, and an LD Score of 7.45, the simulation's level. Beyond 0.2 cM the two
site sets agree. So a correct history read through rule `array/1` should show an LD Score near
7.5, not 4.3, and stage 1b's assumption holds.

**The simulated history's LD is right at 0.002-0.5 cM.** At matched frequency and the same
rule, the UK-fitted history is within about 20% of the sequenced sample from 0.005 to 0.5 cM
(0.1-0.75 cM: 0.019-0.022 / 0.0067-0.0075 / 0.0028-0.0029 / 0.0010 against 0.018 / 0.0067 /
0.0034 / 0.0017), with up to 10% more at the shortest distances.

**Where it departs.** (1) Beyond 0.5 cM the simulation has too little: 0.0010 against 0.0017 at
0.5-0.75 cM, 0.0001 against 0.0005 at 1-1.5 cM. GoNL shows the same long-range LD as UK Biobank,
so stage 1b's reading of it as UK Biobank's own structure (places, ancestry groups) is
incomplete: a sequenced Dutch sample has it too. Population structure or admixture in the real
populations remains the likely cause; a panmictic history does not have it. (2) On chromosome
22 alone, GoNL under the rule reads 5.2 against the simulation's 7.2 at the same density (100
sites per cM). The r^2 at matched distance agrees (within about 15% from 0 to 0.3 cM); the
difference is in how the sites lie on the map. Simulated sites have about 1.4 times as many
neighbors within 0.035 cM per site: their mutations fall uniformly along the base pairs, so they
crowd into regions of low recombination, while real diversity is higher where recombination is
higher (linked selection, recombination-associated mutation), which spreads real sites more
evenly in cM. That makes the LD Score of a simulated chromosome higher than a real one at the
same r^2 profile; how much depends on the chromosome's map (chromosome 22 most). A
mutation-rate map would be needed to remove it; not proposed now.

## Consequences

- Checks built on LD Scores of `array/1` sites should take their target from sequence data
  under the same rule (7.45 over these four chromosomes), not from the array's 4.32. An
  array-like LD Score needs a tag-site preference in a later rule version (`array/2`).
- Nothing here argues against the UK-fitted history; its LD at 0.1-0.5 cM, in the range that
  separates backbones (stage 1b, section 5), agrees with sequence data to within about 20%
  (40% low at 0.5-0.75 cM).
- Limits: one sequenced sample (Dutch, close to British but not British); one simulated
  chromosome (22) with two seeds; perfect phasing in the simulation against family-based phasing
  in GoNL.
