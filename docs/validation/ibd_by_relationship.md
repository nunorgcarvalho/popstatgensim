# Realized relatedness and IBD sharing by relationship type

Validation of the simulator's meiosis and exact IBD record against Hill & Weir (2011), against
the published rates of IBD segment sharing (Williams 2026, HGG Advances, a Ped-sim study; the
bioRxiv preprint 10.1101/2025.07.30.667761), and of its crossover interference option
(`GenomeMap.with_interference`, D-0145). Re-run it with `validation/ibd_by_relationship.py` (see
the end).

**Update 2026-12-11 (task-20261211-025354).** The simulator now has crossover interference as an
option of the map: the gamma-renewal model below, moved from this script into the library
(`genome/transmission.py`), on for the UK-like profiles from version 5 (nu = 4) and off elsewhere.
The rerun is in [Rerun with the library's interference](#rerun-with-the-librarys-interference):
with the option off every Haldane row is identical to the first run (the draws are unchanged), and
with it on the library matches the script-local reference meiosis of the first run (105 comparisons
at nu = 4, largest |z| 2.1) and, at nu = 1, the exact Haldane theory (42 comparisons, largest |z|
2.3). The sections from "Summary" to "Verdict" are the first run's, which had interference only
inside the script.

## Summary

- **The simulator reproduces the exact no-interference (Haldane) theory for every relationship type
  tried.** For 21 types from full siblings to eighth cousins, with 10^4 pairs per type (3 x 10^4
  for 10 to 12 meioses, 10^5 for the eighth cousins), the mean and SD of realized relatedness, the
  expected number of IBD segments at 2, 3, 4 and 7 cM, and the mean segment length all agree with
  theory (358 comparisons in all, none failed at 4 SE; the largest |z| is 1.9 for means, SDs, segment counts and lengths). Hill & Weir's closed forms agree with the exact
  enumeration used here as theory.
- **The simulator has no crossover interference** (documented in `docs/architecture/beta_design.md`).
  Interference as a gamma-renewal chiasma process (shape nu = 4, the value that gives the roughly 10%
  lower SD that the task brief cites from Ped-sim) lowers the SD of realized relatedness by about **10%** for full
  siblings through second cousins (ratios 0.87 to 0.91), by 5 to 9% for third to fifth cousins,
  and leaves the mean unchanged. It raises the chance of sharing at least one segment for distant
  relatives by 2 to 4 percentage points at 9 to 10 degrees, and it lowers the chance of a very long
  (40 cM or more) segment by 7 to 35% relative.
- **Sizing the gap:** for pedImpute's distant class (Hill & Weir spread; degrees 5 and up) the
  missing interference makes the simulated spread of realized sharing about 5 to 11% too wide and the
  detectable-sharing probability 2 to 4 points too low near the detection edge. See "Verdict".

## Design

`Population.from_pedigree` on a `psgs.pedigree/1` spec with `copies: n`: n disjoint families with
independent founders, no traits, no mating model. One family holds the common ancestors and two
descent lines reaching `u` and `v` meioses from them (`u = 0`: a lineal pair), with married-in
founders for the spouses; `half` replaces the ancestor couple by one common ancestor. The pair's
sharing is read from the exact IBD record (`cohort.relatedness.ibd_segments_among`, segments of
every length, merged where contiguous). Genome: `GenomeMap.human_like(2200, 22)`, 22 autosomes,
35.6 Morgans (3,560 cM; the sex-averaged length in Williams 2026 is 3,346 cM), sex-averaged
(no sex-specific maps), the simulator's Haldane meiosis. Realized relatedness is
`R = (total cM of haplotype IBD segments) / (2 L)`, which equals twice the kinship from
IBD1 and IBD2 proportions.

Pairs per type: 10^4 (full siblings through fourth cousins, half types up to half fourth cousins),
3 x 10^4 for the types of 11 and 12 meioses, and 10^5 for the eighth cousins (about 1% share).
Seeds are fixed (`--seed`), one population per chunk of 2,500 families.

## Theory used

All of it is computed in the script, with no simulation.

1. **Mean and SD of R.** R at a locus is half the number of the ancestral haplotypes carried by both
   members. The covariance of R at two loci d Morgans apart follows from an exact enumeration of the
   meioses of the two descent lines (recombination fraction `(1 - exp(-2d))/2`); the genome variance
   integrates it over each chromosome and sums chromosomes (independent assortment). This is
   Hill & Weir's variance of actual relationship for any pair of this kind. Their Box 1 closed forms
   (the functions phi_n) for full siblings, half siblings, grandparent-grandchild, avuncular
   and first cousins agree with it to better than 1e-4 (rows "Hill & Weir closed form" in the
   check output).
2. **Segments.** A pair separated by `m = u + v` meioses shares through `A` ancestral haplotypes
   (`A = 4`, or 2 for half and lineal pairs). Each starts a segment with probability `2^-m` at a
   chromosome start and at rate `m 2^-m` per Morgan elsewhere; a segment ends at rate `m` per
   Morgan or at the chromosome end. This gives the expected number and total length of segments of
   at least `t` cM (no merging of different ancestral haplotypes is possible).

## Results: no interference (the simulator against theory)

### Realized relatedness: mean and SD

| type | pairs | mean R: theory | mean R: simulated | SD R: theory | SD R: simulated (SE) | z |
|---|---:|---:|---:|---:|---:|---:|
| full siblings | 10,000 | 0.50000 | 0.49948 | 0.03859 | 0.03825 (0.00027) | -1.2 |
| half siblings | 10,000 | 0.25000 | 0.24979 | 0.02728 | 0.02695 (0.00019) | -1.8 |
| grandparent-grandchild | 10,000 | 0.25000 | 0.24993 | 0.03535 | 0.03538 (0.00024) | +0.1 |
| avuncular | 10,000 | 0.25000 | 0.24983 | 0.02521 | 0.02528 (0.00018) | +0.4 |
| half avuncular | 10,000 | 0.12500 | 0.12492 | 0.02510 | 0.02502 (0.00018) | -0.5 |
| first cousins | 10,000 | 0.12500 | 0.12506 | 0.02149 | 0.02164 (0.00015) | +1.0 |
| half first cousins | 10,000 | 0.06250 | 0.06259 | 0.01845 | 0.01847 (0.00013) | +0.1 |
| first cousins once removed | 10,000 | 0.06250 | 0.06245 | 0.01670 | 0.01670 (0.00012) | +0.0 |
| half first cousins once removed | 10,000 | 0.03125 | 0.03114 | 0.01274 | 0.01264 (0.00010) | -1.0 |
| second cousins | 10,000 | 0.03125 | 0.03110 | 0.01179 | 0.01167 (0.00009) | -1.4 |
| half second cousins | 10,000 | 0.01562 | 0.01553 | 0.00859 | 0.00847 (0.00007) | -1.7 |
| second cousins once removed | 10,000 | 0.01562 | 0.01562 | 0.00805 | 0.00807 (0.00007) | +0.2 |
| third cousins | 10,000 | 0.00781 | 0.00778 | 0.00543 | 0.00537 (0.00005) | -1.2 |
| third cousins once removed | 10,000 | 0.00391 | 0.00389 | 0.00364 | 0.00361 (0.00004) | -0.9 |
| half third cousins once removed | 10,000 | 0.00195 | 0.00193 | 0.00256 | 0.00252 (0.00003) | -1.1 |
| half fourth cousins once removed | 30,000 | 0.00049 | 0.00049 | 0.00116 | 0.00115 (0.00001) | -0.8 |
| fourth cousins | 10,000 | 0.00195 | 0.00192 | 0.00245 | 0.00241 (0.00003) | -1.3 |
| fourth cousins once removed | 30,000 | 0.00098 | 0.00098 | 0.00165 | 0.00163 (0.00001) | -1.3 |
| half fourth cousins | 10,000 | 0.00098 | 0.00096 | 0.00172 | 0.00169 (0.00003) | -0.9 |
| fifth cousins | 30,000 | 0.00049 | 0.00048 | 0.00111 | 0.00109 (0.00001) | -1.7 |
| eighth cousins | 100,000 | 0.00001 | 0.00001 | 0.00011 | 0.00011 (0.00001) | -0.9 |

Of the 42 comparisons none is beyond 1.8 SE. The simulator's SDs are 0.0386 (full siblings),
0.0273 (half siblings), 0.0215 (first cousins) on this genome; the human full-sibling SD quoted in
the literature (about 3.9% of the mean of 0.5, i.e. 0.039) is for a similar map length.

### Number of segments (simulated, theory in brackets), mean per pair

| type | 2 cM | 3 cM | 4 cM | 7 cM |
|---|---:|---:|---:|---:|
| full siblings | 88.652 (88.700) | 86.476 (86.529) | 84.343 (84.410) | 78.256 (78.347) |
| half siblings | 44.324 (44.350) | 43.247 (43.265) | 42.183 (42.205) | 39.142 (39.173) |
| grandparent-grandchild | 44.327 (44.350) | 43.248 (43.265) | 42.205 (42.205) | 39.169 (39.173) |
| avuncular | 60.007 (60.028) | 57.929 (57.952) | 55.939 (55.947) | 50.353 (50.329) |
| half avuncular | 29.989 (30.014) | 28.954 (28.976) | 27.966 (27.973) | 25.160 (25.165) |
| first cousins | 37.529 (37.534) | 35.873 (35.867) | 34.275 (34.273) | 29.931 (29.899) |
| half first cousins | 18.784 (18.767) | 17.946 (17.934) | 17.134 (17.137) | 14.962 (14.949) |
| first cousins once removed | 22.382 (22.372) | 21.162 (21.163) | 20.017 (20.018) | 16.956 (16.939) |
| half first cousins once removed | 11.149 (11.186) | 10.540 (10.581) | 9.962 (10.009) | 8.449 (8.469) |
| second cousins | 12.854 (12.914) | 12.042 (12.093) | 11.280 (11.324) | 9.241 (9.296) |
| half second cousins | 6.428 (6.457) | 6.022 (6.046) | 5.636 (5.662) | 4.620 (4.648) |
| second cousins once removed | 7.264 (7.284) | 6.736 (6.753) | 6.239 (6.260) | 4.958 (4.986) |
| third cousins | 4.026 (4.038) | 3.699 (3.706) | 3.391 (3.401) | 2.601 (2.628) |
| third cousins once removed | 2.209 (2.209) | 2.006 (2.007) | 1.821 (1.823) | 1.348 (1.367) |
| half third cousins once removed | 1.095 (1.104) | 0.993 (1.003) | 0.899 (0.912) | 0.670 (0.684) |
| half fourth cousins once removed | 0.320 (0.320) | 0.285 (0.285) | 0.255 (0.254) | 0.180 (0.179) |
| fourth cousins | 1.178 (1.195) | 1.064 (1.075) | 0.955 (0.967) | 0.687 (0.703) |
| fourth cousins once removed | 0.637 (0.641) | 0.567 (0.571) | 0.506 (0.508) | 0.360 (0.359) |
| half fourth cousins | 0.587 (0.597) | 0.530 (0.537) | 0.477 (0.483) | 0.342 (0.352) |
| fifth cousins | 0.342 (0.341) | 0.302 (0.301) | 0.264 (0.265) | 0.179 (0.182) |
| eighth cousins | 0.007 (0.007) | 0.006 (0.006) | 0.005 (0.005) | 0.003 (0.003) |

The mean length of segments of at least t cM also agrees with theory for every type with at least
30 segments (for example first cousins 23.63 cM against 23.62 at t = 2; |z| within 1.7 in all 84 rows).

### Probability of sharing at least one segment, percent

| type | any length | 2 cM | 3 cM | 4 cM | 7 cM | 40 cM |
|---|---:|---:|---:|---:|---:|---:|
| full siblings | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| half siblings | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| grandparent-grandchild | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| avuncular | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| half avuncular | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.97 |
| first cousins | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 99.95 |
| half first cousins | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 96.43 |
| first cousins once removed | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 92.97 |
| half first cousins once removed | 100.00 | 99.99 | 99.99 | 99.99 | 99.95 | 73.56 |
| second cousins | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 65.39 |
| half second cousins | 99.80 | 99.67 | 99.53 | 99.35 | 98.43 | 40.56 |
| second cousins once removed | 99.94 | 99.86 | 99.83 | 99.71 | 99.07 | 33.59 |
| third cousins | 98.30 | 97.24 | 96.45 | 95.39 | 91.33 | 13.95 |
| third cousins once removed | 89.83 | 85.44 | 82.95 | 80.49 | 71.92 | 5.49 |
| half third cousins once removed | 68.33 | 62.29 | 59.17 | 55.89 | 46.94 | 2.70 |
| half fourth cousins once removed | 30.15 | 25.33 | 23.13 | 21.11 | 15.68 | 0.37 |
| fourth cousins | 71.36 | 64.53 | 61.12 | 57.68 | 47.19 | 2.04 |
| fourth cousins once removed | 50.46 | 43.43 | 40.21 | 37.10 | 28.70 | 0.70 |
| half fourth cousins | 47.43 | 41.23 | 38.53 | 35.58 | 27.49 | 1.10 |
| fifth cousins | 32.07 | 26.76 | 24.24 | 21.73 | 15.71 | 0.28 |
| eighth cousins | 0.93 | 0.63 | 0.54 | 0.46 | 0.25 | 0.00 |

## Results: against published sharing rates

Williams (2026) simulates 10^5 pairs per type with Ped-sim, with interference and sex-specific
maps on a 3,346 cM genome (and, as a control, with Poisson crossovers on a sex-averaged map).
Percentages; the simulator's genome is 6% longer, which raises sharing slightly for the distant types.

| type | pairs | published (interference, sex-specific maps) | this simulator (Haldane) | SE | z |
|---|---:|---:|---:|---:|---:|
| eighth cousins, any length | 100000 | 0.96 | 0.93 | 0.03 | -1.0 |
| fifth cousins, any length | 30000 | 32.70 | 32.07 | 0.27 | -2.3 |
| second cousins once removed, any length | 10000 | 99.93 | 99.94 | 0.02 | +0.4 |
| half second cousins, any length | 10000 | 99.84 | 99.80 | 0.04 | -0.9 |
| half avuncular, t = 40 | 10000 | 99.92 | 99.97 | 0.02 | +2.9 |
| fourth cousins, t = 7 | 10000 | 48.50 | 47.19 | 0.50 | -2.6 |
| half third cousins once removed, t = 7 | 10000 | 47.90 | 46.94 | 0.50 | -1.9 |
| half first cousins once removed, t = 40 | 10000 | 65.00 | 73.56 | 0.44 | +19.4 |
| third cousins, any length | 10000 | 98.50 | 98.30 | 0.13 | -1.5 |
| fourth cousins once removed, any length | 30000 | 51.30 | 50.46 | 0.29 | -2.9 |
| half fourth cousins, any length | 10000 | 48.40 | 47.43 | 0.50 | -1.9 |
| fourth cousins once removed, t = 3 | 30000 | 40.90 | 40.21 | 0.28 | -2.4 |
| fourth cousins once removed, t = 7 | 30000 | 28.80 | 28.70 | 0.26 | -0.4 |
| half fourth cousins, t = 3 | 10000 | 39.20 | 38.53 | 0.49 | -1.4 |
| half fourth cousins, t = 7 | 10000 | 28.20 | 27.49 | 0.45 | -1.6 |
| second cousins, t = 40 | 10000 | 55.10 | 65.39 | 0.48 | +21.6 |
| first cousins, t = 40 | 10000 | 99.71 | 99.95 | 0.02 | +10.7 |

For the rows with no length minimum, 3 cM or 7 cM, the simulator is within 1.3 percentage points of
the published values (never above them; at most 2.9 SE low), the direction expected from interference being absent. The paper's own
no-interference control is 48.6% for 4C1R against 51.3% with the realistic model; the simulator's
50.5% with Haldane meiosis is 1.9 points above that control, which the 6% longer map is expected to
explain (not run separately). The rows at 40 cM
differ by 10 points (second cousins 65.4% against 55.1%, half first cousins once removed 73.6% against
65.0%; first cousins 99.95% against 99.71%): long segments are where interference matters most
(next section), and the paper's sex-specific maps and shorter genome may also lower them. They are
the only rows with a large difference, and the interference reference reproduces most of it
(second cousins at 40 cM: 57.5% at nu = 4, 55.8% at nu = 8; half first cousins once removed: 69.4%
and 67.8%).

## Results: what the missing interference changes

The reference meiosis is a gamma-renewal chiasma process (Sturt, McPeek and Speed) of shape nu at 2
chiasmata per Morgan, thinned by 1/2 for the gamete, run inside the check script through the same
pedigrees and IBD code (the library is untouched). nu = 1 is Haldane's model and reproduces the exact
theory (all SD rows within 3.2 SE). nu = 4 gives the roughly 10% smaller spread that the task brief cites from Caballero et al.
(2019) for full siblings through second cousins, and, for fourth cousins once removed, +3.3 points
in the chance of sharing (53.7% against 50.5%; +2.4 at nu = 2), against the +2.7 points of Williams
(2026; with sex-specific maps as well). The shape of human interference is not pinned down by this
check; nu = 4 is the headline and nu = 2 and 8 bracket it. I did not retrieve Caballero et al. itself.

### SD of realized relatedness with interference, relative to the simulator (SE in brackets)

| type | nu = 2 | nu = 4 | nu = 8 |
|---|---:|---:|---:|
| full siblings | 0.928 (0.009) | 0.901 (0.009) | 0.864 (0.009) |
| half siblings | 0.926 (0.009) | 0.900 (0.009) | 0.871 (0.009) |
| grandparent-grandchild | 0.921 (0.009) | 0.865 (0.008) | 0.837 (0.008) |
| avuncular | 0.917 (0.009) | 0.908 (0.009) | 0.862 (0.009) |
| half avuncular | 0.923 (0.009) | 0.890 (0.009) | 0.853 (0.009) |
| first cousins | 0.928 (0.009) | 0.898 (0.009) | 0.869 (0.009) |
| half first cousins | 0.922 (0.009) | 0.878 (0.009) | 0.861 (0.009) |
| first cousins once removed | 0.921 (0.009) | 0.889 (0.009) | 0.859 (0.009) |
| half first cousins once removed | 0.926 (0.010) | 0.889 (0.009) | 0.876 (0.009) |
| second cousins | 0.936 (0.010) | 0.898 (0.010) | 0.883 (0.009) |
| half second cousins | 0.939 (0.011) | 0.900 (0.010) | 0.896 (0.010) |
| second cousins once removed | 0.927 (0.011) | 0.894 (0.010) | 0.880 (0.010) |
| third cousins | 0.941 (0.012) | 0.909 (0.012) | 0.901 (0.011) |
| third cousins once removed | 0.948 (0.014) | 0.921 (0.013) | 0.908 (0.013) |
| half third cousins once removed | 0.953 (0.018) | 0.927 (0.016) | 0.906 (0.016) |
| half fourth cousins once removed | 0.949 (0.015) | 0.927 (0.015) | 0.920 (0.014) |
| fourth cousins | 0.950 (0.016) | 0.921 (0.015) | 0.913 (0.015) |
| fourth cousins once removed | 0.956 (0.012) | 0.930 (0.011) | 0.916 (0.011) |
| half fourth cousins | 0.960 (0.022) | 0.919 (0.020) | 0.905 (0.019) |
| fifth cousins | 0.961 (0.016) | 0.948 (0.015) | 0.934 (0.014) |
| eighth cousins | 1.015 (0.066) | 0.980 (0.060) | 0.986 (0.061) |

(nu = 1 gives 1.00 for every type, 0.98 to 1.03; nu = 6 and 12 are in the JSON output.) At nu = 4 the SD is
lower by 9 to 13% for full siblings through second cousins and 5 to 9% for third to fifth cousins
(and by 15% at nu = 12 for the closest); for the eighth cousins the ratio is within noise (6% SE). The mean of R is unaffected, as it must be.

### Chance of sharing, percent, with and without interference

| type | threshold | Haldane (simulator) | nu = 2 | nu = 4 | nu = 8 |
|---|---|---:|---:|---:|---:|
| third cousins once removed | any length | 89.83 | 91.57 | 92.02 | 92.56 |
| third cousins once removed | 3 cM | 82.95 | 85.52 | 86.26 | 86.42 |
| third cousins once removed | 7 cM | 71.92 | 74.43 | 75.61 | 75.41 |
| third cousins once removed | 40 cM | 5.49 | 4.27 | 3.89 | 3.50 |
| fourth cousins once removed | any length | 50.46 | 52.88 | 53.72 | 54.44 |
| fourth cousins once removed | 3 cM | 40.21 | 42.77 | 43.12 | 43.74 |
| fourth cousins once removed | 7 cM | 28.70 | 30.13 | 30.62 | 31.20 |
| fourth cousins once removed | 40 cM | 0.70 | 0.52 | 0.46 | 0.38 |
| fifth cousins | any length | 32.07 | 33.38 | 34.14 | 34.94 |
| fifth cousins | 3 cM | 24.24 | 25.22 | 25.68 | 25.99 |
| fifth cousins | 7 cM | 15.71 | 16.55 | 16.93 | 17.41 |
| fifth cousins | 40 cM | 0.28 | 0.16 | 0.17 | 0.15 |
| eighth cousins | any length | 0.93 | 0.98 | 0.97 | 1.01 |
| eighth cousins | 3 cM | 0.54 | 0.56 | 0.57 | 0.63 |
| eighth cousins | 7 cM | 0.25 | 0.27 | 0.28 | 0.29 |
| eighth cousins | 40 cM | 0.00 | 0.00 | 0.00 | 0.00 |
| second cousins | any length | 100.00 | 100.00 | 100.00 | 100.00 |
| second cousins | 3 cM | 100.00 | 100.00 | 100.00 | 99.99 |
| second cousins | 7 cM | 100.00 | 99.97 | 99.99 | 99.99 |
| second cousins | 40 cM | 65.39 | 59.99 | 57.51 | 55.79 |
| half first cousins once removed | any length | 100.00 | 100.00 | 100.00 | 100.00 |
| half first cousins once removed | 3 cM | 99.99 | 100.00 | 100.00 | 100.00 |
| half first cousins once removed | 7 cM | 99.95 | 99.98 | 99.98 | 99.99 |
| half first cousins once removed | 40 cM | 73.56 | 70.68 | 69.39 | 67.80 |

For distant relatives interference raises the chance of sharing any segment (the crossovers are spread
more evenly, so fewer chromosomes carry no segment) by 2 to 4 points at 9 to 10 degrees, by 2 points at fifth cousins, and by about 0.05 point at eighth
cousins, and lowers the chance of a long segment: at 40 cM, by 4 to 8 points (nu = 4) for second
cousins and half first cousins once removed, and by about 30% relative for third and fourth cousins
once removed.

## Verdict

The simulator's realized relatedness and IBD sharing are correct for what it models. Mean, SD, segment
count and segment length by relationship type match the exact Haldane theory, including Hill & Weir's
variance, and the sharing probabilities are within 1.3 points of Williams (2026) for segments of 7 cM
and shorter minimums, in the direction that missing interference predicts. The missing interference
makes the simulated SD of realized relatedness about 10% too large for close relatives through second
cousins (5 to 9% for third to fifth cousins), the probability that distant (9 to 10 degree) relatives
share any segment 2 to 4 points too low, and the probability of a segment of 40 cM or longer too
high by 4 to 8 points at second cousins and 30% relative at 3C1R-4C1R. For pedImpute's distant class (D-0063) the gap does not matter:
the class uses the Hill & Weir spread as a mixture component whose weights (the prior on pair counts) and
estimator noise are far less certain than a 10% change in the SD, and the simulator's error is in the
wider direction. Per D-0063 the distant class takes its spread from Hill & Weir (2011), a
no-interference formula, so it would carry the same 5 to 11% (this check does not test pedImpute's code). Interference should
not be added for pedImpute's sake. It is worth adding as an off-by-default option for studies that read
long segments (20 cM and above), segment counts at the detection edge, or SD of relatedness at the
close degrees; a follow-up task is filed (see the work log of the task that produced this page).

## Rerun with the library's interference

Rerun on 2026-12-11 with the library's model (`GenomeMap.human_like(2200, 22).with_interference(nu)`,
nu in 1, 2, 4, 8; same types, pairs and seeds; four Slurm jobs, one core, 2.5 to 7.5 minutes and
under 1 GB each, jobs 62574776-62574782): 442 comparisons, none failed.

- **Off** (no `interference_nu`): the mean, SD, segment counts and lengths and sharing
  probabilities of all 21 types are bit for bit those of the first run, and all their theory
  checks pass as before.
- **nu = 1** (Haldane's model drawn by the gamma code): mean and SD of R against the exact theory
  for all 21 types, largest |z| 2.3.
- **nu = 4** against the reference (the first run's script-local meiosis, independent draws,
  `validation/ibd_by_relationship_reference_nu4.json`): the SD of R and the chance of sharing a
  segment of any length, 3, 7 and 40 cM agree for all 21 types (105 comparisons, largest |z| 2.1).
  The two implementations differ only in how the first chiasma is placed (the reference draws
  Erlang(j) with j uniform on 1..nu, the library `U * Gamma(nu + 1)`; the same law for integer nu).

SD of realized relatedness with the library's interference, relative to Haldane's (SE in
brackets; the reference's ratio at nu = 4 and the z of the two SDs):

| type | nu = 2 | nu = 4 | nu = 4, reference | z | nu = 8 |
|---|---:|---:|---:|---:|---:|
| full siblings | 0.927 (0.009) | 0.886 (0.009) | 0.901 | -1.6 | 0.875 (0.009) |
| half siblings | 0.934 (0.009) | 0.887 (0.009) | 0.900 | -1.5 | 0.876 (0.009) |
| grandparent-grandchild | 0.919 (0.009) | 0.853 (0.008) | 0.865 | -1.4 | 0.826 (0.008) |
| avuncular | 0.923 (0.009) | 0.890 (0.009) | 0.908 | -2.0 | 0.880 (0.009) |
| half avuncular | 0.923 (0.009) | 0.872 (0.009) | 0.890 | -2.1 | 0.859 (0.009) |
| first cousins | 0.922 (0.009) | 0.885 (0.009) | 0.898 | -1.4 | 0.869 (0.009) |
| half first cousins | 0.924 (0.010) | 0.889 (0.009) | 0.878 | +1.3 | 0.865 (0.009) |
| first cousins once removed | 0.924 (0.009) | 0.887 (0.009) | 0.889 | -0.2 | 0.868 (0.009) |
| half first cousins once removed | 0.945 (0.010) | 0.900 (0.010) | 0.889 | +1.1 | 0.875 (0.009) |
| second cousins | 0.940 (0.010) | 0.916 (0.010) | 0.898 | +1.8 | 0.875 (0.009) |
| half second cousins | 0.945 (0.011) | 0.916 (0.010) | 0.900 | +1.5 | 0.888 (0.010) |
| second cousins once removed | 0.934 (0.011) | 0.896 (0.010) | 0.894 | +0.2 | 0.884 (0.010) |
| third cousins | 0.944 (0.012) | 0.903 (0.012) | 0.909 | -0.5 | 0.888 (0.011) |
| third cousins once removed | 0.958 (0.014) | 0.911 (0.013) | 0.921 | -0.8 | 0.894 (0.012) |
| half third cousins once removed | 0.975 (0.018) | 0.923 (0.016) | 0.927 | -0.3 | 0.896 (0.016) |
| half fourth cousins once removed | 0.934 (0.015) | 0.936 (0.015) | 0.927 | +0.6 | 0.912 (0.014) |
| fourth cousins | 0.953 (0.016) | 0.923 (0.015) | 0.921 | +0.1 | 0.905 (0.015) |
| fourth cousins once removed | 0.940 (0.012) | 0.937 (0.011) | 0.930 | +0.7 | 0.917 (0.011) |
| half fourth cousins | 0.953 (0.021) | 0.921 (0.020) | 0.919 | +0.1 | 0.900 (0.019) |
| fifth cousins | 0.959 (0.015) | 0.960 (0.015) | 0.948 | +0.8 | 0.910 (0.014) |
| eighth cousins | 0.969 (0.062) | 0.967 (0.060) | 0.980 | -0.3 | 0.957 (0.060) |

At nu = 4 the SD is 8 to 15% lower for full siblings through second cousins and 4 to 10% lower
for third to fifth cousins, as in the first run.

Chance of sharing, percent, Haldane against nu = 4 (library and reference):

| type | threshold | Haldane | nu = 4, library | nu = 4, reference |
|---|---|---:|---:|---:|
| second cousins | 40 cM | 65.39 | 57.60 | 57.51 |
| half first cousins once removed | 40 cM | 73.56 | 69.08 | 69.39 |
| third cousins once removed | any length | 89.83 | 92.75 | 92.02 |
| third cousins once removed | 7 cM | 71.92 | 75.50 | 75.61 |
| third cousins once removed | 40 cM | 5.49 | 3.55 | 3.89 |
| fourth cousins once removed | any length | 50.46 | 54.00 | 53.72 |
| fourth cousins once removed | 3 cM | 40.21 | 43.81 | 43.12 |
| fourth cousins once removed | 7 cM | 28.70 | 31.17 | 30.62 |
| fourth cousins once removed | 40 cM | 0.70 | 0.48 | 0.46 |
| fifth cousins | any length | 32.07 | 34.90 | 34.14 |
| fifth cousins | 7 cM | 15.71 | 17.41 | 16.93 |
| eighth cousins | any length | 0.93 | 1.01 | 0.97 |

Against Williams (2026, interference and sex-specific maps), the library at nu = 4 gives 54.0%
for fourth cousins once removed (published 51.3%; the simulator's map is 6% longer) and 57.6% for
second cousins at 40 cM (published 55.1%; Haldane 65.4%).

## Rerun in keyed mode, the default (2026-12-14)

Keyed crossovers became the simulator's default (D-0158), so the script now runs every pedigree
in keyed mode unless `--crossovers stream` is given. The confirmation run (3,000 families per
type; full siblings, half siblings, avuncular, first cousins, half first cousins, second cousins
and first cousins once removed; Haldane and nu = 1 and 4) gave **132 checks, 0 failed**: the means
and SDs of realized relatedness, the segment counts and lengths and the nu = 1 and nu = 4
comparisons all agree. The earlier stream-mode run (task of 2026-12-08) also passed all its
checks, so the two modes agree on this validation.

## Reproduce

```
source ~/alkes_nuno/.venv_py13/bin/activate
PYTHONPATH=src python validation/ibd_by_relationship.py --size toy             # seconds (keyed; --crossovers stream for the old mode)
PYTHONPATH=src python validation/ibd_by_relationship.py --size full --out DIR  # 1 core, ~12 min
PYTHONPATH=src python validation/ibd_by_relationship.py --size full --types "full siblings,first cousins" \
    --nus 4 --copies 5000                                                        # a subset
```

`--nus` lists the interference shapes of the sweep (0 for none); the sweep runs the library's
model (`GenomeMap.with_interference`) and checks nu = 1 against the exact theory and nu = 4
against the reference aggregates. The full run above was four Slurm jobs
(one core, 16 GB, 6 to 12 minutes each), splitting the types; the script exits non-zero if an `agree`
comparison fails at 4 SE. A later change to meiosis (for example an interference option) should rerun
it: the Haldane comparisons must still pass with interference off, and the nu = 4 rows must still
match the reference (done for the library's model on 2026-12-11, above).
