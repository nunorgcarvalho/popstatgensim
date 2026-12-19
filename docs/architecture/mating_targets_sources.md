# UK fertility sources for the mating targets

This note goes with two transcribed sources of published UK fertility aggregates and the target
sets built on them:

- `src/popstatgensim/profiles/data/mating_targets/sources/`: one YAML file per table or group of
  tables, copied as printed (numbers, labels, pages, population, units). Nothing is derived,
  smoothed or imputed. A printed dash or empty cell is `null`.
- `src/popstatgensim/profiles/data/mating_targets/uk_family_census_1946.yaml` and
  `uk_birth_intervals_1941_1971.yaml`: target sets in the `psgs.mating_targets/1` schema. Both
  load through `mating_fit.target_set`. The Family Census set has no fit entries (it is read by
  the `famcensus` check). The interval set has entries since the birth-spacing fit (2026-12-18,
  D-0226/D-0227): the B12 and B23 medians (Table 3), interquartile ranges (Table 4; added by the
  user's decision of the follow-up fit) and shares under 24 months (Table 5) are fit targets, and
  the shares under 12 and 60 months (Table 5) are checks. All are capped at ten years and read
  with the whole-year convention (`birth_interval(...; cap=10, whole_years=true)`, with
  `quantile=0.5`, `iqr=true` or `below=<years>`). The share under 12 months is unreliable under
  that convention (half of every one-calendar-year interval falls under 12 months). The file's
  header gives the table, rows and arithmetic of each entry.
- `tests/profiles/test_mating_targets_sources.py`: loads both sets and every transcription, and
  checks the printed distributions against their printed totals, means and per cent childless.

Only aggregates are recorded. The source PDFs are in `/n/groups/price/nuno/mating_sources/`
and are not copied into the repository.

## The sources

### Ni Bhrolchain (1987): period birth intervals, England and Wales 1941-1970/71

Ni Bhrolchain, M. (1987). Period parity progression ratios and birth intervals in England and
Wales, 1941-1971: a synthetic life table analysis. *Population Studies* 41(1):103-125.

What it measures:

- **Data.** The marriage and maternity histories of a 1% sample of women aged 16-59 at the 1971
  Census of England and Wales. The birth interval tables use 102,547 ever-married women.
- **Method.** Period (synthetic cohort) life tables by calendar year of the event, 1941 to
  1970/71. These are not cohort measures: a year's value combines women of many ages and
  marriage cohorts.
- **Restrictions.** Ever-married women; legitimate births only; histories truncated at the
  woman's 45th birthday. Marriage dates before 1941 are not recorded, so marriage to first
  birth (Bm1, a0) starts in 1951.
- **Intervals.** Medians and interquartile ranges in months, among women who have the next birth
  **within ten years**. The parity progression ratios a0 to a4 are also within ten years.

Transcribed:

| File | Table | Content |
|---|---|---|
| `nibhrolchain1987_table1_parity_progression.yaml` | 1 | Marriage by age 30; a0-a4 by year |
| `nibhrolchain1987_table2_conditional_probabilities.yaml` | 2 | Conditional birth probabilities by order and duration, three periods |
| `nibhrolchain1987_table3_median_intervals.yaml` | 3 | Median age at marriage; median Bm1, B12, B23, B34, B45 by year |
| `nibhrolchain1987_table4_interquartile_ranges.yaml` | 4 | The interquartile ranges of Table 3 |
| `nibhrolchain1987_table5_interval_distributions.yaml` | 5 | Interval distributions (per cent by months) for births 1-4; 1951, 1956, 1961, 1966, 1970/1 |
| `nibhrolchain1987_table7_period_family_size.yaml` | 7 | Period family size distribution (per cent 0, 1, 2, 3, 4+) implied by the PPRs |

Not transcribed: Table 6 (a decomposition of the change in period fertility) and Appendix Table
A1.

Headline values (Table 3, medians in months; Table 1, progression ratios):

| Year | Bm1 | B12 | B23 | B34 | a1 | a2 | a3 |
|---|---|---|---|---|---|---|---|
| 1951 | 19.5 | 34.4 | 34.9 | 36.4 | 0.833 | 0.698 | 0.492 |
| 1956 | 19.0 | 31.2 | 34.5 | 32.8 | 0.857 | 0.758 | 0.495 |
| 1961 | 18.5 | 29.0 | 32.2 | 31.7 | 0.888 | 0.808 | 0.541 |
| 1966 | 17.3 | 27.7 | 34.7 | 37.4 | 0.916 | 0.844 | 0.523 |

In the 1940s the first-to-second median is about 40 months; in 1945 it is 43.1.

### Glass and Grebenik (1954): the Family Census of 1946, Great Britain

Glass, D. V. and Grebenik, E. (1954). *The Trend and Pattern of Fertility in Great Britain: a
report on the Family Census of 1946. Part II: Tables.* Papers of the Royal Commission on
Population, vol. VI. HMSO. The scan used is the Wellcome Collection copy (`b19412964_part1.pdf`).

What it measures:

- **Population.** Married women in Great Britain at the 1946 Family Census, in "Group A". The
  definition of Group A is in Part I, which is not in the scans. It is believed to be women
  married once only, with the marriage unbroken at the census. **This is still to be verified.**
- **Births.** Live births, not surviving children.
- **Tables B.1-B.37.** The distribution of women by number of live-born children (0 to 14, and
  15 and over), with the total, the average and the per cent childless, by year of first
  marriage: 1900-09 together, then each year 1910 to 1945. Each table gives this at exact
  durations of marriage (at marriage, 1 to 20, and 25 years) and at the census date.
- **Tables C.** The same distribution by year of first marriage and age at marriage.
- **Tables D.** The average number of children by age at marriage.

Transcribed:

| File | Tables | Content |
|---|---|---|
| `glassgrebenik1954_tables_B_by_marriage_year.yaml` | B.1-B.37 | Census-date distribution in full; mean and per cent childless at every printed duration |
| `glassgrebenik1954_table_B1_1900_09_full.yaml` | B.1 | 1900-09 marriages: the full distribution at every duration |
| `glassgrebenik1954_tables_C_by_age_at_marriage.yaml` | C.1-C.40 | Marriages 1900-09, 1910-14, 1915-19 and 1920-24 by age at marriage: census-date distribution |
| `glassgrebenik1954_tables_D1_D2_census_date.yaml` | D.1, D.2 | Census-date mean by age at marriage, 1900-09 and 1910 |

Not transcribed:

- C.41-C.80 (marriages 1925-45 by age at marriage);
- D.3-D.36;
- the A tables (counts by social status);
- E-L (by social status);
- the Part 2 PDF, which was not opened. The list of contents in Part 1 places Tables A-L in Part 1.

Headline values (census date; live births per woman; Great Britain; Group A):

| Year of first marriage | Mean | Per cent childless | Women |
|---|---|---|---|
| 1900-09 | 3.52 | 10.3 | 129,223 |
| 1910 | 3.10 | 12.1 | 16,573 |
| 1915 | 2.60 | 14.3 | 21,351 |
| 1920 | 2.56 | 14.3 | 27,894 |
| 1925 | 2.21 | 16.9 | 23,782 |
| 1930 | 2.03 | 17.0 | |
| 1935 | 1.69 | 18.7 | |
| 1940 | 1.05 | 29.8 | |

For 1900-09 the counts by number of children (0, 1, ..., 14, 15+) are 13,323, 18,252, 23,640,
20,193, 15,680, 11,187, 8,418, 6,176, 4,409, 3,138, 2,219, 1,194, 723, 360, 168 and 143. Means by
age at marriage are in Table D.1. For 1900-09 they run from 5.19 (married under 20) to 0.69
(married at 40-45).

## Limits

- **Ever-married only.** Both sources condition on marriage, and the census conditions on a
  first marriage unbroken in 1946 (to be verified). Women who never married are absent (neither
  source gives their share). So the census's childlessness and mean are not those of all women. psgs's `offspring_distribution` counts all women of a cohort.
- **Legitimate births only.** This applies to Ni Bhrolchain's intervals. Births before marriage
  are not counted.
- **Live births, not survivors.** Both sources count live births. Neither gives surviving
  children.
- **Geography.** Glass and Grebenik cover Great Britain. Ni Bhrolchain and the existing
  `uk_1900_1940` set (ONS) cover England and Wales.
- **Marriage cohorts, not birth cohorts.** The census indexes women by year of first marriage
  and age at marriage, not by birth year. Ni Bhrolchain's measures are period measures by
  calendar year.
- **Incomplete fertility.** Marriages from about 1925 onward were still bearing children at the
  1946 census, so their census-date rows are incomplete. The by-duration rows (durations up to
  the census) are comparable across cohorts.
- **Medians, not means.** Ni Bhrolchain gives medians and interquartile ranges in months, among
  women who have the next birth within ten years. psgs's `birth_interval` gives the mean and sd
  in whole years over all births.
- **Scan quality.** The census scans are 88 pixels per inch, with digits about 6 pixels high. The
  check that each row adds to its printed total is therefore the main guard against misreading
  (see Verification).

## How the cohorts line up with a UK Biobank-like run

UK Biobank participants were born about 1937-1970. Their parents were born mostly about 1900-1945
(the `uk_1900_1940` set's mothers' cohorts), and their grandparents about 1870-1915.

- **Glass and Grebenik.** First marriages in 1900-1945 at a typical age of 22-25 are women born
  about 1875-1923. The 1900-1925 marriages are completed or nearly completed families, so they
  belong to the grandparents' generation and the oldest parents. Marriages after 1930 are the
  parents' generation, but are incomplete in 1946.
- **Ni Bhrolchain.** The periods 1941-1970/71 are the years in which UK Biobank participants and
  their siblings were born. The intervals between births are therefore the spacing of the
  participants' sibships, as experienced by their mothers (the parents' generation).

## What was looked for and not found

- Cohorts married before 1900 in the all-status census tables. The A tables (counts by social
  status) have columns for 1889 or earlier and 1890-99, and so do A.104 and A.105 for Group B.
  These were not transcribed.
- Birth interval tables in the census. It gives parity by duration of marriage, which implies
  timing but not intervals.
- Surviving children (neither source).
- Tables by birth cohort of the woman (neither source).
- Never-married women (neither source).
- The definition of Group A (in Part I).

## Which numbers are most usable

1. **Census-date family size, B tables, marriages 1900-1925.** These are complete or nearly
   complete, the samples are large, and the transcription is exact (every row adds up). Shares
   0, 1, 2, 3 and 4+ follow directly from the counts once a conditioning on marriage is
   accepted.
2. **By-duration mean and childlessness, B tables.** These describe timing of births after
   marriage for every cohort 1900-1945, including incomplete ones, at the same durations.
3. **Family size by age at marriage, C tables.** The gradient by age at marriage is steep (D.1:
   5.19 under 20, 2.49 at 27.5-30), and a model with age-dependent union formation should match
   it.
4. **Median intervals B12 and B23, Ni Bhrolchain Table 3, and the distributions in Table 5.**
   This is the only published spacing for these years. Table 5's binned distributions are the
   closest to what a simulator can compare.

**Indicative only, not a target or a transcription.** Bin midpoints of Table 5 put the 1961
mean first-to-second interval at about 2.75-3.05 years, and the second-to-third at about 3.0-3.6
years, among intervals closed within ten years. The yearly model currently gives about 3.6 and
6.5 years (mean over all intervals, no cap). The definitions differ, so this is a rough sense of
scale only.

## Needs a quantity or option

None of the published statistics matches an existing psgs quantity, so none is a target. Each
one would need the following:

| Statistic | Needs |
|---|---|
| Median intervals and interquartile ranges (NB Tables 3, 4) | done: `birth_interval` `quantile=`, `iqr=`, `cap=`, `whole_years=` (B12, B23 medians and interquartile ranges are fit targets) |
| Share of intervals under a length (NB Table 5) | done: `birth_interval` `below=` (component `share_below`) |
| Marriage to first birth (NB Bm1, a0) | `birth_interval` order 0, measured from first mate-pair formation |
| Intervals in months, binned distributions (NB Tables 3-5) | sub-year time resolution, or a stated rounding rule (birth years are integers) |
| Parity progression ratios (NB Table 1) | a parity-progression quantity, optionally within a window |
| Period measures by calendar year (NB) | period (calendar-year) versions of the quantities |
| Family size of married women by marriage year (G&G B) | `offspring_distribution` restricted to ever-mated women (and optionally intact first unions), with cohorts by year of first union |
| Family size by age at marriage (G&G C, D) | `offspring_distribution` by age at first union |
| Mean and childlessness at a duration of marriage (G&G B by duration) | offspring counts at a given duration since first union |
| Tail of the distribution beyond 4+ (G&G) | nothing new: `offspring_distribution` already takes `top`; listed because the restriction to married women above still applies |

## Options for how these numbers could enter a fit

This section only describes options. Choosing among them is for the coordinator and the user.

1. **Add quantity options** (the table above) and enter the statistics as they are, with the
   simulated population restricted the same way. This is the most faithful option, but it needs
   code in `quantities/` and a decision about what "married" means in the model (first mate-pair
   formation, or a co-residing pair).
2. **Convert to all women** outside the model. Combine the census's distribution for married
   women with an external never-married share for the cohort, and enter the result under the
   existing `offspring_distribution`. The existing quantity is then usable, but the conversion
   adds an assumption (the never-married share, and births to never-married women), and the
   result is no longer as printed.
3. **Use as checks, not fit targets** (`use: check`). For example, use the census's
   childlessness among married women as a lower bound on all-women childlessness, or Table 5's
   interval distribution as a check against simulated sibling spacing.
4. **Map generations.** Assign the 1900-1925 marriage cohorts to the grandparents' generation of
   a UK Biobank-like run, and the 1941-1971 periods to the parents' childbearing. This decides
   which `generations` or `cohort` field each entry would carry.
5. **Tolerances.** The census samples are large (thousands to over a hundred thousand women per
   row), so sampling error is negligible. A tolerance would reflect the mismatch in definitions
   rather than noise. Ni Bhrolchain gives standard errors of 0.5-3.4 percentage points for the
   progression ratios.

## Verification

- **Re-reading.** Every transcribed table was re-read against the page images, cell by cell,
  independently of the first read. Ni Bhrolchain rows that the PDF text layer garbles
  (1941-1950, and Table 7) were read from 200-220 dpi page images. The census was read from its
  native 88 ppi images, cropped and enlarged.
- **Census row sums.** Every census-date row of B.1-B.37 and C.1-C.40 adds to its printed total,
  except B.32 (off by 1 on two reads; flagged). One B.4 row first read +4 was corrected on a
  zoomed re-read and now adds up exactly. B.1 at every duration adds up, except durations 13
  (+20) and 14 (+60). There a cell is misread, and the scan does not settle which one; both are
  flagged in the file.
- **Means and childlessness.** The mean recomputed from each distribution (15 and over counted
  as 15) is within 0.006 of the printed average in every row. The per cent childless recomputed
  as 100 times the childless count over the total is within rounding of the printed value. In
  four cells (C.11, C.13, C.18 and C.24) the printed value is 0.05 above the recomputed one,
  which falls between .x45 and .x50, as double rounding would give.
- **Monotone durations.** The mean is non-decreasing, and per cent childless non-increasing,
  with duration in every B table. One value, B.26 at duration 7, is ambiguous between 22.8 and
  22.9 and is noted.
- **Independent cross-check.** The census-date means of C.1-C.9 equal the printed means of Table
  D.1, a separate table.
- **Ni Bhrolchain.** Table 7's rows each add to 100 within rounding (99-101). Table 3 has a
  misprinted duplicate year "1941" in the second row (kept as `1941*`; by its place it is 1942),
  and one cell printed "2i.2" (recorded as 21.2).
- **Tests.** `tests/profiles/test_mating_targets_sources.py` runs the sum, mean and childlessness
  checks above, with the flagged exceptions listed explicitly, and loads both target sets through
  the loader.
