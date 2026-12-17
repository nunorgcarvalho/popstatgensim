# Delivered UK yearly fit beside the rounds model: confirmation, cost and seed spreads

Each column is a model at a scale (1 = the full 20,000-cohort size, 735,294 in the latest generation); entries are means over seeds with the SD over seeds in brackets. Aggregates only.

## Cost (one core; seconds, GB)

| | rounds@0.1 (16 seeds) | rounds@1 (4 seeds) | uk_yearly_capped_provisional_A@0.1 (16 seeds) | uk_yearly_capped_provisional_A@1 (4 seeds) |
|---|---|---|---|---|
| run (s) | 6 (2) | 22 (4) | 166 (7) | 1592 (371) |
| run per generation (s) | 0.8 (0.3) | 2.7 (0.4) | 20.8 (0.9) | 199.0 (46.3) |
| cohort draws (s) | 8 (2) | 87 (19) | 11 (4) | 100 (4) |
| population readings (s) | 44 (13) | 470 (17) | 47 (27) | 453 (27) |
| Family Census readings (s) | 0 (0) | 3 (0) | 4 (0) | 60 (11) |
| total (s) | 59 (16) | 582 (20) | 228 (29) | 2204 (355) |
| peak after the run (GB) | 2.65 (0.64) | 16.24 (9.95) | 2.48 (0.88) | 2.36 (0.05) |
| peak after the cohorts (GB) | 2.67 (0.56) | 16.57 (9.28) | 2.51 (0.82) | 2.46 (0.06) |
| peak after population readings (GB) | 2.81 (0.19) | 21.74 (1.46) | 2.82 (0.40) | 18.60 (0.04) |
| peak (GB) | 2.81 (0.19) | 21.74 (1.46) | 2.82 (0.40) | 18.60 (0.04) |

Mean seconds by stage and generation (generations 1 to the latest):

- rounds@0.1: sizes [74401, 74401, 74401, 55498, 85883, 102226, 78938, 84694, 73529]; mating 0.8, 0.5, 0.5, 0.5, 0.6, 0.6, 0.6, 0.5; tables 0.2, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.1
- rounds@1: sizes [744006, 744006, 744006, 554984, 858829, 1022262, 789377, 846944, 735294]; mating 2.0, 1.0, 0.9, 0.9, 1.2, 1.2, 1.0, 1.1; tables 1.1, 1.2, 0.9, 1.5, 2.1, 1.5, 1.9, 1.4
- uk_yearly_capped_provisional_A@0.1: sizes [74401, 74551, 74360, 55374, 85577, 102107, 78763, 85230, 73814]; mating 20.0, 18.2, 23.8, 10.7, 17.4, 33.1, 17.9, 24.5
- uk_yearly_capped_provisional_A@1: sizes [744006, 744833, 743877, 554466, 858722, 1022645, 789032, 845656, 735659]; mating 196.1, 167.0, 224.0, 100.5, 171.3, 324.9, 172.7, 229.0; tables 0.1, 0.1, 0.1, 0.2, 0.2, 0.5, 0.4, 0.1

## Population level (no cohort draw)

| | rounds@0.1 (16 seeds) | rounds@1 (4 seeds) | uk_yearly_capped_provisional_A@0.1 (16 seeds) | uk_yearly_capped_provisional_A@1 (4 seeds) |
|---|---|---|---|---|
| mean birth year, gen 1 | 1778.52 (0.08) | 1778.53 (0.02) | 1776.62 (0.06) | 1776.70 (0.02) |
| mean birth year, gen 2 | 1808.01 (0.07) | 1808.02 (0.01) | 1806.66 (0.08) | 1806.78 (0.02) |
| mean birth year, gen 3 | 1837.51 (0.05) | 1837.51 (0.02) | 1837.84 (0.13) | 1837.85 (0.03) |
| mean birth year, gen 4 | 1867.01 (0.04) | 1867.01 (0.03) | 1866.56 (0.14) | 1866.60 (0.02) |
| mean birth year, gen 5 | 1896.50 (0.05) | 1896.51 (0.03) | 1895.18 (0.14) | 1895.24 (0.05) |
| mean birth year, gen 6 | 1925.99 (0.05) | 1926.00 (0.02) | 1926.14 (0.15) | 1926.17 (0.03) |
| mean birth year, gen 7 | 1955.50 (0.03) | 1955.50 (0.02) | 1955.49 (0.17) | 1955.54 (0.02) |
| mean birth year, gen 8 | 1985.00 (0.00) | 1985.00 (0.00) | 1986.06 (0.18) | 1986.06 (0.06) |
| birth-year SD, gen 5 | 8.73 (0.03) | 8.82 (0.01) | 6.03 (0.03) | 6.04 (0.01) |
| birth-year SD, gen 6 | 8.75 (0.03) | 8.82 (0.00) | 6.04 (0.03) | 6.04 (0.01) |
| birth-year SD, gen 7 | 8.74 (0.04) | 8.82 (0.00) | 6.05 (0.03) | 6.05 (0.01) |
| birth-year SD, gen 8 | 8.75 (0.04) | 8.82 (0.01) | 6.05 (0.03) | 6.06 (0.02) |
| women of gen 4: childless | 0.171 (0.002) | 0.158 (0.001) | 0.111 (0.001) | 0.111 (0.000) |
| women of gen 4: mean offspring | 2.38 (0.00) | 2.38 (0.00) | 2.38 (0.01) | 2.38 (0.00) |
| women of gen 4: variance | 4.06 (0.05) | 3.86 (0.02) | 2.39 (0.01) | 2.37 (0.01) |
| women of gen 4: 1 offspring | 0.181 (0.002) | 0.185 (0.001) | 0.174 (0.002) | 0.174 (0.001) |
| women of gen 4: 2 | 0.257 (0.002) | 0.268 (0.000) | 0.296 (0.002) | 0.298 (0.001) |
| women of gen 4: 3 | 0.175 (0.002) | 0.178 (0.001) | 0.199 (0.002) | 0.199 (0.000) |
| women of gen 4: 4 | 0.092 (0.001) | 0.091 (0.001) | 0.124 (0.001) | 0.124 (0.001) |
| women of gen 4: 5+ | 0.125 (0.001) | 0.120 (0.000) | 0.096 (0.001) | 0.094 (0.000) |
| women of gen 4: mother's age at a birth | 28.01 (0.01) | 28.01 (0.00) | 27.65 (0.01) | 27.67 (0.00) |
| women of gen 4: age at first birth | 25.71 (0.03) | 25.74 (0.01) | 24.07 (0.02) | 24.10 (0.00) |
| women of gen 4: age at last birth | 30.32 (0.02) | 30.30 (0.00) | 31.22 (0.03) | 31.23 (0.01) |
| women of gen 4: B12 median (years, capped 10) | 2.39 (0.02) | 2.41 (0.00) | 2.84 (0.01) | 2.84 (0.00) |
| women of gen 4: B23 median (years, capped 10) | 1.76 (0.02) | 1.78 (0.00) | 3.50 (0.02) | 3.50 (0.02) |
| women of gen 4: full-sibship span (2+) | 5.78 (0.02) | 5.72 (0.00) | 8.74 (0.03) | 8.71 (0.01) |
| women of gen 5: childless | 0.287 (0.002) | 0.280 (0.000) | 0.353 (0.002) | 0.359 (0.000) |
| women of gen 5: mean offspring | 1.54 (0.00) | 1.54 (0.00) | 1.54 (0.01) | 1.54 (0.00) |
| women of gen 5: variance | 2.06 (0.02) | 2.00 (0.00) | 2.33 (0.02) | 2.37 (0.00) |
| women of gen 5: 1 offspring | 0.244 (0.002) | 0.247 (0.001) | 0.172 (0.002) | 0.167 (0.000) |
| women of gen 5: 2 | 0.256 (0.002) | 0.263 (0.001) | 0.230 (0.002) | 0.227 (0.000) |
| women of gen 5: 3 | 0.128 (0.001) | 0.128 (0.000) | 0.131 (0.001) | 0.130 (0.001) |
| women of gen 5: 4 | 0.049 (0.001) | 0.048 (0.000) | 0.070 (0.002) | 0.071 (0.000) |
| women of gen 5: 5+ | 0.036 (0.001) | 0.034 (0.000) | 0.044 (0.001) | 0.046 (0.000) |
| women of gen 5: mother's age at a birth | 28.01 (0.01) | 28.01 (0.00) | 28.83 (0.02) | 28.84 (0.00) |
| women of gen 5: age at first birth | 26.31 (0.02) | 26.33 (0.00) | 26.20 (0.03) | 26.19 (0.00) |
| women of gen 5: age at last birth | 29.72 (0.02) | 29.70 (0.00) | 32.05 (0.04) | 32.10 (0.00) |
| women of gen 5: B12 median (years, capped 10) | 2.64 (0.02) | 2.64 (0.01) | 2.88 (0.02) | 2.87 (0.00) |
| women of gen 5: B23 median (years, capped 10) | 1.98 (0.03) | 2.00 (0.01) | 3.48 (0.03) | 3.46 (0.01) |
| women of gen 5: full-sibship span (2+) | 5.07 (0.01) | 5.04 (0.00) | 7.78 (0.03) | 7.81 (0.01) |
| women of gen 6: childless | 0.193 (0.001) | 0.183 (0.001) | 0.181 (0.002) | 0.181 (0.001) |
| women of gen 6: mean offspring | 2.15 (0.00) | 2.15 (0.00) | 2.15 (0.01) | 2.15 (0.00) |
| women of gen 6: variance | 3.35 (0.04) | 3.21 (0.01) | 2.51 (0.02) | 2.52 (0.01) |
| women of gen 6: 1 offspring | 0.198 (0.002) | 0.201 (0.001) | 0.171 (0.002) | 0.171 (0.000) |
| women of gen 6: 2 | 0.262 (0.003) | 0.273 (0.001) | 0.279 (0.002) | 0.279 (0.001) |
| women of gen 6: 3 | 0.168 (0.002) | 0.169 (0.000) | 0.180 (0.002) | 0.180 (0.001) |
| women of gen 6: 4 | 0.083 (0.001) | 0.081 (0.000) | 0.109 (0.002) | 0.109 (0.000) |
| women of gen 6: 5+ | 0.095 (0.001) | 0.092 (0.000) | 0.081 (0.001) | 0.081 (0.001) |
| women of gen 6: mother's age at a birth | 28.01 (0.01) | 28.01 (0.00) | 27.66 (0.02) | 27.68 (0.01) |
| women of gen 6: age at first birth | 25.87 (0.02) | 25.89 (0.00) | 24.24 (0.02) | 24.26 (0.00) |
| women of gen 6: age at last birth | 30.17 (0.02) | 30.14 (0.00) | 31.23 (0.02) | 31.26 (0.01) |
| women of gen 6: B12 median (years, capped 10) | 2.45 (0.02) | 2.47 (0.01) | 2.89 (0.02) | 2.89 (0.00) |
| women of gen 6: B23 median (years, capped 10) | 1.82 (0.02) | 1.83 (0.00) | 3.53 (0.03) | 3.54 (0.01) |
| women of gen 6: full-sibship span (2+) | 5.58 (0.01) | 5.53 (0.00) | 8.64 (0.02) | 8.64 (0.01) |
| women of gen 7: childless | 0.251 (0.002) | 0.242 (0.000) | 0.299 (0.001) | 0.302 (0.001) |
| women of gen 7: mean offspring | 1.74 (0.00) | 1.74 (0.00) | 1.74 (0.00) | 1.74 (0.00) |
| women of gen 7: variance | 2.42 (0.03) | 2.33 (0.00) | 2.47 (0.02) | 2.49 (0.01) |
| women of gen 7: 1 offspring | 0.230 (0.001) | 0.233 (0.000) | 0.171 (0.002) | 0.169 (0.001) |
| women of gen 7: 2 | 0.262 (0.002) | 0.271 (0.001) | 0.245 (0.002) | 0.244 (0.001) |
| women of gen 7: 3 | 0.144 (0.002) | 0.144 (0.000) | 0.146 (0.002) | 0.146 (0.001) |
| women of gen 7: 4 | 0.060 (0.001) | 0.059 (0.000) | 0.083 (0.001) | 0.083 (0.000) |
| women of gen 7: 5+ | 0.052 (0.001) | 0.050 (0.000) | 0.056 (0.001) | 0.057 (0.001) |
| women of gen 7: mother's age at a birth | 28.01 (0.01) | 28.01 (0.00) | 28.50 (0.01) | 28.52 (0.01) |
| women of gen 7: age at first birth | 26.17 (0.02) | 26.18 (0.01) | 25.64 (0.02) | 25.65 (0.00) |
| women of gen 7: age at last birth | 29.88 (0.02) | 29.85 (0.01) | 31.88 (0.03) | 31.91 (0.01) |
| women of gen 7: B12 median (years, capped 10) | 2.57 (0.02) | 2.58 (0.01) | 2.87 (0.01) | 2.86 (0.01) |
| women of gen 7: B23 median (years, capped 10) | 1.94 (0.02) | 1.94 (0.00) | 3.49 (0.03) | 3.47 (0.01) |
| women of gen 7: full-sibship span (2+) | 5.24 (0.01) | 5.19 (0.00) | 8.06 (0.03) | 8.07 (0.01) |
| women of gen 6: childless, born in ONS years | 0.194 (0.002) | 0.183 (0.001) | 0.139 (0.003) | 0.139 (0.001) |
| women of gen 7: childless, born in ONS years | 0.251 (0.002) | 0.242 (0.000) | 0.299 (0.001) | 0.301 (0.001) |
| multi-mate mothers, gen 5 | 0.014 (0.000) | 0.015 (0.000) | 0.020 (0.001) | 0.021 (0.000) |
| multi-mate mothers, gen 6 | 0.016 (0.000) | 0.017 (0.000) | 0.024 (0.001) | 0.024 (0.000) |
| multi-mate mothers, gen 7 | 0.015 (0.000) | 0.015 (0.000) | 0.022 (0.001) | 0.023 (0.000) |
| birth intervals 1951-1966: B12 median (years) | 2.54 (0.03) | 2.55 (0.01) | 3.17 (0.03) | 3.17 (0.01) |
| birth intervals 1951-1966: B23 median (years) | 1.87 (0.03) | 1.87 (0.01) | 3.57 (0.03) | 3.58 (0.01) |
| gen 7: full_siblings birth-year gap, mean_abs | 3.91 (0.01) | 3.92 (0.00) | 6.54 (0.02) | 6.54 (0.00) |
| gen 7: full_siblings birth-year gap, sd | 4.93 (0.01) | 4.93 (0.00) | 7.86 (0.02) | 7.85 (0.00) |
| gen 7: half_siblings birth-year gap, mean_abs | 6.95 (0.18) | 6.58 (0.04) | 9.87 (0.10) | 9.90 (0.02) |
| gen 7: half_siblings birth-year gap, sd | 8.68 (0.21) | 8.22 (0.05) | 11.00 (0.09) | 11.03 (0.03) |
| gen 7: avuncular birth-year gap, mean | 29.50 (0.02) | 29.49 (0.01) | 29.34 (0.04) | 29.36 (0.02) |
| gen 7: avuncular birth-year gap, sd | 7.36 (0.03) | 7.33 (0.01) | 8.07 (0.02) | 8.07 (0.00) |
| gen 7: first_cousins birth-year gap, mean_abs | 7.02 (0.05) | 6.99 (0.00) | 6.57 (0.02) | 6.57 (0.01) |
| gen 7: first_cousins birth-year gap, sd | 8.78 (0.06) | 8.75 (0.01) | 8.30 (0.03) | 8.30 (0.01) |
| gen 7: mother_offspring birth-year gap, mean | 28.01 (0.01) | 28.01 (0.00) | 28.28 (0.02) | 28.30 (0.01) |
| gen 7: mother_offspring birth-year gap, sd | 6.05 (0.02) | 5.99 (0.00) | 6.03 (0.02) | 6.03 (0.01) |
| gen 7: father_offspring birth-year gap, mean | 30.99 (0.01) | 30.99 (0.00) | 30.51 (0.02) | 30.53 (0.01) |
| gen 7: father_offspring birth-year gap, sd | 6.07 (0.02) | 6.02 (0.01) | 5.66 (0.02) | 5.66 (0.01) |
| gen 6: full_siblings birth-year gap, mean_abs | 3.91 (0.01) | 3.91 (0.00) | 6.18 (0.02) | 6.18 (0.00) |
| gen 6: full_siblings birth-year gap, sd | 4.92 (0.01) | 4.92 (0.00) | 7.44 (0.03) | 7.44 (0.00) |
| gen 6: half_siblings birth-year gap, mean_abs | 6.87 (0.18) | 6.55 (0.03) | 9.85 (0.11) | 9.79 (0.04) |
| gen 6: half_siblings birth-year gap, sd | 8.61 (0.21) | 8.20 (0.03) | 10.89 (0.12) | 10.86 (0.04) |
| gen 6: avuncular birth-year gap, mean | 29.50 (0.02) | 29.49 (0.02) | 30.78 (0.05) | 30.78 (0.02) |
| gen 6: avuncular birth-year gap, sd | 7.34 (0.02) | 7.32 (0.00) | 8.27 (0.02) | 8.26 (0.00) |
| gen 6: first_cousins birth-year gap, mean_abs | 7.00 (0.04) | 6.99 (0.01) | 6.65 (0.03) | 6.65 (0.01) |
| gen 6: first_cousins birth-year gap, sd | 8.76 (0.05) | 8.74 (0.01) | 8.36 (0.03) | 8.36 (0.01) |
| gen 6: mother_offspring birth-year gap, mean | 28.01 (0.01) | 28.01 (0.00) | 29.62 (0.04) | 29.61 (0.02) |
| gen 6: mother_offspring birth-year gap, sd | 6.03 (0.02) | 5.99 (0.01) | 5.87 (0.02) | 5.88 (0.01) |
| gen 6: father_offspring birth-year gap, mean | 30.99 (0.01) | 30.99 (0.00) | 32.16 (0.05) | 32.15 (0.02) |
| gen 6: father_offspring birth-year gap, sd | 6.05 (0.02) | 6.00 (0.01) | 5.64 (0.02) | 5.64 (0.00) |
| born 1937-1970: FS per person | 2.36 (0.02) | 2.29 (0.00) | 2.13 (0.01) | 2.13 (0.01) |
| born 1937-1970: HS per person | 0.15 (0.01) | 0.15 (0.00) | 0.08 (0.00) | 0.08 (0.00) |
| born 1937-1970: AV per person | 0.82 (0.01) | 0.82 (0.00) | 0.45 (0.02) | 0.46 (0.00) |
| born 1937-1970: deg2 per person | 0.96 (0.01) | 0.97 (0.00) | 0.53 (0.02) | 0.54 (0.00) |
| born 1937-1970: 1C per person | 6.65 (0.06) | 6.59 (0.01) | 8.12 (0.08) | 8.25 (0.02) |
| born 1937-1970: degree-2 gap share 0_9 | 0.137 (0.005) | 0.139 (0.001) | 0.157 (0.006) | 0.153 (0.001) |
| born 1937-1970: degree-2 gap share 10_19 | 0.327 (0.004) | 0.319 (0.001) | 0.555 (0.004) | 0.554 (0.001) |
| born 1937-1970: degree-2 gap share 20p | 0.537 (0.006) | 0.542 (0.001) | 0.288 (0.007) | 0.293 (0.001) |

## Family Census rows by generation (`famcensus.generation_table`; seed means)

| source | generation | women who ever mated (share of women) | mean year of first mate pair | age at first mate pair | ever-mated: mean offspring | ever-mated: childless % | all women: childless % |
|---|---|---|---|---|---|---|---|
| rounds@0.1 | 0 |  |  |  |  |  | 22.0 |
| rounds@0.1 | 1 |  |  |  |  |  | 21.3 |
| rounds@0.1 | 2 |  |  |  |  |  | 29.9 |
| rounds@0.1 | 3 |  |  |  |  |  | 12.6 |
| rounds@0.1 | 4 |  |  |  |  |  | 17.1 |
| rounds@0.1 | 5 |  |  |  |  |  | 28.7 |
| rounds@0.1 | 6 |  |  |  |  |  | 19.3 |
| rounds@0.1 | 7 |  |  |  |  |  | 25.1 |
| rounds@1 | 0 |  |  |  |  |  | 20.5 |
| rounds@1 | 1 |  |  |  |  |  | 20.1 |
| rounds@1 | 2 |  |  |  |  |  | 29.2 |
| rounds@1 | 3 |  |  |  |  |  | 11.0 |
| rounds@1 | 4 |  |  |  |  |  | 15.8 |
| rounds@1 | 5 |  |  |  |  |  | 28.0 |
| rounds@1 | 6 |  |  |  |  |  | 18.3 |
| rounds@1 | 7 |  |  |  |  |  | 24.2 |
| uk_yearly_capped_provisional_A@0.1 | 0 | 0.857 | 1771.1 | 23.8 | 2.34 | 9.4 | 22.3 |
| uk_yearly_capped_provisional_A@0.1 | 1 | 0.862 | 1801.2 | 24.4 | 2.32 | 9.3 | 21.8 |
| uk_yearly_capped_provisional_A@0.1 | 2 | 0.720 | 1833.5 | 26.4 | 2.07 | 13.3 | 37.6 |
| uk_yearly_capped_provisional_A@0.1 | 3 | 0.950 | 1860.9 | 23.5 | 3.25 | 2.8 | 7.7 |
| uk_yearly_capped_provisional_A@0.1 | 4 | 0.952 | 1889.6 | 23.0 | 2.51 | 6.6 | 11.1 |
| uk_yearly_capped_provisional_A@0.1 | 5 | 0.744 | 1921.7 | 25.7 | 2.07 | 13.1 | 35.3 |
| uk_yearly_capped_provisional_A@0.1 | 6 | 0.892 | 1949.9 | 23.7 | 2.41 | 8.2 | 18.1 |
| uk_yearly_capped_provisional_A@0.1 | 7 | 0.790 | 1981.3 | 25.3 | 2.20 | 11.3 | 29.9 |
| uk_yearly_capped_provisional_A@1 | 0 | 0.854 | 1771.2 | 23.9 | 2.34 | 9.3 | 22.5 |
| uk_yearly_capped_provisional_A@1 | 1 | 0.858 | 1801.4 | 24.4 | 2.33 | 9.3 | 22.2 |
| uk_yearly_capped_provisional_A@1 | 2 | 0.714 | 1833.6 | 26.4 | 2.09 | 13.2 | 38.0 |
| uk_yearly_capped_provisional_A@1 | 3 | 0.952 | 1860.9 | 23.4 | 3.25 | 2.8 | 7.4 |
| uk_yearly_capped_provisional_A@1 | 4 | 0.953 | 1889.7 | 23.1 | 2.50 | 6.7 | 11.1 |
| uk_yearly_capped_provisional_A@1 | 5 | 0.737 | 1921.7 | 25.7 | 2.09 | 13.0 | 35.9 |
| uk_yearly_capped_provisional_A@1 | 6 | 0.892 | 1949.9 | 23.7 | 2.41 | 8.2 | 18.1 |
| uk_yearly_capped_provisional_A@1 | 7 | 0.786 | 1981.3 | 25.3 | 2.21 | 11.2 | 30.2 |

## Cohort level: provisional, current ukb_like recruitment, not used for tuning

`ascertainment:ukb_like@5` as released, 4 cohorts per population; rates per 10,000 pairs on pedigree classes; SD over seed means. Recorded only: nothing here is tuned or refitted against UK Biobank (hold of 2026-12-16).

| | rounds@0.1 (16 seeds) | rounds@1 (4 seeds) | uk_yearly_capped_provisional_A@0.1 (16 seeds) | uk_yearly_capped_provisional_A@1 (4 seeds) |
|---|---|---|---|---|
| n | 2405.4 (28.6) | 22911.6 (198.6) | 2417.8 (28.1) | 23715.8 (118.3) |
| yield | 0.0327 (0.0004) | 0.0312 (0.0003) | 0.0329 (0.0004) | 0.0323 (0.0002) |
| PO | 127.4 (17.8) | 126.8 (5.7) | 146.8 (13.9) | 144.0 (2.5) |
| FS | 531.2 (28.1) | 480.7 (9.1) | 398.2 (31.6) | 389.6 (6.4) |
| deg2 | 192.8 (18.0) | 175.7 (7.3) | 246.6 (25.4) | 252.5 (9.0) |
| deg3 | 1213.2 (33.1) | 1153.0 (9.5) | 1132.7 (47.5) | 1151.2 (14.2) |
| related | 3126.7 (51.5) | 2982.9 (29.0) | 3017.7 (84.9) | 3016.6 (13.9) |
| MZ | 3.4 (3.1) | 3.2 (0.3) | 8.3 (3.3) | 8.5 (0.6) |
| deg2_HS | 30.2 (6.7) | 28.3 (3.4) | 12.8 (3.6) | 10.8 (1.1) |
| deg2_AV | 153.9 (11.9) | 146.3 (8.0) | 231.8 (25.7) | 241.5 (8.3) |
| deg3_1C | 1079.1 (27.3) | 1115.0 (12.0) | 1040.1 (42.0) | 1128.2 (13.9) |
| deg2_gap_0_9 | 0.176 (0.033) | 0.154 (0.016) | 0.194 (0.025) | 0.173 (0.004) |
| deg2_gap_10_19 | 0.296 (0.051) | 0.293 (0.005) | 0.443 (0.031) | 0.474 (0.012) |
| deg2_gap_20p | 0.528 (0.051) | 0.552 (0.016) | 0.363 (0.036) | 0.352 (0.009) |
| deg2_gap_mean | 18.8 (0.7) | 19.3 (0.4) | 16.6 (0.7) | 16.7 (0.1) |
| fs_gap_mean | 3.6 (0.1) | 3.6 (0.0) | 5.9 (0.2) | 5.9 (0.1) |
| fs_gap_0_2 | 0.492 (0.021) | 0.494 (0.007) | 0.302 (0.023) | 0.295 (0.002) |
| fs_gap_3_5 | 0.313 (0.021) | 0.316 (0.009) | 0.295 (0.023) | 0.292 (0.007) |
| fs_gap_6_10 | 0.178 (0.014) | 0.170 (0.008) | 0.239 (0.015) | 0.245 (0.003) |
| fs_gap_11p | 0.018 (0.006) | 0.020 (0.002) | 0.163 (0.024) | 0.168 (0.006) |
| birth-year q10 / q50 / q90 | 1941.1 / 1950.4 / 1963.9 | 1941.1 / 1950.4 / 1963.9 | 1940.9 / 1950.3 / 1963.4 | 1941.0 / 1950.0 / 1963.4 |
