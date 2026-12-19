# Birth spacing by years since the mother's last birth: population-level fit (PROVISIONAL)

$f(1) = a$ (`fertility_year_after_birth`), $f(\tau) = e^{-b(\tau - 2)}$ for $\tau \ge 2$ (`fertility_decay_after_birth`); $\tau$ = whole calendar years since the mother's last birth. Constant size, 20000 per generation, 8 generations, generic founders, the UK baseline's other inputs; fit seeds [11, 12], readings at seeds [101, 102, 103].

## Fits

### main (fixed: -; status done; cost 6.447299521486992 to 2.172516507069021; 68 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.2345 | 0.3000 |
| fertility_decay_after_birth | 0.0999 | 0.1000 |
| fertility_by_parity.h1 | 0.9194 | 0.7185 |
| fertility_by_parity.h2 | 0.4242 | 0.3607 |
| fertility_by_parity.h3 | 0.3414 | 0.3647 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1829 | 0.1838 (0.0010) | -0.41 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2090 | 0.2058 (0.0008) | -0.07 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2834 | 0.2837 (0.0037) | -0.37 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1731 | 0.1740 (0.0014) | 0.35 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1516 | 0.1528 (0.0014) | 0.49 | fit |
| mother_age_mean | 27.7500 | 0.4 | 26.8888 | 26.8665 (0.0128) | -2.21 | check |
| mother_age_sd | 5.2500 | 0.4 | 4.8207 | 4.7972 (0.0194) | -1.13 | check |
| mate_age_gap | 2.8000 | 0.4 | 2.6069 | 2.6165 (0.0138) | -0.46 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0136 | 0.0136 (0.0016) | -0.08 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.1169 | 2.1077 (0.0051) | -0.82 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1117 | 0.1097 (0.0035) | 0.24 | check |
| B12_median | 2.5198 | 0.25 | 2.4110 | 2.4009 (0.0030) | -0.48 | fit |
| B23_median | 2.7974 | 0.25 | 2.9187 | 2.9231 (0.0357) | 0.50 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3586 | 0.3608 (0.0015) | 0.99 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2751 | 0.2725 (0.0042) | -0.60 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.0943 | 0.0950 (0.0017) | 3.18 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0804 | 0.0789 (0.0020) | 2.26 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8436 | 0.8420 (0.0009) | -0.37 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7685 | 0.7726 (0.0052) | 0.33 | check |

### a0 (fixed: {'fertility_year_after_birth': 0.0}; status done; cost 21.741621038320723 to 2.7832224992189003; 62 simulations)

| input | value | start |
|---|---|---|
| fertility_decay_after_birth | 0.2252 | 0.1000 |
| fertility_by_parity.h1 | 1.2995 | 0.7185 |
| fertility_by_parity.h2 | 0.5526 | 0.3607 |
| fertility_by_parity.h3 | 0.4476 | 0.3647 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1846 | 0.1825 (0.0027) | -0.47 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2063 | 0.2079 (0.0016) | 0.04 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2890 | 0.2874 (0.0040) | -0.19 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1671 | 0.1681 (0.0021) | 0.06 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1530 | 0.1542 (0.0017) | 0.56 | fit |
| mother_age_mean | 27.7500 | 0.4 | 26.6043 | 26.6131 (0.0186) | -2.84 | check |
| mother_age_sd | 5.2500 | 0.4 | 4.5038 | 4.5223 (0.0172) | -1.82 | check |
| mate_age_gap | 2.8000 | 0.4 | 2.5739 | 2.5805 (0.0128) | -0.55 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0116 | 0.0117 (0.0012) | -0.14 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.1275 | 2.1259 (0.0097) | -0.69 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1133 | 0.1139 (0.0033) | 0.35 | check |
| B12_median | 2.5198 | 0.25 | 2.2850 | 2.2840 (0.0096) | -0.94 | fit |
| B23_median | 2.7974 | 0.25 | 2.6680 | 2.6839 (0.0159) | -0.45 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3401 | 0.3404 (0.0034) | 0.31 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2584 | 0.2553 (0.0022) | -1.17 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.0256 | 0.0251 (0.0002) | -0.32 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0363 | 0.0361 (0.0028) | 0.12 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.9038 | 0.9043 (0.0017) | 0.88 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.8308 | 0.8328 (0.0033) | 1.53 | check |

## Identifiability at the main fit (local Jacobian, residuals in tolerance units)

| input | SE (input units; parity: log) | shift per +1 log young-pair boost | seed SD, one seed | seed SD of the fit |
|---|---|---|---|---|
| fertility_year_after_birth | 0.1845 | +0.0113 | 0.0033 | 0.0023 |
| fertility_decay_after_birth | 0.0743 | -0.0335 | 0.0032 | 0.0023 |
| fertility_by_parity.h1 | 0.1509 | -0.0322 | 0.0043 | 0.0030 |
| fertility_by_parity.h2 | 0.2017 | +0.0310 | 0.0291 | 0.0206 |
| fertility_by_parity.h3 | 0.2133 | +0.0781 | 0.0242 | 0.0171 |

Correlations of the estimates: fertility_year_after_birth / fertility_decay_after_birth -0.90; fertility_year_after_birth / fertility_by_parity.h1 -0.79; fertility_year_after_birth / fertility_by_parity.h2 -0.62; fertility_year_after_birth / fertility_by_parity.h3 -0.19; fertility_decay_after_birth / fertility_by_parity.h1 +0.76; fertility_decay_after_birth / fertility_by_parity.h2 +0.66; fertility_decay_after_birth / fertility_by_parity.h3 +0.32; fertility_by_parity.h1 / fertility_by_parity.h2 +0.74; fertility_by_parity.h1 / fertility_by_parity.h3 +0.32; fertility_by_parity.h2 / fertility_by_parity.h3 +0.55

Singular values of the Jacobian: 35.9, 14.5, 9.71, 5.22, 3.23

### Fit surface: cost, parity factors profiled out (first order)

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 36.7 | 22.1 | 11.3 | 6.7 | 4.6 | 7.0 |
| 0.1 | 24.9 | 10.6 | 5.1 | 3.2 | 4.4 | 12.7 |
| 0.2 | 13.0 | 4.2 | 1.9 | 3.6 | 9.6 | 24.8 |
| 0.3 | 7.8 | 2.9 | 3.8 | 9.5 | 18.3 | 42.4 |
| 0.45 | 3.2 | 4.8 | 12.4 | 23.5 | 41.8 | 76.4 |
| 0.6 | 6.0 | 13.5 | 27.1 | 47.9 | 71.0 | 111.9 |

### Fit surface: cost, parity factors held at the main fit

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 44.9 | 26.7 | 13.8 | 8.2 | 6.0 | 9.5 |
| 0.1 | 31.0 | 13.8 | 6.0 | 3.5 | 4.7 | 14.6 |
| 0.2 | 19.0 | 6.2 | 2.4 | 3.7 | 10.6 | 28.7 |
| 0.3 | 12.7 | 5.2 | 4.9 | 10.7 | 20.9 | 50.6 |
| 0.45 | 8.9 | 8.5 | 15.5 | 28.4 | 48.6 | 90.5 |
| 0.6 | 14.7 | 21.7 | 35.5 | 58.4 | 85.6 | 136.9 |

### Interval statistics on the grid (parity held): B12 / B23 median (months); B12 / B23 under 24 months

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 34.5 / 43.1; 0.229 / 0.167 | 32.4 / 40.2; 0.251 / 0.185 | 30.6 / 37.4; 0.276 / 0.207 | 29.3 / 35.2; 0.297 / 0.226 | 28.3 / 32.9; 0.319 / 0.248 | 27.0 / 30.5; 0.353 / 0.280 |
| 0.1 | 33.9 / 42.4; 0.259 / 0.194 | 31.5 / 39.4; 0.288 / 0.214 | 29.8 / 36.7; 0.314 / 0.235 | 28.5 / 33.9; 0.340 / 0.257 | 27.6 / 32.5; 0.360 / 0.275 | 26.2 / 29.6; 0.400 / 0.315 |
| 0.2 | 32.7 / 40.9; 0.294 / 0.215 | 30.8 / 38.0; 0.321 / 0.244 | 28.9 / 35.2; 0.353 / 0.268 | 27.9 / 33.3; 0.374 / 0.288 | 26.7 / 31.2; 0.402 / 0.314 | 25.3 / 29.0; 0.446 / 0.347 |
| 0.3 | 32.1 / 40.3; 0.321 / 0.240 | 29.7 / 37.7; 0.357 / 0.257 | 28.1 / 34.6; 0.385 / 0.290 | 26.9 / 32.1; 0.412 / 0.317 | 26.0 / 30.4; 0.436 / 0.341 | 24.3 / 27.8; 0.487 / 0.388 |
| 0.45 | 30.6 / 38.5; 0.366 / 0.275 | 28.2 / 35.4; 0.403 / 0.305 | 26.7 / 33.0; 0.434 / 0.328 | 25.3 / 31.0; 0.465 / 0.351 | 24.1 / 29.0; 0.496 / 0.382 | 22.5 / 26.5; 0.547 / 0.430 |
| 0.6 | 28.6 / 37.3; 0.413 / 0.305 | 26.5 / 34.4; 0.448 / 0.333 | 24.9 / 31.5; 0.481 / 0.363 | 23.5 / 29.0; 0.512 / 0.399 | 22.2 / 27.3; 0.545 / 0.426 | 20.4 / 25.2; 0.597 / 0.470 |

## Before and after (population level; mean over adults' generations [4, 5, 6]; seed SD in brackets)

| quantity | published | baseline | main | a0 |
|---|---|---|---|---|
| B12 median (months) | 30.2 (27.0-34.4) | 36.5 (0.3) | 28.8 (0.1) | 27.4 (0.1) |
| B12 lower / upper quartile (months) | IQR 25.8 | 25.2 (0.1) / 59.8 (0.3) | 20.2 (0.1) / 46.1 (0.1) | 22.1 (0.0) / 37.4 (0.1) |
| B12 under 12 / 24 / 60 months | 0.032 / 0.331 / 0.860 | 0.027 (0.001) / 0.214 (0.003) / 0.752 (0.002) | 0.095 (0.002) / 0.362 (0.002) / 0.842 (0.000) | 0.026 (0.001) / 0.342 (0.002) / 0.905 (0.001) |
| B23 median (months) | 33.6 (31.0-36.7) | 43.4 (0.5) | 35.1 (0.3) | 32.2 (0.1) |
| B23 lower / upper quartile (months) | IQR 35.2 | 27.8 (0.2) / 68.7 (0.7) | 23.1 (0.1) / 57.1 (0.5) | 23.8 (0.1) / 49.3 (0.5) |
| B23 under 12 / 24 / 60 months | 0.034 / 0.291 / 0.756 | 0.037 (0.002) / 0.170 (0.003) / 0.678 (0.004) | 0.079 (0.001) / 0.273 (0.003) / 0.772 (0.004) | 0.036 (0.002) / 0.256 (0.002) / 0.834 (0.003) |
| B12 / B23 mean, uncapped (years) |  | 4.37 (0.03) / 4.83 (0.04) | 3.32 (0.01) / 3.90 (0.06) | 2.87 (0.00) / 3.40 (0.01) |
| childless | 0.192 | 0.186 (0.002) | 0.185 (0.002) | 0.185 (0.002) |
| 1 / 2 / 3 / 4 / 5+ | 0.207 / 0.291 / 0.167 / 0.143 (4+) | 0.195 (0.002) / 0.291 (0.001) / 0.173 (0.001) / 0.093 (0.001) / 0.062 (0.001) | 0.205 (0.004) / 0.283 (0.006) / 0.174 (0.001) / 0.091 (0.001) / 0.062 (0.001) | 0.207 (0.002) / 0.285 (0.002) / 0.167 (0.001) / 0.090 (0.001) / 0.065 (0.002) |
| mean offspring (variance) |  | 2.01 (0.01) / 2.26 (0.02) | 2.00 (0.00) / 2.29 (0.02) | 2.00 (0.01) / 2.31 (0.04) |
| mother's age at a birth: mean / SD | 27.75 / 5.25 | 27.63 (0.01) / 5.27 (0.00) | 26.88 (0.01) / 4.81 (0.02) | 26.61 (0.05) / 4.51 (0.02) |
| mother's age at first / last birth |  | 24.42 (0.01) / 30.95 (0.02) | 24.39 (0.01) / 29.55 (0.01) | 24.35 (0.02) / 28.85 (0.07) |
| births at 35+ / 40+ |  | 0.118 (0.000) / 0.023 (0.001) | 0.079 (0.001) / 0.012 (0.000) | 0.061 (0.001) / 0.007 (0.000) |
| full-sibling gap: mean / SD / median (years) |  | 6.55 (0.03) / 4.35 (0.02) / 5.67 (0.58) | 5.44 (0.05) / 3.91 (0.05) / 4.00 (0.00) | 5.02 (0.06) / 3.43 (0.03) / 4.00 (0.00) |
| full-sibling gap 0-2 / 3-5 / 6-10 / 11+ |  | 0.198 (0.003) / 0.299 (0.005) / 0.320 (0.001) / 0.183 (0.003) | 0.283 (0.005) / 0.319 (0.002) / 0.280 (0.000) / 0.118 (0.004) | 0.323 (0.008) / 0.324 (0.001) / 0.270 (0.004) / 0.083 (0.002) |
| aunt/uncle to niece/nephew gap: mean / SD |  | 29.09 (0.02) / 9.51 (0.05) | 28.22 (0.06) / 8.27 (0.02) | 27.98 (0.03) / 7.58 (0.08) |
| aunt/uncle gap 0-9 / 10-19 / 20+ |  | 0.014 (0.001) / 0.148 (0.001) / 0.838 (0.002) | 0.009 (0.000) / 0.134 (0.002) / 0.856 (0.002) | 0.006 (0.001) / 0.124 (0.001) / 0.871 (0.001) |

