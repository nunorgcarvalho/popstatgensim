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

### age (fixed: -; status done; cost 3.0003624153357054 to 2.276156217050782; 70 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.2184 | 0.2332 |
| fertility_decay_after_birth | 0.1388 | 0.1397 |
| fertility_by_parity.h1 | 1.1560 | 1.1257 |
| fertility_by_parity.h2 | 0.4980 | 0.4936 |
| fertility_by_parity.h3 | 0.3823 | 0.3749 |
| fertility_by_age.midpoint | 39.3926 | 39.3676 |
| fertility_by_age.scale | 1.8373 | 1.9242 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1844 | 0.1857 (0.0012) | -0.31 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2078 | 0.2114 (0.0020) | 0.22 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2879 | 0.2800 (0.0022) | -0.56 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1679 | 0.1691 (0.0022) | 0.11 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1521 | 0.1537 (0.0038) | 0.54 | fit |
| mother_age_mean | 27.7500 | 0.4 | 27.6944 | 27.6708 (0.0281) | -0.20 | fit |
| mother_age_sd | 5.2500 | 0.4 | 5.2738 | 5.2697 (0.0102) | 0.05 | fit |
| mate_age_gap | 2.8000 | 0.4 | 2.6282 | 2.6519 (0.0175) | -0.37 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0117 | 0.0111 (0.0001) | -0.16 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.1497 | 2.1562 (0.0226) | -0.49 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1102 | 0.1083 (0.0019) | 0.21 | check |
| B12_median | 2.5198 | 0.25 | 2.4194 | 2.4062 (0.0146) | -0.45 | fit |
| B23_median | 2.7974 | 0.25 | 2.9735 | 2.9564 (0.0338) | 0.64 | fit |
| B12_iqr | 2.1479 | 0.25 | 2.1831 | 2.1189 (0.0283) | -0.12 | fit |
| B23_iqr | 2.9302 | 0.25 | 2.9320 | 2.9235 (0.0328) | -0.03 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3529 | 0.3546 (0.0033) | 0.78 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2659 | 0.2673 (0.0051) | -0.77 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.0896 | 0.0884 (0.0007) | 2.85 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0777 | 0.0765 (0.0017) | 2.14 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8402 | 0.8428 (0.0028) | -0.35 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7610 | 0.7621 (0.0032) | 0.12 | check |

### drop (fixed: -; status done; cost 4.88919980422254 to 3.97720203700922; 38 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.2397 | 0.2428 |
| fertility_decay_after_birth | 0.1113 | 0.1160 |
| fertility_by_age.midpoint | 37.5826 | 37.8703 |
| fertility_by_age.scale | 1.8073 | 1.7998 |
| fertility_by_parity.floor | 0.3265 | 0.3178 |
| fertility_by_parity.sharpness | 3.5808 | 3.2572 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1802 | 0.1805 (0.0021) | -0.57 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2204 | 0.2209 (0.0020) | 0.69 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2827 | 0.2823 (0.0036) | -0.45 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1701 | 0.1688 (0.0030) | 0.10 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1468 | 0.1475 (0.0020) | 0.23 | fit |
| mother_age_mean | 27.7500 | 0.4 | 27.3352 | 27.3129 (0.0344) | -1.09 | fit |
| mother_age_sd | 5.2500 | 0.4 | 5.0148 | 5.0176 (0.0222) | -0.58 | fit |
| mate_age_gap | 2.8000 | 0.4 | 2.6138 | 2.6303 (0.0153) | -0.42 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0114 | 0.0118 (0.0004) | -0.14 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.2317 | 2.2310 (0.0017) | 0.01 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1122 | 0.1106 (0.0035) | 0.27 | check |
| B12_median | 2.5198 | 0.25 | 2.4881 | 2.4780 (0.0164) | -0.17 | fit |
| B23_median | 2.7974 | 0.25 | 2.9566 | 3.0025 (0.0309) | 0.82 | fit |
| B12_iqr | 2.1479 | 0.25 | 2.3295 | 2.3366 (0.0257) | 0.75 | fit |
| B23_iqr | 2.9302 | 0.25 | 2.9511 | 2.9298 (0.0094) | -0.00 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3413 | 0.3433 (0.0028) | 0.40 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2702 | 0.2625 (0.0065) | -0.93 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.0904 | 0.0893 (0.0006) | 2.89 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0811 | 0.0756 (0.0040) | 2.09 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8261 | 0.8257 (0.0034) | -0.69 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7606 | 0.7604 (0.0027) | 0.08 | check |

## Fits side by side: each target, out of seed (z in tolerance units; * = fitted in that fit)

| target | value | main | age | drop |
|---|---|---|---|---|
| childless | 0.1919 | 0.1838 (-0.41)* | 0.1857 (-0.31)* | 0.1805 (-0.57)* |
| one_offspring | 0.2071 | 0.2058 (-0.07)* | 0.2114 (0.22)* | 0.2209 (0.69)* |
| two_offspring | 0.2912 | 0.2837 (-0.37)* | 0.2800 (-0.56)* | 0.2823 (-0.45)* |
| three_offspring | 0.1669 | 0.1740 (0.35)* | 0.1691 (0.11)* | 0.1688 (0.10)* |
| four_plus_offspring | 0.1429 | 0.1528 (0.49)* | 0.1537 (0.54)* | 0.1475 (0.23)* |
| mother_age_mean | 27.7500 | 26.8665 (-2.21) | 27.6708 (-0.20)* | 27.3129 (-1.09)* |
| mother_age_sd | 5.2500 | 4.7972 (-1.13) | 5.2697 (0.05)* | 5.0176 (-0.58)* |
| mate_age_gap | 2.8000 | 2.6165 (-0.46) | 2.6519 (-0.37) | 2.6303 (-0.42) |
| multi_mate_mothers | 0.0160 | 0.0136 (-0.08) | 0.0111 (-0.16) | 0.0118 (-0.14) |
| full_siblings_per_child | 2.2300 | 2.1077 (-0.82) | 2.1562 (-0.49) | 2.2310 (0.01) |
| separated_by_15 | 0.1000 | 0.1097 (0.24) | 0.1083 (0.21) | 0.1106 (0.27) |
| B12_median | 2.5198 | 2.4009 (-0.48)* | 2.4062 (-0.45)* | 2.4780 (-0.17)* |
| B23_median | 2.7974 | 2.9231 (0.50)* | 2.9564 (0.64)* | 3.0025 (0.82)* |
| B12_under_24m | 0.3312 | 0.3608 (0.99)* | 0.3546 (0.78)* | 0.3433 (0.40)* |
| B23_under_24m | 0.2905 | 0.2725 (-0.60)* | 0.2673 (-0.77)* | 0.2625 (-0.93)* |
| B12_under_12m | 0.0315 | 0.0950 (3.18) | 0.0884 (2.85) | 0.0893 (2.89) |
| B23_under_12m | 0.0337 | 0.0789 (2.26) | 0.0765 (2.14) | 0.0756 (2.09) |
| B12_under_60m | 0.8603 | 0.8420 (-0.37) | 0.8428 (-0.35) | 0.8257 (-0.69) |
| B23_under_60m | 0.7563 | 0.7726 (0.33) | 0.7621 (0.12) | 0.7604 (0.08) |
| B12_iqr | 2.1479 | - | 2.1189 (-0.12)* | 2.3366 (0.75)* |
| B23_iqr | 2.9302 | - | 2.9235 (-0.03)* | 2.9298 (-0.00)* |
| cost (fitted targets) | | 2.17 | 2.28 | 3.98 |

The shares under 12 months are unreliable under the whole-year reading (half of every one-calendar-year interval falls under 12 months; real intervals are at least about nine months long).

## Identifiability at the fit 'age' (local Jacobian, residuals in tolerance units)

| input | SE (input units; log-scale inputs: log) | shift per +1 log young-pair boost | seed SD, one seed | seed SD of the fit |
|---|---|---|---|---|
| fertility_year_after_birth | 0.0847 | -0.0556 | 0.0102 | 0.0072 |
| fertility_decay_after_birth | 0.0373 | -0.0063 | 0.0006 | 0.0004 |
| fertility_by_parity.h1 | 0.1635 | +0.0233 | 0.0240 | 0.0170 |
| fertility_by_parity.h2 | 0.1180 | +0.0488 | 0.0124 | 0.0088 |
| fertility_by_parity.h3 | 0.2369 | +0.1034 | 0.0427 | 0.0302 |
| fertility_by_age.midpoint | 0.0403 | +0.0168 | 0.0024 | 0.0017 |
| fertility_by_age.scale | 0.3871 | -0.2623 | 0.0350 | 0.0247 |

Correlations of the estimates: fertility_year_after_birth / fertility_decay_after_birth -0.58; fertility_year_after_birth / fertility_by_parity.h1 -0.38; fertility_year_after_birth / fertility_by_parity.h2 -0.29; fertility_year_after_birth / fertility_by_parity.h3 +0.13; fertility_year_after_birth / fertility_by_age.midpoint -0.41; fertility_year_after_birth / fertility_by_age.scale +0.38; fertility_decay_after_birth / fertility_by_parity.h1 +0.03; fertility_decay_after_birth / fertility_by_parity.h2 -0.06; fertility_decay_after_birth / fertility_by_parity.h3 -0.48; fertility_decay_after_birth / fertility_by_age.midpoint +0.64; fertility_decay_after_birth / fertility_by_age.scale -0.65; fertility_by_parity.h1 / fertility_by_parity.h2 +0.53; fertility_by_parity.h1 / fertility_by_parity.h3 +0.41; fertility_by_parity.h1 / fertility_by_age.midpoint +0.31; fertility_by_parity.h1 / fertility_by_age.scale -0.11; fertility_by_parity.h2 / fertility_by_parity.h3 +0.03; fertility_by_parity.h2 / fertility_by_age.midpoint +0.19; fertility_by_parity.h2 / fertility_by_age.scale +0.02; fertility_by_parity.h3 / fertility_by_age.midpoint -0.44; fertility_by_parity.h3 / fertility_by_age.scale +0.09; fertility_by_age.midpoint / fertility_by_age.scale -0.31

Singular values of the Jacobian: 61.6, 35, 15, 11.8, 6.01, 3.96, 2.56

## Identifiability at the fit 'drop' (local Jacobian, residuals in tolerance units)

| input | SE (input units; log-scale inputs: log) | shift per +1 log young-pair boost | seed SD, one seed | seed SD of the fit |
|---|---|---|---|---|
| fertility_year_after_birth | 0.0744 | -0.0567 | 0.0092 | 0.0065 |
| fertility_decay_after_birth | 0.0298 | -0.0169 | 0.0003 | 0.0002 |
| fertility_by_age.midpoint | 0.0382 | +0.0155 | 0.0020 | 0.0014 |
| fertility_by_age.scale | 0.3297 | -0.1770 | 0.0770 | 0.0544 |
| fertility_by_parity.floor | 0.2292 | +0.0982 | 0.0311 | 0.0220 |
| fertility_by_parity.sharpness | 0.2292 | -0.0058 | 0.0400 | 0.0283 |

Correlations of the estimates: fertility_year_after_birth / fertility_decay_after_birth -0.32; fertility_year_after_birth / fertility_by_age.midpoint -0.12; fertility_year_after_birth / fertility_by_age.scale +0.24; fertility_year_after_birth / fertility_by_parity.floor -0.10; fertility_year_after_birth / fertility_by_parity.sharpness -0.11; fertility_decay_after_birth / fertility_by_age.midpoint +0.66; fertility_decay_after_birth / fertility_by_age.scale -0.30; fertility_decay_after_birth / fertility_by_parity.floor +0.10; fertility_decay_after_birth / fertility_by_parity.sharpness +0.31; fertility_by_age.midpoint / fertility_by_age.scale -0.42; fertility_by_age.midpoint / fertility_by_parity.floor -0.07; fertility_by_age.midpoint / fertility_by_parity.sharpness +0.26; fertility_by_age.scale / fertility_by_parity.floor -0.60; fertility_by_age.scale / fertility_by_parity.sharpness -0.76; fertility_by_parity.floor / fertility_by_parity.sharpness +0.73

Singular values of the Jacobian: 60.1, 27.5, 14, 9.12, 5.83, 2.4

### Fit surface: cost, the other inputs profiled out (first order)

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 51.0 | 31.6 | 16.3 | 9.7 | 7.2 | 10.3 |
| 0.1 | 42.8 | 21.4 | 8.9 | 3.7 | 2.6 | 10.9 |
| 0.2 | 32.6 | 15.3 | 5.3 | 1.7 | 3.3 | 15.9 |
| 0.3 | 28.6 | 12.3 | 4.5 | 3.8 | 8.2 | 26.7 |
| 0.45 | 27.6 | 13.6 | 10.6 | 13.4 | 22.0 | 52.5 |
| 0.6 | 27.3 | 21.6 | 20.9 | 30.1 | 44.3 | 80.7 |

### Fit surface: cost, the other inputs held at the fit 'age'

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 95.3 | 53.2 | 25.3 | 13.8 | 14.9 | 39.7 |
| 0.1 | 84.0 | 38.0 | 13.5 | 5.9 | 10.1 | 44.3 |
| 0.2 | 67.4 | 29.6 | 8.0 | 3.1 | 11.9 | 51.6 |
| 0.3 | 63.0 | 25.8 | 7.1 | 5.7 | 16.8 | 66.2 |
| 0.45 | 61.4 | 25.0 | 13.4 | 17.5 | 35.3 | 100.0 |
| 0.6 | 59.9 | 34.5 | 25.6 | 39.0 | 65.6 | 140.5 |

### Interval statistics on the grid (other inputs held): B12 / B23 median (months); B12 / B23 under 24 months

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 36.7 / 46.3; 0.211 / 0.156; IQR 34.8 / 44.0 | 34.0 / 43.5; 0.234 / 0.170; IQR 31.2 / 41.0 | 32.0 / 40.4; 0.256 / 0.192; IQR 27.9 / 38.1 | 30.3 / 37.4; 0.279 / 0.207; IQR 24.2 / 33.8 | 29.1 / 34.8; 0.301 / 0.229; IQR 20.6 / 30.1 | 27.4 / 31.5; 0.342 / 0.265; IQR 15.4 / 24.3 |
| 0.1 | 35.7 / 46.0; 0.241 / 0.174; IQR 35.4 / 44.8 | 33.3 / 42.0; 0.265 / 0.196; IQR 31.5 / 41.1 | 31.2 / 39.1; 0.293 / 0.216; IQR 27.7 / 37.5 | 29.6 / 36.6; 0.317 / 0.234; IQR 24.5 / 34.5 | 28.3 / 33.9; 0.343 / 0.261; IQR 21.1 / 30.5 | 26.5 / 30.5; 0.391 / 0.302; IQR 15.7 / 24.4 |
| 0.2 | 34.6 / 44.2; 0.274 / 0.200; IQR 35.3 / 45.1 | 32.4 / 41.1; 0.299 / 0.221; IQR 31.7 / 41.7 | 30.3 / 38.0; 0.326 / 0.241; IQR 28.3 / 37.7 | 28.8 / 35.3; 0.354 / 0.262; IQR 24.9 / 34.2 | 27.4 / 33.6; 0.384 / 0.279; IQR 21.6 / 30.8 | 25.7 / 29.9; 0.433 / 0.331; IQR 16.8 / 24.7 |
| 0.3 | 34.0 / 43.5; 0.298 / 0.216; IQR 36.3 / 45.2 | 31.7 / 40.2; 0.326 / 0.238; IQR 32.8 / 42.4 | 29.6 / 37.2; 0.356 / 0.264; IQR 29.4 / 38.6 | 27.8 / 34.3; 0.393 / 0.292; IQR 25.5 / 34.5 | 26.7 / 31.7; 0.416 / 0.320; IQR 23.0 / 31.4 | 24.8 / 28.7; 0.471 / 0.368; IQR 18.1 / 25.0 |
| 0.45 | 32.7 / 42.5; 0.338 / 0.250; IQR 37.5 / 46.9 | 29.9 / 38.5; 0.375 / 0.276; IQR 34.1 / 42.1 | 27.9 / 35.1; 0.410 / 0.303; IQR 30.4 / 38.6 | 26.4 / 32.7; 0.439 / 0.332; IQR 26.9 / 35.4 | 25.1 / 30.6; 0.470 / 0.355; IQR 24.1 / 32.1 | 23.1 / 27.0; 0.527 / 0.420; IQR 19.5 / 25.5 |
| 0.6 | 30.7 / 40.1; 0.382 / 0.282; IQR 38.4 / 46.6 | 28.5 / 37.3; 0.413 / 0.302; IQR 35.2 / 43.3 | 26.5 / 33.6; 0.448 / 0.337; IQR 31.2 / 38.9 | 24.7 / 31.0; 0.484 / 0.370; IQR 27.5 / 36.1 | 23.1 / 29.1; 0.521 / 0.397; IQR 24.5 / 32.4 | 21.0 / 25.9; 0.581 / 0.453; IQR 19.8 / 26.5 |

## Before and after (population level; mean over adults' generations [4, 5, 6]; seed SD in brackets)

| quantity | published | baseline | main | age | drop |
|---|---|---|---|---|---|
| B12 median (months) | 30.2 (27.0-34.4) | 36.4 (0.2) | 28.8 (0.1) | 28.8 (0.1) | 29.7 (0.2) |
| B12 lower / upper quartile (months) | IQR 25.8 | 25.2 (0.1) / 59.6 (0.1) | 20.3 (0.1) / 46.1 (0.4) | 20.5 (0.0) / 46.0 (0.4) | 20.7 (0.1) / 48.8 (0.3) |
| B12 / B23 interquartile range (months) | 25.8 / 35.2 | 34.4 (0.1) / 41.2 (0.3) | 25.9 (0.3) / 35.2 (0.3) | 25.4 (0.4) / 34.7 (0.1) | 28.1 (0.2) / 35.5 (0.6) |
| B12 under 12 / 24 / 60 months | 0.032 / 0.331 / 0.860 | 0.028 (0.001) / 0.213 (0.002) / 0.753 (0.001) | 0.094 (0.001) / 0.361 (0.003) / 0.843 (0.003) | 0.089 (0.000) / 0.356 (0.002) / 0.844 (0.003) | 0.090 (0.001) / 0.344 (0.004) / 0.826 (0.003) |
| B23 median (months) | 33.6 (31.0-36.7) | 43.6 (0.3) | 35.4 (0.1) | 35.5 (0.2) | 36.0 (0.1) |
| B23 lower / upper quartile (months) | IQR 35.2 | 27.8 (0.1) / 69.0 (0.3) | 23.2 (0.1) / 58.4 (0.4) | 23.4 (0.1) / 58.1 (0.2) | 23.5 (0.2) / 58.9 (0.4) |
| B23 under 12 / 24 / 60 months | 0.034 / 0.291 / 0.756 | 0.037 (0.001) / 0.170 (0.002) / 0.677 (0.003) | 0.078 (0.004) / 0.270 (0.003) / 0.762 (0.003) | 0.075 (0.000) / 0.266 (0.003) / 0.764 (0.001) | 0.076 (0.004) / 0.263 (0.004) / 0.758 (0.003) |
| B12 / B23 mean, uncapped (years) |  | 4.37 (0.01) / 4.83 (0.02) | 3.32 (0.02) / 3.93 (0.03) | 3.37 (0.02) / 4.02 (0.04) | 3.48 (0.01) / 3.98 (0.02) |
| childless | 0.192 | 0.187 (0.001) | 0.185 (0.002) | 0.187 (0.002) | 0.183 (0.001) |
| 1 / 2 / 3 / 4 / 5+ | 0.207 / 0.291 / 0.167 / 0.143 (4+) | 0.197 (0.002) / 0.291 (0.002) / 0.169 (0.001) / 0.095 (0.001) / 0.061 (0.001) | 0.203 (0.003) / 0.284 (0.004) / 0.174 (0.001) / 0.090 (0.001) / 0.063 (0.002) | 0.207 (0.001) / 0.281 (0.002) / 0.170 (0.004) / 0.089 (0.001) / 0.066 (0.003) | 0.217 (0.001) / 0.282 (0.002) / 0.169 (0.003) / 0.081 (0.002) / 0.068 (0.001) |
| mean offspring (variance) |  | 2.00 (0.00) / 2.24 (0.01) | 2.00 (0.00) / 2.30 (0.03) | 2.00 (0.01) / 2.38 (0.05) | 2.01 (0.01) / 2.52 (0.02) |
| mother's age at a birth: mean / SD | 27.75 / 5.25 | 27.62 (0.04) / 5.27 (0.01) | 26.87 (0.03) / 4.80 (0.03) | 27.68 (0.03) / 5.27 (0.01) | 27.32 (0.04) / 5.02 (0.02) |
| mother's age at first / last birth |  | 24.45 (0.04) / 30.93 (0.06) | 24.38 (0.04) / 29.55 (0.02) | 25.11 (0.02) / 30.42 (0.05) | 24.65 (0.05) / 29.93 (0.04) |
| births at 35+ / 40+ |  | 0.117 (0.002) / 0.023 (0.001) | 0.078 (0.002) / 0.012 (0.000) | 0.127 (0.001) / 0.022 (0.000) | 0.104 (0.002) / 0.012 (0.001) |
| full-sibling gap: mean / SD / median (years) |  | 6.53 (0.00) / 4.34 (0.02) / 6.00 (0.00) | 5.46 (0.06) / 3.92 (0.05) / 4.00 (0.00) | 5.79 (0.02) / 4.20 (0.00) / 5.00 (0.00) | 5.84 (0.01) / 4.12 (0.02) / 5.00 (0.00) |
| full-sibling gap 0-2 / 3-5 / 6-10 / 11+ |  | 0.199 (0.003) / 0.301 (0.003) / 0.318 (0.001) / 0.183 (0.001) | 0.284 (0.002) / 0.316 (0.005) / 0.280 (0.003) / 0.120 (0.005) | 0.271 (0.003) / 0.306 (0.002) / 0.276 (0.000) / 0.148 (0.002) | 0.257 (0.004) / 0.306 (0.005) / 0.292 (0.003) / 0.146 (0.002) |
| aunt/uncle to niece/nephew gap: mean / SD |  | 29.03 (0.10) / 9.49 (0.11) | 28.24 (0.05) / 8.30 (0.03) | 29.01 (0.03) / 8.87 (0.02) | 28.64 (0.05) / 8.75 (0.03) |
| aunt/uncle gap 0-9 / 10-19 / 20+ |  | 0.016 (0.000) / 0.148 (0.002) / 0.836 (0.002) | 0.009 (0.000) / 0.136 (0.003) / 0.855 (0.003) | 0.011 (0.000) / 0.129 (0.002) / 0.860 (0.002) | 0.011 (0.000) / 0.138 (0.002) / 0.851 (0.002) |

The shares under 12 months are unreliable under the whole-year reading: it puts half of every one-calendar-year interval under 12 months, where real intervals are at least about nine months long.

