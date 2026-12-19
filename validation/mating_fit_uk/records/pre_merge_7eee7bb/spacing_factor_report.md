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

### age (fixed: -; status done; cost 8.030116217261348 to 2.7142864125395025; 102 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.2332 | 0.2345 |
| fertility_decay_after_birth | 0.1397 | 0.0999 |
| fertility_by_parity.h1 | 1.1257 | 0.9194 |
| fertility_by_parity.h2 | 0.4936 | 0.4242 |
| fertility_by_parity.h3 | 0.3749 | 0.3414 |
| fertility_by_age.midpoint | 39.3676 | 35.8260 |
| fertility_by_age.scale | 1.9242 | 2.5000 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1847 | 0.1831 (0.0018) | -0.44 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2135 | 0.2127 (0.0019) | 0.28 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2817 | 0.2833 (0.0018) | -0.40 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1674 | 0.1684 (0.0029) | 0.08 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1526 | 0.1525 (0.0007) | 0.48 | fit |
| mother_age_mean | 27.7500 | 0.4 | 27.6202 | 27.6279 (0.0209) | -0.31 | fit |
| mother_age_sd | 5.2500 | 0.4 | 5.2787 | 5.2891 (0.0150) | 0.10 | fit |
| mate_age_gap | 2.8000 | 0.4 | 2.6377 | 2.6355 (0.0114) | -0.41 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0120 | 0.0119 (0.0008) | -0.14 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.1523 | 2.1602 (0.0050) | -0.47 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1063 | 0.1056 (0.0027) | 0.14 | check |
| B12_median | 2.5198 | 0.25 | 2.4015 | 2.3932 (0.0049) | -0.51 | fit |
| B23_median | 2.7974 | 0.25 | 2.9337 | 2.9564 (0.0345) | 0.64 | fit |
| B12_iqr | 2.1479 | 0.25 | 2.1990 | 2.1550 (0.0189) | 0.03 | fit |
| B23_iqr | 2.9302 | 0.25 | 2.9083 | 2.9158 (0.0391) | -0.06 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3590 | 0.3615 (0.0021) | 1.01 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2697 | 0.2708 (0.0066) | -0.66 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.0923 | 0.0939 (0.0011) | 3.12 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0756 | 0.0809 (0.0051) | 2.36 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8366 | 0.8424 (0.0015) | -0.36 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7636 | 0.7639 (0.0026) | 0.15 | check |

### age_no_u24 (fixed: -; status done; cost 6.934875749944812 to 1.2645404133875537; 74 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.2319 | 0.2345 |
| fertility_decay_after_birth | 0.1373 | 0.0999 |
| fertility_by_parity.h1 | 1.1682 | 0.9194 |
| fertility_by_parity.h2 | 0.4944 | 0.4242 |
| fertility_by_parity.h3 | 0.3756 | 0.3414 |
| fertility_by_age.midpoint | 39.3554 | 35.8260 |
| fertility_by_age.scale | 2.1871 | 2.5000 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1844 | 0.1829 (0.0010) | -0.45 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2091 | 0.2078 (0.0030) | 0.04 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2856 | 0.2868 (0.0026) | -0.22 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1694 | 0.1717 (0.0019) | 0.24 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1515 | 0.1507 (0.0012) | 0.39 | fit |
| mother_age_mean | 27.7500 | 0.4 | 27.6581 | 27.6419 (0.0173) | -0.27 | fit |
| mother_age_sd | 5.2500 | 0.4 | 5.3181 | 5.3108 (0.0110) | 0.15 | fit |
| mate_age_gap | 2.8000 | 0.4 | 2.6387 | 2.6398 (0.0215) | -0.40 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0115 | 0.0118 (0.0006) | -0.14 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.1416 | 2.1387 (0.0114) | -0.61 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1063 | 0.1070 (0.0020) | 0.17 | check |
| B12_median | 2.5198 | 0.25 | 2.3818 | 2.3826 (0.0088) | -0.55 | fit |
| B23_median | 2.7974 | 0.25 | 2.9641 | 2.9698 (0.0337) | 0.69 | fit |
| B12_iqr | 2.1479 | 0.25 | 2.1422 | 2.1449 (0.0135) | -0.01 | fit |
| B23_iqr | 2.9302 | 0.25 | 2.9384 | 2.9582 (0.0483) | 0.11 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3629 | 0.3636 (0.0030) | 1.08 | check |
| B23_under_24m | 0.2905 | 0.03 | 0.2669 | 0.2665 (0.0038) | -0.80 | check |
| B12_under_12m | 0.0315 | 0.02 | 0.0925 | 0.0939 (0.0018) | 3.12 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0751 | 0.0771 (0.0010) | 2.17 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8427 | 0.8438 (0.0020) | -0.33 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7605 | 0.7589 (0.0037) | 0.05 | check |

### age_no_iqr (fixed: -; status done; cost 7.959507998242774 to 3.247860442973156; 74 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.3282 | 0.2345 |
| fertility_decay_after_birth | 0.1150 | 0.0999 |
| fertility_by_parity.h1 | 1.0125 | 0.9194 |
| fertility_by_parity.h2 | 0.4266 | 0.4242 |
| fertility_by_parity.h3 | 0.3452 | 0.3414 |
| fertility_by_age.midpoint | 39.5572 | 35.8260 |
| fertility_by_age.scale | 1.7314 | 2.5000 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1819 | 0.1814 (0.0008) | -0.53 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2121 | 0.2117 (0.0024) | 0.23 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2912 | 0.2896 (0.0028) | -0.08 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1662 | 0.1653 (0.0015) | -0.08 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1486 | 0.1520 (0.0004) | 0.46 | fit |
| mother_age_mean | 27.7500 | 0.4 | 27.6899 | 27.7097 (0.0262) | -0.10 | fit |
| mother_age_sd | 5.2500 | 0.4 | 5.3588 | 5.3555 (0.0237) | 0.26 | fit |
| mate_age_gap | 2.8000 | 0.4 | 2.6395 | 2.6476 (0.0111) | -0.38 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0125 | 0.0131 (0.0007) | -0.10 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.1201 | 2.1480 (0.0045) | -0.55 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1055 | 0.1049 (0.0030) | 0.12 | check |
| B12_median | 2.5198 | 0.25 | 2.4255 | 2.4118 (0.0165) | -0.43 | fit |
| B23_median | 2.7974 | 0.25 | 3.0245 | 3.0573 (0.0295) | 1.04 | fit |
| B12_iqr | 2.1479 | 0.25 | 2.4490 | 2.3862 (0.0150) | 0.95 | check |
| B23_iqr | 2.9302 | 0.25 | 3.1822 | 3.1731 (0.0476) | 0.97 | check |
| B12_under_24m | 0.3312 | 0.03 | 0.3699 | 0.3729 (0.0045) | 1.39 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2800 | 0.2709 (0.0034) | -0.65 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.1114 | 0.1127 (0.0020) | 4.06 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0922 | 0.0868 (0.0011) | 2.66 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8260 | 0.8298 (0.0025) | -0.61 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7442 | 0.7420 (0.0042) | -0.29 | check |

### drop (fixed: -; status done; cost 9.239642134308763 to 4.930380425154427; 52 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.2428 | 0.2332 |
| fertility_decay_after_birth | 0.1160 | 0.1397 |
| fertility_by_age.midpoint | 37.8703 | 39.3676 |
| fertility_by_age.scale | 1.7998 | 1.9242 |
| fertility_by_parity.floor | 0.3178 | 0.3500 |
| fertility_by_parity.sharpness | 3.2572 | 3.0000 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1793 | 0.1780 (0.0032) | -0.69 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2250 | 0.2265 (0.0022) | 0.97 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2795 | 0.2791 (0.0056) | -0.60 | fit |
| three_offspring | 0.1669 | 0.02 | 0.1698 | 0.1701 (0.0022) | 0.16 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1464 | 0.1463 (0.0016) | 0.17 | fit |
| mother_age_mean | 27.7500 | 0.4 | 27.3480 | 27.3741 (0.0355) | -0.94 | fit |
| mother_age_sd | 5.2500 | 0.4 | 5.0636 | 5.0787 (0.0066) | -0.43 | fit |
| mate_age_gap | 2.8000 | 0.4 | 2.6330 | 2.6309 (0.0187) | -0.42 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0128 | 0.0122 (0.0008) | -0.13 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 2.2286 | 2.2266 (0.0102) | -0.02 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1065 | 0.1071 (0.0029) | 0.18 | check |
| B12_median | 2.5198 | 0.25 | 2.4782 | 2.4997 (0.0100) | -0.08 | fit |
| B23_median | 2.7974 | 0.25 | 2.9826 | 2.9687 (0.0216) | 0.69 | fit |
| B12_iqr | 2.1479 | 0.25 | 2.3565 | 2.3723 (0.0111) | 0.90 | fit |
| B23_iqr | 2.9302 | 0.25 | 2.9638 | 2.9559 (0.0420) | 0.10 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3440 | 0.3403 (0.0016) | 0.30 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2665 | 0.2700 (0.0048) | -0.68 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.0906 | 0.0912 (0.0017) | 2.98 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0778 | 0.0802 (0.0032) | 2.32 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8236 | 0.8235 (0.0020) | -0.74 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7581 | 0.7603 (0.0045) | 0.08 | check |

### rise_fall (fixed: -; status done; cost 23.438527362568607 to 14.36955595956423; 64 simulations)

| input | value | start |
|---|---|---|
| fertility_year_after_birth | 0.1922 | 0.2332 |
| fertility_decay_after_birth | 0.1311 | 0.1397 |
| fertility_by_age.midpoint | 40.2326 | 39.3676 |
| fertility_by_age.scale | 3.3922 | 1.9242 |
| fertility_by_parity.rise | 2.0979 | 2.5000 |
| fertility_by_parity.fall | 1.3810 | 1.7000 |

| target | value | tolerance | fitted | out of seed (SD) | z | use |
|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.02 | 0.1749 | 0.1758 (0.0027) | -0.80 | fit |
| one_offspring | 0.2071 | 0.02 | 0.2199 | 0.2189 (0.0014) | 0.59 | fit |
| two_offspring | 0.2912 | 0.02 | 0.2391 | 0.2358 (0.0032) | -2.77 | fit |
| three_offspring | 0.1669 | 0.02 | 0.2107 | 0.2151 (0.0011) | 2.41 | fit |
| four_plus_offspring | 0.1429 | 0.02 | 0.1555 | 0.1544 (0.0018) | 0.57 | fit |
| mother_age_mean | 27.7500 | 0.4 | 27.6482 | 27.6480 (0.0201) | -0.26 | fit |
| mother_age_sd | 5.2500 | 0.4 | 5.4921 | 5.4994 (0.0109) | 0.62 | fit |
| mate_age_gap | 2.8000 | 0.4 | 2.6570 | 2.6499 (0.0208) | -0.38 | check |
| multi_mate_mothers | 0.0160 | 0.03 | 0.0116 | 0.0125 (0.0002) | -0.12 | check |
| full_siblings_per_child | 2.2300 | 0.15 | 1.9724 | 1.9715 (0.0034) | -1.72 | check |
| separated_by_15 | 0.1000 | 0.04 | 0.1074 | 0.1069 (0.0028) | 0.17 | check |
| B12_median | 2.5198 | 0.25 | 2.4575 | 2.4673 (0.0087) | -0.21 | fit |
| B23_median | 2.7974 | 0.25 | 2.8568 | 2.8705 (0.0188) | 0.29 | fit |
| B12_iqr | 2.1479 | 0.25 | 2.2186 | 2.2291 (0.0229) | 0.32 | fit |
| B23_iqr | 2.9302 | 0.25 | 2.8120 | 2.7976 (0.0398) | -0.53 | fit |
| B12_under_24m | 0.3312 | 0.03 | 0.3399 | 0.3365 (0.0019) | 0.18 | fit |
| B23_under_24m | 0.2905 | 0.03 | 0.2735 | 0.2724 (0.0035) | -0.60 | fit |
| B12_under_12m | 0.0315 | 0.02 | 0.0811 | 0.0792 (0.0016) | 2.39 | check |
| B23_under_12m | 0.0337 | 0.02 | 0.0699 | 0.0698 (0.0012) | 1.81 | check |
| B12_under_60m | 0.8603 | 0.05 | 0.8338 | 0.8308 (0.0015) | -0.59 | check |
| B23_under_60m | 0.7563 | 0.05 | 0.7734 | 0.7742 (0.0034) | 0.36 | check |

## Fits side by side: each target, out of seed (z in tolerance units; * = fitted in that fit)

| target | value | main | a0 | age | age_no_u24 | age_no_iqr | drop | rise_fall |
|---|---|---|---|---|---|---|---|---|
| childless | 0.1919 | 0.1838 (-0.41)* | 0.1825 (-0.47)* | 0.1831 (-0.44)* | 0.1829 (-0.45)* | 0.1814 (-0.53)* | 0.1780 (-0.69)* | 0.1758 (-0.80)* |
| one_offspring | 0.2071 | 0.2058 (-0.07)* | 0.2079 (0.04)* | 0.2127 (0.28)* | 0.2078 (0.04)* | 0.2117 (0.23)* | 0.2265 (0.97)* | 0.2189 (0.59)* |
| two_offspring | 0.2912 | 0.2837 (-0.37)* | 0.2874 (-0.19)* | 0.2833 (-0.40)* | 0.2868 (-0.22)* | 0.2896 (-0.08)* | 0.2791 (-0.60)* | 0.2358 (-2.77)* |
| three_offspring | 0.1669 | 0.1740 (0.35)* | 0.1681 (0.06)* | 0.1684 (0.08)* | 0.1717 (0.24)* | 0.1653 (-0.08)* | 0.1701 (0.16)* | 0.2151 (2.41)* |
| four_plus_offspring | 0.1429 | 0.1528 (0.49)* | 0.1542 (0.56)* | 0.1525 (0.48)* | 0.1507 (0.39)* | 0.1520 (0.46)* | 0.1463 (0.17)* | 0.1544 (0.57)* |
| mother_age_mean | 27.7500 | 26.8665 (-2.21) | 26.6131 (-2.84) | 27.6279 (-0.31)* | 27.6419 (-0.27)* | 27.7097 (-0.10)* | 27.3741 (-0.94)* | 27.6480 (-0.26)* |
| mother_age_sd | 5.2500 | 4.7972 (-1.13) | 4.5223 (-1.82) | 5.2891 (0.10)* | 5.3108 (0.15)* | 5.3555 (0.26)* | 5.0787 (-0.43)* | 5.4994 (0.62)* |
| mate_age_gap | 2.8000 | 2.6165 (-0.46) | 2.5805 (-0.55) | 2.6355 (-0.41) | 2.6398 (-0.40) | 2.6476 (-0.38) | 2.6309 (-0.42) | 2.6499 (-0.38) |
| multi_mate_mothers | 0.0160 | 0.0136 (-0.08) | 0.0117 (-0.14) | 0.0119 (-0.14) | 0.0118 (-0.14) | 0.0131 (-0.10) | 0.0122 (-0.13) | 0.0125 (-0.12) |
| full_siblings_per_child | 2.2300 | 2.1077 (-0.82) | 2.1259 (-0.69) | 2.1602 (-0.47) | 2.1387 (-0.61) | 2.1480 (-0.55) | 2.2266 (-0.02) | 1.9715 (-1.72) |
| separated_by_15 | 0.1000 | 0.1097 (0.24) | 0.1139 (0.35) | 0.1056 (0.14) | 0.1070 (0.17) | 0.1049 (0.12) | 0.1071 (0.18) | 0.1069 (0.17) |
| B12_median | 2.5198 | 2.4009 (-0.48)* | 2.2840 (-0.94)* | 2.3932 (-0.51)* | 2.3826 (-0.55)* | 2.4118 (-0.43)* | 2.4997 (-0.08)* | 2.4673 (-0.21)* |
| B23_median | 2.7974 | 2.9231 (0.50)* | 2.6839 (-0.45)* | 2.9564 (0.64)* | 2.9698 (0.69)* | 3.0573 (1.04)* | 2.9687 (0.69)* | 2.8705 (0.29)* |
| B12_under_24m | 0.3312 | 0.3608 (0.99)* | 0.3404 (0.31)* | 0.3615 (1.01)* | 0.3636 (1.08) | 0.3729 (1.39)* | 0.3403 (0.30)* | 0.3365 (0.18)* |
| B23_under_24m | 0.2905 | 0.2725 (-0.60)* | 0.2553 (-1.17)* | 0.2708 (-0.66)* | 0.2665 (-0.80) | 0.2709 (-0.65)* | 0.2700 (-0.68)* | 0.2724 (-0.60)* |
| B12_under_12m | 0.0315 | 0.0950 (3.18) | 0.0251 (-0.32) | 0.0939 (3.12) | 0.0939 (3.12) | 0.1127 (4.06) | 0.0912 (2.98) | 0.0792 (2.39) |
| B23_under_12m | 0.0337 | 0.0789 (2.26) | 0.0361 (0.12) | 0.0809 (2.36) | 0.0771 (2.17) | 0.0868 (2.66) | 0.0802 (2.32) | 0.0698 (1.81) |
| B12_under_60m | 0.8603 | 0.8420 (-0.37) | 0.9043 (0.88) | 0.8424 (-0.36) | 0.8438 (-0.33) | 0.8298 (-0.61) | 0.8235 (-0.74) | 0.8308 (-0.59) |
| B23_under_60m | 0.7563 | 0.7726 (0.33) | 0.8328 (1.53) | 0.7639 (0.15) | 0.7589 (0.05) | 0.7420 (-0.29) | 0.7603 (0.08) | 0.7742 (0.36) |
| B12_iqr | 2.1479 | - | - | 2.1550 (0.03)* | 2.1449 (-0.01)* | 2.3862 (0.95) | 2.3723 (0.90)* | 2.2291 (0.32)* |
| B23_iqr | 2.9302 | - | - | 2.9158 (-0.06)* | 2.9582 (0.11)* | 3.1731 (0.97) | 2.9559 (0.10)* | 2.7976 (-0.53)* |
| cost (fitted targets) | | 2.17 | 2.78 | 2.71 | 1.26 | 3.25 | 4.93 | 14.37 |

The shares under 12 months are unreliable under the whole-year reading (half of every one-calendar-year interval falls under 12 months; real intervals are at least about nine months long).

## Identifiability at the fit 'age' (local Jacobian, residuals in tolerance units)

| input | SE (input units; log-scale inputs: log) | shift per +1 log young-pair boost | seed SD, one seed | seed SD of the fit |
|---|---|---|---|---|
| fertility_year_after_birth | 0.0944 | -0.0342 | 0.0159 | 0.0113 |
| fertility_decay_after_birth | 0.0321 | -0.0254 | 0.0017 | 0.0012 |
| fertility_by_parity.h1 | 0.1518 | -0.0224 | 0.0135 | 0.0095 |
| fertility_by_parity.h2 | 0.2456 | +0.0757 | 0.0154 | 0.0109 |
| fertility_by_parity.h3 | 0.2731 | +0.1174 | 0.0442 | 0.0313 |
| fertility_by_age.midpoint | 0.0394 | +0.0001 | 0.0060 | 0.0042 |
| fertility_by_age.scale | 0.7148 | -0.1744 | 0.0155 | 0.0110 |

Correlations of the estimates: fertility_year_after_birth / fertility_decay_after_birth +0.06; fertility_year_after_birth / fertility_by_parity.h1 -0.55; fertility_year_after_birth / fertility_by_parity.h2 -0.54; fertility_year_after_birth / fertility_by_parity.h3 +0.20; fertility_year_after_birth / fertility_by_age.midpoint +0.24; fertility_year_after_birth / fertility_by_age.scale +0.56; fertility_decay_after_birth / fertility_by_parity.h1 -0.31; fertility_decay_after_birth / fertility_by_parity.h2 -0.40; fertility_decay_after_birth / fertility_by_parity.h3 -0.12; fertility_decay_after_birth / fertility_by_age.midpoint +0.67; fertility_decay_after_birth / fertility_by_age.scale +0.46; fertility_by_parity.h1 / fertility_by_parity.h2 +0.84; fertility_by_parity.h1 / fertility_by_parity.h3 +0.07; fertility_by_parity.h1 / fertility_by_age.midpoint -0.31; fertility_by_parity.h1 / fertility_by_age.scale -0.79; fertility_by_parity.h2 / fertility_by_parity.h3 -0.01; fertility_by_parity.h2 / fertility_by_age.midpoint -0.31; fertility_by_parity.h2 / fertility_by_age.scale -0.80; fertility_by_parity.h3 / fertility_by_age.midpoint -0.45; fertility_by_parity.h3 / fertility_by_age.scale +0.08; fertility_by_age.midpoint / fertility_by_age.scale +0.36

Singular values of the Jacobian: 64.1, 26.8, 15.1, 12.8, 6.66, 3.64, 1.32

## Identifiability at the fit 'drop' (local Jacobian, residuals in tolerance units)

| input | SE (input units; log-scale inputs: log) | shift per +1 log young-pair boost | seed SD, one seed | seed SD of the fit |
|---|---|---|---|---|
| fertility_year_after_birth | 0.0864 | -0.0328 | 0.0048 | 0.0034 |
| fertility_decay_after_birth | 0.0597 | +0.0172 | 0.0179 | 0.0126 |
| fertility_by_age.midpoint | 0.0408 | +0.0202 | 0.0086 | 0.0061 |
| fertility_by_age.scale | 0.5161 | -0.1889 | 0.1343 | 0.0950 |
| fertility_by_parity.floor | 0.2477 | +0.2337 | 0.0377 | 0.0266 |
| fertility_by_parity.sharpness | 0.5652 | +0.2101 | 0.1188 | 0.0840 |

Correlations of the estimates: fertility_year_after_birth / fertility_decay_after_birth +0.21; fertility_year_after_birth / fertility_by_age.midpoint +0.15; fertility_year_after_birth / fertility_by_age.scale -0.46; fertility_year_after_birth / fertility_by_parity.floor +0.42; fertility_year_after_birth / fertility_by_parity.sharpness +0.38; fertility_decay_after_birth / fertility_by_age.midpoint +0.64; fertility_decay_after_birth / fertility_by_age.scale -0.79; fertility_decay_after_birth / fertility_by_parity.floor +0.69; fertility_decay_after_birth / fertility_by_parity.sharpness +0.71; fertility_by_age.midpoint / fertility_by_age.scale -0.54; fertility_by_age.midpoint / fertility_by_parity.floor +0.11; fertility_by_age.midpoint / fertility_by_parity.sharpness +0.18; fertility_by_age.scale / fertility_by_parity.floor -0.72; fertility_by_age.scale / fertility_by_parity.sharpness -0.55; fertility_by_parity.floor / fertility_by_parity.sharpness +0.80

Singular values of the Jacobian: 59.6, 28.6, 13, 8.44, 2.77, 1.4

## Identifiability at the fit 'rise_fall' (local Jacobian, residuals in tolerance units)

| input | SE (input units; log-scale inputs: log) | shift per +1 log young-pair boost | seed SD, one seed | seed SD of the fit |
|---|---|---|---|---|
| fertility_year_after_birth | 0.0704 | -0.0488 | 0.0060 | 0.0043 |
| fertility_decay_after_birth | 0.0303 | -0.0129 | 0.0066 | 0.0046 |
| fertility_by_age.midpoint | 0.0512 | +0.0326 | 0.0082 | 0.0058 |
| fertility_by_age.scale | 0.2973 | +0.0208 | 0.0462 | 0.0326 |
| fertility_by_parity.rise | 0.1577 | -0.0111 | 0.0076 | 0.0054 |
| fertility_by_parity.fall | 0.0669 | -0.0238 | 0.0123 | 0.0087 |

Correlations of the estimates: fertility_year_after_birth / fertility_decay_after_birth -0.24; fertility_year_after_birth / fertility_by_age.midpoint +0.15; fertility_year_after_birth / fertility_by_age.scale +0.03; fertility_year_after_birth / fertility_by_parity.rise -0.04; fertility_year_after_birth / fertility_by_parity.fall +0.16; fertility_decay_after_birth / fertility_by_age.midpoint +0.69; fertility_decay_after_birth / fertility_by_age.scale -0.40; fertility_decay_after_birth / fertility_by_parity.rise -0.27; fertility_decay_after_birth / fertility_by_parity.fall -0.06; fertility_by_age.midpoint / fertility_by_age.scale -0.36; fertility_by_age.midpoint / fertility_by_parity.rise -0.31; fertility_by_age.midpoint / fertility_by_parity.fall +0.13; fertility_by_age.scale / fertility_by_parity.rise -0.35; fertility_by_age.scale / fertility_by_parity.fall -0.48; fertility_by_parity.rise / fertility_by_parity.fall +0.72

Singular values of the Jacobian: 61.4, 30.9, 20.7, 13.7, 6.58, 3.26

### Fit surface: cost, the other inputs profiled out (first order)

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 25.6 | 13.5 | 9.0 | 9.1 | 14.4 | 29.0 |
| 0.1 | 25.2 | 11.2 | 5.3 | 4.4 | 8.3 | 23.1 |
| 0.2 | 25.0 | 10.4 | 3.5 | 2.8 | 6.3 | 19.5 |
| 0.3 | 26.3 | 11.3 | 4.6 | 3.6 | 6.0 | 19.5 |
| 0.45 | 33.4 | 17.6 | 8.8 | 9.1 | 11.7 | 24.4 |
| 0.6 | 42.5 | 25.8 | 17.7 | 16.9 | 20.7 | 36.9 |

### Fit surface: cost, the other inputs held at the fit 'age'

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 96.5 | 50.8 | 25.6 | 13.7 | 16.4 | 42.6 |
| 0.1 | 84.6 | 40.1 | 14.3 | 5.5 | 10.7 | 45.3 |
| 0.2 | 70.5 | 29.6 | 7.7 | 3.1 | 10.7 | 52.4 |
| 0.3 | 62.1 | 23.1 | 6.2 | 5.7 | 17.3 | 66.8 |
| 0.45 | 58.8 | 25.2 | 11.5 | 18.7 | 36.5 | 95.6 |
| 0.6 | 62.0 | 32.7 | 27.2 | 39.5 | 67.4 | 140.9 |

### Interval statistics on the grid (other inputs held): B12 / B23 median (months); B12 / B23 under 24 months

| a \ b | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 |
|---|---|---|---|---|---|---|
| 0 | 37.1 / 46.0; 0.209 / 0.156; IQR 35.7 / 44.0 | 34.0 / 42.9; 0.234 / 0.174; IQR 31.5 / 41.0 | 32.1 / 40.0; 0.255 / 0.187; IQR 27.7 / 37.3 | 30.5 / 37.2; 0.277 / 0.210; IQR 24.5 / 33.9 | 29.1 / 34.7; 0.301 / 0.230; IQR 20.6 / 29.8 | 27.4 / 31.5; 0.341 / 0.265; IQR 15.3 / 24.3 |
| 0.1 | 36.1 / 45.7; 0.239 / 0.176; IQR 36.0 / 44.6 | 33.4 / 42.4; 0.262 / 0.197; IQR 31.7 / 41.5 | 31.3 / 39.1; 0.291 / 0.216; IQR 28.5 / 37.7 | 29.7 / 36.3; 0.316 / 0.238; IQR 24.4 / 34.0 | 28.5 / 33.6; 0.339 / 0.262; IQR 21.4 / 29.8 | 26.5 / 30.5; 0.391 / 0.303; IQR 15.6 / 24.7 |
| 0.2 | 35.0 / 44.4; 0.270 / 0.199; IQR 36.1 / 45.3 | 32.6 / 41.0; 0.295 / 0.221; IQR 32.4 / 41.6 | 30.4 / 37.9; 0.325 / 0.243; IQR 28.8 / 37.8 | 28.9 / 35.1; 0.352 / 0.266; IQR 25.2 / 33.8 | 27.6 / 33.3; 0.380 / 0.284; IQR 22.0 / 31.4 | 25.8 / 29.6; 0.430 / 0.336; IQR 17.1 / 24.7 |
| 0.3 | 34.1 / 43.3; 0.297 / 0.219; IQR 36.2 / 45.2 | 31.5 / 39.9; 0.330 / 0.244; IQR 32.7 / 41.3 | 29.5 / 36.6; 0.358 / 0.270; IQR 29.5 / 38.3 | 27.9 / 34.4; 0.389 / 0.290; IQR 25.6 / 34.7 | 26.7 / 32.0; 0.416 / 0.314; IQR 22.9 / 30.8 | 24.7 / 28.9; 0.474 / 0.364; IQR 18.1 / 25.1 |
| 0.45 | 32.7 / 42.0; 0.337 / 0.251; IQR 37.9 / 45.9 | 30.2 / 38.3; 0.371 / 0.277; IQR 33.9 / 42.7 | 28.2 / 35.5; 0.403 / 0.300; IQR 30.1 / 38.2 | 26.3 / 33.0; 0.442 / 0.327; IQR 27.2 / 35.4 | 25.0 / 30.5; 0.472 / 0.357; IQR 24.3 / 32.0 | 23.1 / 27.6; 0.528 / 0.407; IQR 19.5 / 26.2 |
| 0.6 | 30.9 / 40.3; 0.378 / 0.278; IQR 38.7 / 47.2 | 28.3 / 36.9; 0.416 / 0.306; IQR 34.7 / 42.8 | 26.3 / 33.4; 0.452 / 0.342; IQR 30.8 / 39.0 | 24.6 / 31.1; 0.486 / 0.367; IQR 27.6 / 35.3 | 23.2 / 28.8; 0.519 / 0.400; IQR 24.1 / 31.8 | 21.0 / 25.9; 0.578 / 0.454; IQR 20.1 / 26.1 |

## Before and after (population level; mean over adults' generations [4, 5, 6]; seed SD in brackets)

| quantity | published | baseline | main | a0 | age | age_no_u24 | age_no_iqr | drop | rise_fall |
|---|---|---|---|---|---|---|---|---|---|
| B12 median (months) | 30.2 (27.0-34.4) | 36.5 (0.3) | 28.8 (0.1) | 27.4 (0.1) | 28.7 (0.0) | 28.6 (0.1) | 29.0 (0.2) | 29.9 (0.1) | 29.6 (0.1) |
| B12 lower / upper quartile (months) | IQR 25.8 | 25.2 (0.1) / 59.8 (0.3) | 20.2 (0.1) / 46.1 (0.1) | 22.1 (0.0) / 37.4 (0.1) | 20.3 (0.1) / 46.1 (0.1) | 20.2 (0.1) / 45.9 (0.4) | 19.3 (0.1) / 48.1 (0.3) | 20.8 (0.1) / 49.2 (0.5) | 21.2 (0.0) / 47.9 (0.1) |
| B12 / B23 interquartile range (months) | 25.8 / 35.2 | - / - | - / - | - / - | 25.9 (0.1) / 34.9 (0.6) | 25.7 (0.3) / 35.4 (0.7) | 28.7 (0.3) / 38.0 (0.6) | 28.3 (0.5) / 35.6 (0.2) | 26.7 (0.1) / 33.3 (0.6) |
| B12 under 12 / 24 / 60 months | 0.032 / 0.331 / 0.860 | 0.027 (0.001) / 0.214 (0.003) / 0.752 (0.002) | 0.095 (0.002) / 0.362 (0.002) / 0.842 (0.000) | 0.026 (0.001) / 0.342 (0.002) / 0.905 (0.001) | 0.094 (0.002) / 0.361 (0.002) / 0.843 (0.001) | 0.095 (0.001) / 0.364 (0.002) / 0.845 (0.003) | 0.112 (0.002) / 0.372 (0.003) / 0.828 (0.002) | 0.090 (0.003) / 0.341 (0.002) / 0.824 (0.003) | 0.079 (0.001) / 0.336 (0.001) / 0.831 (0.001) |
| B23 median (months) | 33.6 (31.0-36.7) | 43.4 (0.5) | 35.1 (0.3) | 32.2 (0.1) | 35.5 (0.4) | 35.7 (0.3) | 36.7 (0.4) | 35.6 (0.4) | 34.3 (0.2) |
| B23 lower / upper quartile (months) | IQR 35.2 | 27.8 (0.2) / 68.7 (0.7) | 23.1 (0.1) / 57.1 (0.5) | 23.8 (0.1) / 49.3 (0.5) | 23.2 (0.2) / 58.1 (0.5) | 23.4 (0.2) / 58.7 (0.8) | 23.0 (0.1) / 61.1 (0.7) | 23.2 (0.2) / 58.8 (0.4) | 23.2 (0.1) / 56.4 (0.5) |
| B23 under 12 / 24 / 60 months | 0.034 / 0.291 / 0.756 | 0.037 (0.002) / 0.170 (0.003) / 0.678 (0.004) | 0.079 (0.001) / 0.273 (0.003) / 0.772 (0.004) | 0.036 (0.002) / 0.256 (0.002) / 0.834 (0.003) | 0.079 (0.004) / 0.269 (0.003) / 0.764 (0.004) | 0.077 (0.004) / 0.265 (0.004) / 0.759 (0.006) | 0.087 (0.000) / 0.271 (0.003) / 0.742 (0.005) | 0.079 (0.002) / 0.270 (0.004) / 0.759 (0.002) | 0.070 (0.001) / 0.272 (0.002) / 0.776 (0.004) |
| B12 / B23 mean, uncapped (years) |  | 4.37 (0.03) / 4.83 (0.04) | 3.32 (0.01) / 3.90 (0.06) | 2.87 (0.00) / 3.40 (0.01) | 3.36 (0.02) / 4.01 (0.03) | 3.35 (0.02) / 4.07 (0.03) | 3.51 (0.03) / 4.21 (0.02) | 3.52 (0.02) / 4.01 (0.01) | 3.60 (0.02) / 4.02 (0.05) |
| childless | 0.192 | 0.186 (0.002) | 0.185 (0.002) | 0.185 (0.002) | 0.185 (0.002) | 0.186 (0.002) | 0.184 (0.002) | 0.181 (0.002) | 0.178 (0.002) |
| 1 / 2 / 3 / 4 / 5+ | 0.207 / 0.291 / 0.167 / 0.143 (4+) | 0.195 (0.002) / 0.291 (0.001) / 0.173 (0.001) / 0.093 (0.001) / 0.062 (0.001) | 0.205 (0.004) / 0.283 (0.006) / 0.174 (0.001) / 0.091 (0.001) / 0.062 (0.001) | 0.207 (0.002) / 0.285 (0.002) / 0.167 (0.001) / 0.090 (0.001) / 0.065 (0.002) | 0.211 (0.002) / 0.283 (0.003) / 0.167 (0.004) / 0.086 (0.002) / 0.068 (0.000) | 0.206 (0.003) / 0.284 (0.001) / 0.172 (0.002) / 0.087 (0.002) / 0.065 (0.001) | 0.209 (0.003) / 0.289 (0.002) / 0.166 (0.002) / 0.085 (0.001) / 0.067 (0.000) | 0.224 (0.004) / 0.278 (0.002) / 0.169 (0.002) / 0.080 (0.002) / 0.068 (0.002) | 0.215 (0.001) / 0.234 (0.002) / 0.216 (0.003) / 0.117 (0.002) / 0.039 (0.002) |
| mean offspring (variance) |  | 2.01 (0.01) / 2.26 (0.02) | 2.00 (0.00) / 2.29 (0.02) | 2.00 (0.01) / 2.31 (0.04) | 2.00 (0.00) / 2.39 (0.03) | 2.00 (0.01) / 2.35 (0.02) | 2.00 (0.01) / 2.36 (0.03) | 2.00 (0.00) / 2.52 (0.03) | 2.00 (0.01) / 2.01 (0.01) |
| mother's age at a birth: mean / SD | 27.75 / 5.25 | 27.63 (0.01) / 5.27 (0.00) | 26.88 (0.01) / 4.81 (0.02) | 26.61 (0.05) / 4.51 (0.02) | 27.63 (0.03) / 5.28 (0.02) | 27.66 (0.02) / 5.32 (0.03) | 27.71 (0.05) / 5.35 (0.02) | 27.37 (0.04) / 5.08 (0.02) | 27.67 (0.01) / 5.50 (0.01) |
| mother's age at first / last birth |  | 24.42 (0.01) / 30.95 (0.02) | 24.39 (0.01) / 29.55 (0.01) | 24.35 (0.02) / 28.85 (0.07) | 25.05 (0.02) / 30.33 (0.05) | 25.10 (0.02) / 30.41 (0.03) | 25.04 (0.02) / 30.49 (0.07) | 24.67 (0.04) / 29.95 (0.05) | 25.12 (0.02) / 30.65 (0.02) |
| births at 35+ / 40+ |  | 0.118 (0.000) / 0.023 (0.001) | 0.079 (0.001) / 0.012 (0.000) | 0.061 (0.001) / 0.007 (0.000) | 0.125 (0.002) / 0.023 (0.001) | 0.127 (0.002) / 0.025 (0.001) | 0.132 (0.004) / 0.024 (0.001) | 0.109 (0.001) / 0.014 (0.000) | 0.128 (0.001) / 0.036 (0.000) |
| full-sibling gap: mean / SD / median (years) |  | 6.55 (0.03) / 4.35 (0.02) / 5.67 (0.58) | 5.44 (0.05) / 3.91 (0.05) / 4.00 (0.00) | 5.02 (0.06) / 3.43 (0.03) / 4.00 (0.00) | 5.78 (0.06) / 4.22 (0.05) / 5.00 (0.00) | 5.79 (0.02) / 4.25 (0.02) / 5.00 (0.00) | 5.96 (0.05) / 4.37 (0.03) / 5.00 (0.00) | 5.90 (0.03) / 4.18 (0.04) / 5.00 (0.00) | 5.58 (0.03) / 4.19 (0.04) / 4.00 (0.00) |
| full-sibling gap 0-2 / 3-5 / 6-10 / 11+ |  | 0.198 (0.003) / 0.299 (0.005) / 0.320 (0.001) / 0.183 (0.003) | 0.283 (0.005) / 0.319 (0.002) / 0.280 (0.000) / 0.118 (0.004) | 0.323 (0.008) / 0.324 (0.001) / 0.270 (0.004) / 0.083 (0.002) | 0.272 (0.002) / 0.303 (0.004) / 0.277 (0.002) / 0.148 (0.006) | 0.274 (0.003) / 0.303 (0.003) / 0.275 (0.004) / 0.148 (0.000) | 0.265 (0.001) / 0.294 (0.002) / 0.277 (0.003) / 0.165 (0.005) | 0.255 (0.001) / 0.304 (0.002) / 0.288 (0.003) / 0.153 (0.003) | 0.283 (0.002) / 0.323 (0.005) / 0.262 (0.001) / 0.132 (0.003) |
| aunt/uncle to niece/nephew gap: mean / SD |  | 29.09 (0.02) / 9.51 (0.05) | 28.22 (0.06) / 8.27 (0.02) | 27.98 (0.03) / 7.58 (0.08) | 28.93 (0.04) / 8.94 (0.04) | 28.97 (0.05) / 8.97 (0.09) | 29.03 (0.04) / 9.07 (0.05) | 28.72 (0.08) / 8.83 (0.02) | 29.00 (0.03) / 8.91 (0.06) |
| aunt/uncle gap 0-9 / 10-19 / 20+ |  | 0.014 (0.001) / 0.148 (0.001) / 0.838 (0.002) | 0.009 (0.000) / 0.134 (0.002) / 0.856 (0.002) | 0.006 (0.001) / 0.124 (0.001) / 0.871 (0.001) | 0.012 (0.000) / 0.132 (0.001) / 0.856 (0.000) | 0.012 (0.001) / 0.131 (0.003) / 0.857 (0.004) | 0.013 (0.001) / 0.133 (0.003) / 0.854 (0.003) | 0.011 (0.001) / 0.138 (0.002) / 0.851 (0.003) | 0.012 (0.001) / 0.125 (0.001) / 0.863 (0.002) |

The shares under 12 months are unreliable under the whole-year reading: it puts half of every one-calendar-year interval under 12 months, where real intervals are at least about nine months long.

