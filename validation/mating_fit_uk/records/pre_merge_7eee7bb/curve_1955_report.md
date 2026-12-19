# The 1955 generation's own family-size curve (PROVISIONAL)

Profile `spacing_factor_profile_drop.json` (arm A), UK size tail with last step 1.013, reduced scale 0.0272, whole generations, no recruited cohort. Fitted on seed 1, read at seeds [1, 2, 3] (mean, SD over seeds in brackets). Women born in the ONS years only (childlessness: `ONS_CHILDLESS` weighted by birth year; shares: `ONS_COMPLETED_DISTRIBUTION`, nearest printed year).

## Fit `rule_only` (ever-mating shift alone, curve at the baseline)

Cost 0.026 (status 3, 14 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| propensity_first.peak logit shift | 0.2187 | 0.0433 | 0.0648 |  |

## Fit `curve` (curve and ever-mating shift)

Cost 231.590 (status 3, 25 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| fertility_by_parity.floor | 0.2847 | 0.0553 | 0.0650 | 0.3178 |
| fertility_by_parity.sharpness | 4.0865 | 0.3020 | 0.1374 | 3.2572 |
| propensity_first.peak logit shift | 0.4425 | 0.0423 | 0.0194 |  |

## Fit `curve_step` (curve and ever-mating shift)

Cost 111.055 (status 3, 26 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| fertility_by_parity.floor | 0.2878 | 0.0220 | 0.0376 | 0.3178 |
| fertility_by_parity.sharpness | 17.1731 | 1.3109 | 0.1260 | 3.2572 |
| propensity_first.peak logit shift | 0.9791 | 0.0822 | 0.0450 |  |

## Fit `curve_step2` (curve and ever-mating shift)

Cost 79.858 (status 3, 27 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| fertility_by_parity.floor | 0.2766 | 0.0284 | 0.0544 | 0.3178 |
| fertility_by_parity.sharpness | 348.0633 | 0.0000 | 0.0000 | 3.2572 |
| propensity_first.peak logit shift | 1.4399 | 0.2093 | 0.0372 |  |

## Generation 6 (born about 1926)

| quantity | rule_only | curve | curve_step | curve_step2 | ONS |
|---|---|---|---|---|---|
| mean offspring | 2.31 (0.05) | 2.31 (0.05) | 2.31 (0.05) | 2.31 (0.05) | 2.19 (0.00) |
| childless | 0.115 (0.008) | 0.115 (0.008) | 0.115 (0.008) | 0.115 (0.008) | 0.159 (0.001) |
| share 0 | 0.115 (0.008) | 0.115 (0.008) | 0.115 (0.008) | 0.115 (0.008) | 0.163 (0.001) |
| share 1 | 0.210 (0.007) | 0.210 (0.007) | 0.210 (0.007) | 0.210 (0.007) | 0.198 (0.001) |
| share 2 | 0.290 (0.009) | 0.290 (0.009) | 0.290 (0.009) | 0.290 (0.009) | 0.289 (0.001) |
| share 3 | 0.195 (0.001) | 0.195 (0.001) | 0.195 (0.001) | 0.195 (0.001) | 0.178 (0.001) |
| share 4+ | 0.190 (0.007) | 0.190 (0.007) | 0.190 (0.007) | 0.190 (0.007) | 0.172 (0.001) |
| variance of offspring | 2.83 (0.07) | 2.83 (0.07) | 2.83 (0.07) | 2.83 (0.07) |  |
| mean birth year | 1924.3 (0.5) | 1924.3 (0.5) | 1924.3 (0.5) | 1924.3 (0.5) |  |
| mother's age at a birth | 27.33 (0.03) | 27.33 (0.03) | 27.33 (0.03) | 27.33 (0.03) |  |
| women | 10737 (49) | 10737 (49) | 10737 (49) | 10737 (49) |  |

## Generation 7 (born about 1955)

| quantity | rule_only | curve | curve_step | curve_step2 | ONS |
|---|---|---|---|---|---|
| mean offspring | 2.03 (0.01) | 2.03 (0.03) | 2.03 (0.02) | 2.03 (0.03) | 2.05 (0.01) |
| childless | 0.203 (0.002) | 0.193 (0.003) | 0.173 (0.002) | 0.162 (0.002) | 0.150 (0.002) |
| share 0 | 0.203 (0.002) | 0.193 (0.003) | 0.173 (0.002) | 0.162 (0.002) | 0.151 (0.002) |
| share 1 | 0.202 (0.006) | 0.191 (0.005) | 0.179 (0.007) | 0.185 (0.007) | 0.131 (0.000) |
| share 2 | 0.261 (0.003) | 0.293 (0.004) | 0.346 (0.001) | 0.358 (0.004) | 0.415 (0.001) |
| share 3 | 0.174 (0.002) | 0.172 (0.001) | 0.163 (0.002) | 0.163 (0.003) | 0.198 (0.000) |
| share 4+ | 0.160 (0.004) | 0.152 (0.003) | 0.139 (0.004) | 0.132 (0.004) | 0.109 (0.000) |
| variance of offspring | 2.81 (0.02) | 2.59 (0.06) | 2.37 (0.06) | 2.24 (0.03) |  |
| mean birth year | 1953.3 (0.5) | 1953.3 (0.5) | 1953.3 (0.5) | 1953.3 (0.5) |  |
| mother's age at a birth | 27.55 (0.02) | 27.33 (0.03) | 27.01 (0.03) | 26.89 (0.05) |  |
| women | 11504 (90) | 11504 (90) | 11504 (90) | 11504 (90) |  |

Generation 6 identical between the fits at every seed: True.

