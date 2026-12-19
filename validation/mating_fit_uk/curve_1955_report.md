# The 1955 generation's own family-size curve (PROVISIONAL)

Profile `spacing_factor_profile_drop.json` (arm A), UK size tail with last step 1.013, reduced scale 0.0272, whole generations, no recruited cohort. Fitted on seed 1, read at seeds [1, 2, 3] (mean, SD over seeds in brackets). Women born in the ONS years only (childlessness: `ONS_CHILDLESS` weighted by birth year; shares: `ONS_COMPLETED_DISTRIBUTION`, nearest printed year).

## Fit `rule_only` (ever-mating shift alone, curve at the baseline)

Cost 0.001 (status 3, 19 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| propensity_first.peak logit shift | 0.3054 | 0.1815 | 0.5924 |  |

## Fit `curve` (curve and ever-mating shift)

Cost 152.015 (status 3, 17 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| fertility_by_parity.floor | 0.3309 | 0.0289 | 0.0689 | 0.3265 |
| fertility_by_parity.sharpness | 19.3958 | 2.4378 | 0.8475 | 3.5808 |
| propensity_first.peak logit shift | 0.4299 | 0.0399 | 0.0162 |  |

## Fit `curve_step` (curve and ever-mating shift)

Cost 183.835 (status 3, 23 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| fertility_by_parity.floor | 0.2744 | 0.0470 | 0.0973 | 0.3265 |
| fertility_by_parity.sharpness | 5.0104 | 0.3088 | 0.1463 | 3.5808 |
| propensity_first.peak logit shift | 0.6014 | 0.1183 | 0.0354 |  |

## Fit `curve_step2` (curve and ever-mating shift)

Cost 100.454 (status 4, 29 runs).

| number | value | SE (fitted scale) | seed SD (fitted scale) | baseline |
|---|---|---|---|---|
| fertility_by_parity.floor | 0.2948 | 0.0215 | 0.0558 | 0.3265 |
| fertility_by_parity.sharpness | 347.6974 | 0.0000 | 0.0000 | 3.5808 |
| propensity_first.peak logit shift | 1.0484 | 0.0890 | 0.0414 |  |

## Generation 6 (born about 1926)

| quantity | rule_only | curve | curve_step | curve_step2 | ONS |
|---|---|---|---|---|---|
| mean offspring | 2.31 (0.03) | 2.31 (0.03) | 2.31 (0.03) | 2.31 (0.03) | 2.19 (0.00) |
| childless | 0.114 (0.004) | 0.114 (0.004) | 0.114 (0.004) | 0.114 (0.004) | 0.159 (0.000) |
| share 0 | 0.114 (0.004) | 0.114 (0.004) | 0.114 (0.004) | 0.114 (0.004) | 0.163 (0.000) |
| share 1 | 0.208 (0.002) | 0.208 (0.002) | 0.208 (0.002) | 0.208 (0.002) | 0.199 (0.000) |
| share 2 | 0.297 (0.007) | 0.297 (0.007) | 0.297 (0.007) | 0.297 (0.007) | 0.289 (0.000) |
| share 3 | 0.190 (0.004) | 0.190 (0.004) | 0.190 (0.004) | 0.190 (0.004) | 0.178 (0.000) |
| share 4+ | 0.191 (0.007) | 0.191 (0.007) | 0.191 (0.007) | 0.191 (0.007) | 0.172 (0.000) |
| variance of offspring | 2.81 (0.03) | 2.81 (0.03) | 2.81 (0.03) | 2.81 (0.03) |  |
| mean birth year | 1924.2 (0.0) | 1924.2 (0.0) | 1924.2 (0.0) | 1924.2 (0.0) |  |
| mother's age at a birth | 27.28 (0.02) | 27.28 (0.02) | 27.28 (0.02) | 27.28 (0.02) |  |
| women | 10755 (71) | 10755 (71) | 10755 (71) | 10755 (71) |  |

## Generation 7 (born about 1955)

| quantity | rule_only | curve | curve_step | curve_step2 | ONS |
|---|---|---|---|---|---|
| mean offspring | 2.03 (0.01) | 2.03 (0.02) | 2.03 (0.01) | 2.04 (0.02) | 2.05 (0.00) |
| childless | 0.202 (0.003) | 0.194 (0.002) | 0.186 (0.002) | 0.174 (0.001) | 0.149 (0.000) |
| share 0 | 0.202 (0.003) | 0.194 (0.002) | 0.186 (0.002) | 0.174 (0.001) | 0.150 (0.000) |
| share 1 | 0.198 (0.003) | 0.180 (0.007) | 0.177 (0.003) | 0.178 (0.006) | 0.131 (0.000) |
| share 2 | 0.271 (0.003) | 0.319 (0.006) | 0.323 (0.001) | 0.348 (0.003) | 0.415 (0.000) |
| share 3 | 0.167 (0.005) | 0.160 (0.003) | 0.171 (0.002) | 0.159 (0.003) | 0.198 (0.000) |
| share 4+ | 0.162 (0.002) | 0.147 (0.003) | 0.143 (0.002) | 0.141 (0.003) | 0.109 (0.000) |
| variance of offspring | 2.76 (0.05) | 2.65 (0.03) | 2.44 (0.02) | 2.39 (0.03) |  |
| mean birth year | 1953.1 (0.0) | 1953.1 (0.0) | 1953.1 (0.0) | 1953.1 (0.0) |  |
| mother's age at a birth | 27.53 (0.07) | 27.32 (0.03) | 27.13 (0.00) | 27.00 (0.03) |  |
| women | 11503 (61) | 11503 (61) | 11503 (61) | 11503 (61) |  |

Generation 6 identical between the fits at every seed: True.

