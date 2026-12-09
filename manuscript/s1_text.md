**S1 Text. Derivation of the rank-scale ceiling and tests of its estimator**

**1. The ceiling bounds the correlation of any predictor**

Consider n variants and a measurement that gives variant i a score Y_i with a continuous distribution, so that ties have probability 0. Let R_i be the rank of Y_i among the n scores. Whatever the errors, the ranks are a permutation of 1, …, n, with mean R̄ = (n + 1) / 2 and variance σ_R² = (n² − 1) / 12 across variants. Let μ_i = E(R_i) be the expected rank of variant i over repetitions of the measurement, and σ_μ² the variance of the expected ranks across variants.

Let Y′ be a second measurement of the same variants, independent of the first and with the same distribution, and R′ its ranks. Spearman's correlation between the two measurements is ρ(Y, Y′) = (1 / n) Σ_i (R_i − R̄)(R′_i − R̄) / σ_R². Because R and R′ are independent and have the same expectation,

E ρ(Y, Y′) = σ_μ² / σ_R². (1)

The ceiling is defined as C = √(E ρ(Y, Y′)) = σ_μ / σ_R.

Now take a predictor whose scores x_1, …, x_n do not depend on the errors of the measurement. Let a_i be the rank of x_i, with average ranks for ties, and σ_a² the variance of these ranks. Then

E ρ(x, Y) = (1 / n) Σ_i (a_i − R̄)(μ_i − R̄) / (σ_a σ_R) = r(a, μ) C, (2)

where r(a, μ) is the Pearson correlation across variants between the ranks of the predictor and the expected ranks of the measurement. Since r(a, μ) cannot exceed 1, no such predictor has an expected Spearman correlation with the measurement above C. The result makes no assumption on the form of the errors, which may differ between variants and need not be additive. It requires that the predictor is independent of the errors, which does not hold for a predictor trained or selected on the same measurement. Equation (2) also gives the meaning of ρ divided by the ceiling. It estimates r(a, μ), the correlation between the ranks of the predictor and the ranks that the variants would have on average over repeated measurements, and it is the correction for attenuation of reference [18] applied on the rank scale.

**2. Variants that share one true value**

Suppose that k = qn variants have no effect and share one true value, that their errors are independent and identically distributed, and that the other variants are measured precisely enough to be ranked without error among themselves and relative to the variants without effect. The variants without effect then occupy k consecutive ranks in random order. Each has the same expected rank, the midpoint of the block, and a rank variance of (k² − 1) / 12, whereas the other variants have fixed ranks. By the law of total variance, σ_μ² = σ_R² − (k / n)(k² − 1) / 12, so that

C² = 1 − k(k² − 1) / (n(n² − 1)), which tends to 1 − q³ as n grows. (3)

The ceiling is therefore √(1 − q³) however small the measurement error: 0.94 for q = 0.5, 0.62 for q = 0.85 and 0.30 for q = 0.97. Equation (3) is an upper limit, reached when the errors are small relative to the effects, and larger errors lower the ceiling further. The reliability computed from variances does not register this limit, because it tends to 1 as the errors vanish.

Limits of this kind have been derived for Spearman's correlation between zero-inflated variables, which have a probability mass at zero [24, 25]. When one variable has such a mass q and the other has none, the best possible upper bound is 1 − q³ for the correlation defined from probabilities of concordance and discordance [25]. With average ranks for tied values, as used here, the rank variance of the first variable is smaller by the factor 1 − q³, and the bound becomes √(1 − q³), the ceiling of equation (3).

**3. Predictors that score every variant differently**

By equation (2), a predictor reaches the ceiling only if its ranks are a linear function of the expected ranks. Such a predictor gives equal scores to variants with equal expected ranks, in particular to variants without effect. A predictor that gives every variant a different score has ranks that are a permutation of 1, …, n, so that σ_a = σ_R, and its expected correlation is highest when it orders the variants as their expected ranks do. Because the expected ranks are an average of permutations, the covariance between this order and the expected ranks is at least σ_μ², and the highest expected correlation of a predictor without ties therefore lies between C² and C:

C² ≤ max E ρ(x, Y) ≤ C. (4)

The lower end is the expected correlation between two measurements. It is the maximum in the setting of equation (3): a predictor that orders every variant with an effect correctly but gives distinct scores to the variants without effect has an expected correlation of 1 − q³ with the measurement, which is 0.39 for q = 0.85, against a ceiling of 0.62. The upper end is approached when the expected ranks of the variants are evenly spaced. The splice predictors evaluated in this study give nearly every variant a score of its own. Their shares of the ceiling are therefore measured against a value that predictors of this kind cannot fully reach, and the distance to the ceiling combines errors in ordering the variants with the ordering of variants that the measurement cannot order.

**4. Tests on simulated data with known true values**

The estimator was applied to simulated data sets whose true ceiling is known (Table A). True values followed 5 patterns: effects in 15% or in 3% of 1,500 variants, continuous effects in 500 variants, and no effect in 1,500 or in 300 variants. Errors were Gaussian and estimated with the Gaussian model, or heavy-tailed (95% standard normal and 5% normal with a standard deviation of 3.5) and estimated with an empirical model built from 1,300 further draws of noise alone. Each variant had its own error scale. For each of the 10 settings, 8 data sets were simulated, and the true ceiling of a data set was the square root of the mean Spearman correlation between two simulated measurements of its true values over 40 repeats. In the 6 settings with signal, the mean bias was between −0.01 and 0.03, and no data set was off by more than 0.05. In the 4 settings without effect, the true ceiling is 0 apart from sampling variation, and the estimates averaged 0.12–0.22. Each ceiling is therefore compared with a no-signal floor.

**Table A. Estimates on simulated data with known true values.**

| True values | Variants | Errors | True ceiling | Estimate | Mean bias | Largest error |
|---|---|---|---|---|---|---|
| Effects in 15% of variants | 1,500 | Gaussian | 0.628 | 0.633 | 0.005 | 0.024 |
| Effects in 3% of variants | 1,500 | Gaussian | 0.278 | 0.289 | 0.011 | 0.028 |
| Continuous effects | 500 | Gaussian | 0.930 | 0.929 | −0.001 | 0.008 |
| No effect | 1,500 | Gaussian | 0.022 | 0.122 | — | — |
| No effect | 300 | Gaussian | 0.034 | 0.167 | — | — |
| Effects in 15% of variants | 1,500 | Heavy-tailed | 0.606 | 0.622 | 0.016 | 0.026 |
| Effects in 3% of variants | 1,500 | Heavy-tailed | 0.301 | 0.329 | 0.028 | 0.048 |
| Continuous effects | 500 | Heavy-tailed | 0.907 | 0.899 | −0.008 | 0.026 |
| No effect | 1,500 | Heavy-tailed | 0.031 | 0.173 | — | — |
| No effect | 300 | Heavy-tailed | 0.014 | 0.216 | — | — |

True ceiling and estimate are means over the 8 data sets of a setting. Mean bias is the mean of estimate minus true ceiling, and largest error the largest absolute difference in a single data set. Both are given for the settings with signal.

**5. Tests on data simulated from the atlas**

To test the estimator where the true values resemble the data, the distribution of true values was estimated for the 9 genes with error information at 3–10 bp and at 11–50 bp, and 8 data sets were simulated from each distribution under each error model, with the error scales of the set (Table B). Each data set was estimated and compared with the ceiling of its own true values. In 31 of the 36 combinations of gene, region and error model, the mean bias was within 0.05. The 5 exceptions were all at 11–50 bp, with true ceilings of 0.05–0.30 and mean biases of 0.06–0.11, in line with the upward bias of the estimate where the signal is weak.

**Table B. Estimates on data simulated from the true-value distributions of the atlas.**

| Gene | Region | Error model | SNVs | True ceiling | Estimate | Mean bias | Largest error |
|---|---|---|---|---|---|---|---|
| *BAP1* | 3–10 bp | Neutral-variant | 768 | 0.688 | 0.685 | −0.003 | 0.020 |
| *BAP1* | 11–50 bp | Neutral-variant | 1,500 | 0.463 | 0.494 | 0.031 | 0.079 |
| *BARD1* | 3–10 bp | Neutral-variant | 473 | 0.652 | 0.659 | 0.007 | 0.041 |
| *BARD1* | 11–50 bp | Neutral-variant | 1,458 | 0.301 | 0.289 | −0.012 | 0.054 |
| *BRCA1* | 3–10 bp | Neutral-variant | 530 | 0.759 | 0.760 | 0.001 | 0.040 |
| *BRCA1* | 11–50 bp | Neutral-variant | 361 | 0.338 | 0.341 | 0.003 | 0.157 |
| *PALB2* | 3–10 bp | Neutral-variant | 501 | 0.752 | 0.757 | 0.005 | 0.035 |
| *PALB2* | 11–50 bp | Neutral-variant | 540 | 0.479 | 0.489 | 0.010 | 0.092 |
| *CTCF* | 3–10 bp | Neutral-variant | 360 | 0.437 | 0.457 | 0.020 | 0.077 |
| *CTCF* | 11–50 bp | Neutral-variant | 1,010 | 0.118 | 0.228 | 0.110 | 0.243 |
| *RAD51D* | 3–10 bp | Neutral-variant | 429 | 0.674 | 0.689 | 0.016 | 0.047 |
| *RAD51D* | 11–50 bp | Neutral-variant | 867 | 0.317 | 0.352 | 0.035 | 0.076 |
| *SBDS* | 3–10 bp | Neutral-variant | 189 | 0.447 | 0.476 | 0.029 | 0.096 |
| *SBDS* | 11–50 bp | Neutral-variant | 258 | 0.047 | 0.153 | 0.106 | 0.208 |
| *SFPQ* | 3–10 bp | Neutral-variant | 396 | 0.644 | 0.664 | 0.020 | 0.052 |
| *SFPQ* | 11–50 bp | Neutral-variant | 623 | 0.514 | 0.548 | 0.034 | 0.075 |
| *XRCC2* | 3–10 bp | Neutral-variant | 96 | 0.692 | 0.704 | 0.012 | 0.081 |
| *XRCC2* | 11–50 bp | Neutral-variant | 294 | 0.358 | 0.339 | −0.019 | 0.132 |
| *BAP1* | 3–10 bp | Deposited-error | 768 | 0.842 | 0.842 | 0.000 | 0.012 |
| *BAP1* | 11–50 bp | Deposited-error | 1,500 | 0.716 | 0.716 | −0.001 | 0.017 |
| *BARD1* | 3–10 bp | Deposited-error | 473 | 0.570 | 0.587 | 0.017 | 0.074 |
| *BARD1* | 11–50 bp | Deposited-error | 1,458 | 0.227 | 0.300 | 0.072 | 0.116 |
| *BRCA1* | 3–10 bp | Deposited-error | 530 | 0.796 | 0.798 | 0.002 | 0.031 |
| *BRCA1* | 11–50 bp | Deposited-error | 361 | 0.527 | 0.540 | 0.013 | 0.084 |
| *PALB2* | 3–10 bp | Deposited-error | 501 | 0.580 | 0.596 | 0.015 | 0.035 |
| *PALB2* | 11–50 bp | Deposited-error | 540 | 0.303 | 0.366 | 0.062 | 0.127 |
| *CTCF* | 3–10 bp | Deposited-error | 360 | 0.553 | 0.566 | 0.013 | 0.046 |
| *CTCF* | 11–50 bp | Deposited-error | 1,010 | 0.329 | 0.349 | 0.019 | 0.061 |
| *RAD51D* | 3–10 bp | Deposited-error | 429 | 0.696 | 0.713 | 0.017 | 0.046 |
| *RAD51D* | 11–50 bp | Deposited-error | 867 | 0.593 | 0.606 | 0.013 | 0.040 |
| *SBDS* | 3–10 bp | Deposited-error | 189 | 0.431 | 0.472 | 0.041 | 0.135 |
| *SBDS* | 11–50 bp | Deposited-error | 258 | 0.250 | 0.234 | −0.016 | 0.103 |
| *SFPQ* | 3–10 bp | Deposited-error | 396 | 0.553 | 0.571 | 0.018 | 0.070 |
| *SFPQ* | 11–50 bp | Deposited-error | 623 | 0.459 | 0.490 | 0.031 | 0.091 |
| *XRCC2* | 3–10 bp | Deposited-error | 96 | 0.490 | 0.507 | 0.017 | 0.062 |
| *XRCC2* | 11–50 bp | Deposited-error | 294 | 0.189 | 0.251 | 0.061 | 0.163 |

Columns as in Table A, with means over the 8 data sets of each combination.
