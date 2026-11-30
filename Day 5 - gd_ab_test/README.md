# Use case

A product team needs two things. First, a linear regression fitted by your own gradient descent code (no scikit-learn fit). Second, a statistical analysis of an A/B test for a website's conversion rate. Generate both datasets in code with a fixed random seed.

# Your solution must have

Gradient descent for linear regression written from scratch in NumPy, with the partial derivatives derived in comments or markdown.
A loss-versus-iteration plot, and a comparison of at least 3 learning rates (one too small, one good, one too large).
A check of your answer against np.polyfit or scikit-learn LinearRegression.
A/B test analysis: summary statistics, a suitable hypothesis test (t-test or z-test for proportions) with null and alternative hypothesis written out, the p-value and a clear business conclusion.
A correlation analysis (Pearson and Spearman) between at least 3 variables with a heatmap, and a note that correlation is not causation.
A README with how to run and a sample output.

# Gradient Descent from Scratch and an A/B Test Analysis

One script, three small analyses. Only **NumPy** (maths), **Matplotlib**
(plots) and the Python standard library are used. There is no scikit-learn and
no SciPy in the code. All data is generated in code with fixed random seeds,
so every run prints the same numbers.

1. **Linear regression by gradient descent** written from scratch, with the
   derivatives worked out, three-plus learning rates compared, and the answer
   checked against `np.polyfit`.
2. **A/B test** on a website conversion rate: two-proportion z-test with
   written hypotheses, p-value, confidence interval, a permutation-test
   cross-check and a business conclusion.
3. **Correlation analysis** (Pearson and Spearman, both written by hand) on six
   variables, with heatmaps and a correlation-is-not-causation note.

## Files
| File | Purpose |
|---|---|
| `day5_analysis.py` | All code (3 parts) |
| `test_day5.py` | 19 tests (maths, validation, edge cases) |
| `requirements.txt` | numpy, matplotlib, pytest |
| `sample_output.txt` | Real console output of one run |
| `outputs/` | The 4 plots the script saves |

## How to run
```bash
pip install -r requirements.txt
python day5_analysis.py     # runs everything, saves plots to outputs/
python test_day5.py         # run the tests (or: python -m pytest -q)
```
Plots are saved to files (no window opens), so it also works on a server.

## Part 1 - gradient descent: the maths
Model `y_hat = w*x + b`. Loss is the mean squared error
`L(w, b) = (1/n) * sum (w*x_i + b - y_i)^2`. Write `e_i = w*x_i + b - y_i`.
By the chain rule:

```text
dL/dw = (1/n) * sum 2 * e_i * (d e_i / dw) = (2/n) * sum e_i * x_i
dL/db = (1/n) * sum 2 * e_i * (d e_i / db) = (2/n) * sum e_i
```
Each step moves both numbers a little downhill: `w <- w - lr * dL/dw`,
`b <- b - lr * dL/db`. The learning rate `lr` is the step size.

**Checking the maths.** The script compares these formulas with a numerical
estimate of the slope (finite differences); they agree to better than 1e-7. It also
compares the final line with `np.polyfit`; they agree to about 1e-15.

**Why x is standardized first.** Gradient descent is much more stable when
the inputs have mean 0 and spread 1: then one learning rate suits both `w` and
`b`. After training, the line is converted back to the original units.

## Part 2 - A/B test: the statistics
| | |
|---|---|
| Question | Does variant B convert better than control A? |
| Test | Two-proportion z-test (each visitor converts or not, so we compare proportions) |
| H0 (null) | conversion rate of B = conversion rate of A |
| H1 (alternative) | conversion rate of B != conversion rate of A (two-sided) |
| Significance level | alpha = 0.05 |

`p-value` = how likely a difference this big (or bigger) would be if H0 were
true. A small p-value means "unlikely to be luck". The 95% confidence interval
gives the believable range for the true difference. As a cross-check, the
script also runs a **permutation test** (shuffle visitors between groups
20,000 times); it should agree, and it does. The test refuses samples with
fewer than 10 conversions or 10 non-conversions per group, where the z-test
is not reliable.

## Part 3 - correlation
Pearson measures *straight-line* association; Spearman works on ranks, so it
also catches steady *curved* trends. Both are written from scratch (Spearman
= Pearson on the ranks, with ties sharing the average rank) and Pearson is
checked against `np.corrcoef`.

**Correlation is not causation.** In the data, `support_tickets` and `revenue`
are strongly correlated, yet tickets do not create revenue. Both rise when
traffic (`visits`) rises, so traffic is a hidden common cause. Cutting tickets
would not raise revenue. A correlation is a clue to investigate, and a
controlled experiment (like the A/B test in Part 2) is what establishes cause.

## Sample output
`python day5_analysis.py` (real output):
```text
=== PART 1: gradient descent for linear regression ===
Data: 100 points, true line y = 3.5x + 7.0 plus noise (seed 42)
Gradient check: analytic -249.8363, -42.1471 vs numeric -249.8363, -42.1471 (max difference 6.5e-08)

Learning-rate comparison (200 steps, x standardized):
lr     | verdict   | final loss   | steps to near-best
0.001  | too small |     303.7179 | never
0.1    | good      |       3.8355 | 25
0.3    | faster    |       3.8355 | 7
1.05   | too large |     DIVERGED | never

Check against np.polyfit (lr=0.1 run):
             slope    intercept
gradient d.   3.5153    6.8974
np.polyfit    3.5153    6.8974
true values   3.5000    7.0000
max difference from polyfit: 1.78e-15
R-squared = 0.9598, RMSE = 1.958
Reading: lr=0.001 is too small (still far from the answer after 200 steps), lr=0.1 is smooth and reliable, lr=0.3 is faster, lr=1.05 is too large (each step overshoots the minimum and the loss explodes).

=== PART 2: A/B test on conversion rate ===
Group        | visitors | conversions | rate    | std error
A (control)  |     5000 |         490 |  9.80% | 0.0042
B (variant)  |     5000 |         618 | 12.36% | 0.0047

Test: two-proportion z-test (outcome is yes/no, so we compare proportions)
H0 (null):        conversion rate of B = conversion rate of A
H1 (alternative): conversion rate of B != conversion rate of A (two-sided), significance level alpha = 0.05
Difference (B - A) = 2.56 percentage points (relative lift 26.1%)
z = 4.078, p < 0.0001
95% CI for the difference: 1.33 to 3.79 points
Cross-check, permutation test (20,000 shuffles): p = 0.00010
Decision at alpha=0.05: reject H0

Business conclusion: Variant B is better. Its conversion rate is 2.56 percentage points higher (26.1% relative lift; 95% CI 1.33 to 3.79 points). Because p < 0.05, this is unlikely to be luck: roll out B.

=== PART 3: correlation analysis ===
6 variables, 200 days each. Max difference from np.corrcoef: 6.7e-16
Variables: ['ad_spend', 'visits', 'load_time', 'revenue', 'support_tickets', 'brand_searches']
Pearson matrix:
 [[ 1.    0.96 -0.07  0.89  0.86  0.89]
 [ 0.96  1.   -0.03  0.93  0.9   0.85]
 [-0.07 -0.03  1.   -0.19 -0.03 -0.07]
 [ 0.89  0.93 -0.19  1.    0.84  0.79]
 [ 0.86  0.9  -0.03  0.84  1.    0.76]
 [ 0.89  0.85 -0.07  0.79  0.76  1.  ]]
Spearman matrix:
 [[ 1.    0.96 -0.07  0.9   0.87  0.93]
 [ 0.96  1.   -0.03  0.93  0.9   0.9 ]
 [-0.07 -0.03  1.   -0.19 -0.03 -0.07]
 [ 0.9   0.93 -0.19  1.    0.83  0.83]
 [ 0.87  0.9  -0.03  0.83  1.    0.8 ]
 [ 0.93  0.9  -0.07  0.83  0.8   1.  ]]
Strongest relationships (Pearson):
  ad_spend vs visits: r = +0.96
  visits vs revenue: r = +0.93
  visits vs support_tickets: r = +0.90
  ad_spend vs brand_searches: r = +0.89
Pearson vs Spearman: ad_spend vs brand_searches is curved, so Pearson = 0.89 but Spearman = 0.93.
NOTE - correlation is not causation: support_tickets and revenue correlate (r = +0.84), but tickets do not create revenue. Both simply rise when traffic (visits) rises, a hidden 'common cause'. Reducing tickets would not raise revenue.

Plots saved in the 'outputs' folder.
```

## Plots (in `outputs/`)
| File | Shows |
|---|---|
| `loss_vs_iteration.png` | Loss against iteration for 4 learning rates (log scale) |
| `regression_fit.png` | Data, fitted line and the true line |
| `ab_test_rates.png` | Conversion rates of A and B with 95% intervals |
| `correlation_heatmaps.png` | Pearson and Spearman heatmaps |

## Reading the results
- **Learning rates.** `lr=0.001` is too small: after 200 steps the loss is
  still around 304 and the line is far from the answer. `lr=0.1` and `lr=0.3`
  both reach the best possible loss (3.8355), in 25 and 7 steps. `lr=1.05` is
  too large: every step overshoots the minimum, the loss grows each time and
  the run is stopped as `DIVERGED`.
- **Regression.** The fitted line `y = 3.5153x + 6.8974` is the same as
  `np.polyfit`'s and close to the true line `y = 3.5x + 7` that generated the
  data (the small gap is the random noise).
- **A/B test.** B converts at 12.36% versus 9.80% for A. The result is
  statistically significant (z = 4.078, p < 0.0001), so we reject H0.
  **Business conclusion:** roll out variant B. The honest range for the gain is
  the confidence interval, 1.33 to 3.79 percentage points, not the single
  2.56 figure: the data was simulated with true rates of 10% and 11.5% (a
  1.5-point gain), and random sampling made this sample look better than that.
  The interval correctly includes the true value.
- **Correlation.** Ad spend drives visits (r = 0.96) and visits drive revenue
  (r = 0.93). `brand_searches` rises along a curve with ad spend, so Spearman
  (0.93) is higher than Pearson (0.89) for that pair. `load_time` is only
  weakly related to anything here.

## Validation and error handling
Bad inputs raise a clear `ValueError`, and `main()` prints
`Analysis stopped: <reason>` instead of a traceback. Examples: learning rate
<= 0, mismatched or constant `x`, NaN values, conversions larger than
visitors, too few conversions for a z-test, a constant column in a
correlation, fewer than 3 variables, an unknown correlation method. The tests
in `test_day5.py` cover each of these.
