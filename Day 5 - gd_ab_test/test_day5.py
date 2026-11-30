"""Tests for day5_analysis.  Run with:  python test_day5.py  (or pytest).

Expected numbers for the A/B test were checked against SciPy
(chi-square test without continuity correction, Fisher exact test).
"""

import math

import numpy as np

import day5_analysis as da


def raises(error_type, func, *args, **kwargs):
    """Return True if func(...) raises error_type."""
    try:
        func(*args, **kwargs)
    except error_type:
        return True
    return False


# ---- Part 1: gradient descent --------------------------------------------
def test_analytic_gradients_match_numerical_gradients():
    x, y = da.make_regression_data()
    analytic = da.gradients(0.7, -1.2, x, y)
    numeric = da.numerical_gradients(0.7, -1.2, x, y)
    assert np.allclose(analytic, numeric, rtol=1e-5)


def test_gradient_descent_matches_polyfit():
    x, y = da.make_regression_data()
    x_z, mean, std = da.standardize(x)
    result = da.gradient_descent(x_z, y, lr=0.1, n_iters=500)
    w, b = da.to_original_scale(result.w, result.b, mean, std)
    poly_w, poly_b = np.polyfit(x, y, 1)
    assert abs(w - poly_w) < 1e-6 and abs(b - poly_b) < 1e-6


def test_good_learning_rate_lowers_loss_every_step():
    x, y = da.make_regression_data()
    x_z, _, _ = da.standardize(x)
    losses = da.gradient_descent(x_z, y, lr=0.1, n_iters=100).losses
    # Allow 1e-9 for floating-point rounding once the loss has converged.
    assert all(later <= earlier + 1e-9
               for earlier, later in zip(losses, losses[1:]))
    assert losses[-1] < losses[0] / 100


def test_too_small_is_slow_and_too_large_diverges():
    x, y = da.make_regression_data()
    x_z, _, _ = da.standardize(x)
    good = da.gradient_descent(x_z, y, 0.1, 200)
    small = da.gradient_descent(x_z, y, 0.001, 200)
    large = da.gradient_descent(x_z, y, 1.05, 200)
    assert small.losses[-1] > 10 * good.losses[-1]
    assert large.diverged and not good.diverged
    assert large.losses[-1] > large.losses[0]


def test_regression_input_validation():
    x, y = da.make_regression_data()
    assert raises(ValueError, da.gradient_descent, x, y, 0)
    assert raises(ValueError, da.gradient_descent, x, y, 0.1, 0)
    assert raises(ValueError, da.gradient_descent, x, y[:-1], 0.1)
    assert raises(ValueError, da.gradient_descent, np.ones(5), np.arange(5.0),
                  0.1)
    bad = x.copy()
    bad[0] = np.nan
    assert raises(ValueError, da.gradient_descent, bad, y, 0.1)


# ---- Part 2: A/B test -----------------------------------------------------
def test_z_test_known_values():
    result = da.two_proportion_z_test(200, 1000, 250, 1000)
    assert abs(result["z"] - 2.6774) < 1e-3
    assert abs(result["p_value"] - 0.00742) < 1e-4
    assert result["ci_low"] < result["diff"] < result["ci_high"]


def test_identical_groups_give_p_value_one():
    result = da.two_proportion_z_test(100, 1000, 100, 1000)
    assert result["z"] == 0 and abs(result["p_value"] - 1) < 1e-12


def test_swapping_groups_flips_sign_but_not_p_value():
    forward = da.two_proportion_z_test(200, 1000, 250, 1000)
    backward = da.two_proportion_z_test(250, 1000, 200, 1000)
    assert abs(forward["z"] + backward["z"]) < 1e-12
    assert abs(forward["p_value"] - backward["p_value"]) < 1e-12


def test_ab_input_validation():
    assert raises(ValueError, da.two_proportion_z_test, 11, 10, 5, 10)
    assert raises(ValueError, da.two_proportion_z_test, -1, 100, 5, 100)
    assert raises(ValueError, da.two_proportion_z_test, 5, 0, 5, 100)
    assert raises(ValueError, da.two_proportion_z_test, 3, 100, 40, 100)


def test_z_critical_values():
    assert abs(da.z_critical(0.95) - 1.959964) < 1e-5
    assert abs(da.z_critical(0.99) - 2.575829) < 1e-5
    assert raises(ValueError, da.z_critical, 1.5)


def test_permutation_p_value_matches_exact_value():
    # Exact permutation p-value (Fisher exact test) is 0.00865.
    simulated = da.permutation_p_value(200, 1000, 250, 1000,
                                       sims=200000, seed=0)
    assert abs(simulated - 0.00865) < 0.002


def test_business_conclusion_covers_all_outcomes():
    base = {"diff": 0.02, "relative_lift": 0.2, "ci_low": 0.01,
            "ci_high": 0.03}
    assert "roll out B" in da.business_conclusion(dict(base, p_value=0.01))
    assert "keep testing" in da.business_conclusion(dict(base, p_value=0.4))
    worse = dict(base, diff=-0.02, p_value=0.01)
    assert "Do not roll it out" in da.business_conclusion(worse)


def test_format_p_handles_tiny_values():
    assert da.format_p(0.00001) == "p < 0.0001"
    assert da.format_p(0.0123) == "p = 0.0123"


# ---- Part 3: correlation --------------------------------------------------
def test_rank_data_shares_ranks_between_ties():
    ranks = da.rank_data(np.array([10, 20, 20, 30, 5, 20.0]))
    assert ranks.tolist() == [2, 4, 4, 6, 1, 4]


def test_pearson_matches_numpy():
    data = da.make_business_data()
    x, y = data["visits"], data["revenue"]
    assert abs(da.pearson(x, y) - np.corrcoef(x, y)[0, 1]) < 1e-12


def test_spearman_is_one_for_any_increasing_curve():
    x = np.linspace(1, 10, 50)
    assert abs(da.spearman(x, np.exp(x)) - 1) < 1e-12
    assert da.pearson(x, np.exp(x)) < 0.99      # Pearson misses the curve
    assert abs(da.spearman(x, -x) + 1) < 1e-12


def test_correlation_matrix_is_symmetric_with_unit_diagonal():
    names, matrix = da.correlation_matrix(da.make_business_data(), "spearman")
    assert len(names) == 6
    assert np.allclose(matrix, matrix.T) and np.allclose(np.diag(matrix), 1)
    assert np.all(np.abs(matrix) <= 1 + 1e-12)


def test_correlation_input_validation():
    assert raises(ValueError, da.pearson, np.ones(5), np.arange(5.0))
    assert raises(ValueError, da.pearson, np.arange(3.0), np.arange(4.0))
    assert raises(ValueError, da.correlation_matrix, da.make_business_data(),
                  "kendall")
    two = {"a": np.arange(5.0), "b": np.arange(5.0) ** 2}
    assert raises(ValueError, da.correlation_matrix, two)


def test_everything_is_reproducible_with_fixed_seeds():
    first, second = da.make_ab_data(), da.make_ab_data()
    assert np.array_equal(first[0], second[0])
    assert math.isclose(da.make_regression_data()[1].sum(),
                        da.make_regression_data()[1].sum())


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASSED  {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
