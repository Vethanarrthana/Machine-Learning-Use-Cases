import math
import os
from typing import Dict, List, NamedTuple, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw to files, so it works without a screen
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT_DIR = "outputs"
ALPHA = 0.05  # significance level used for the A/B test


# ==========================================================================
# PART 1 - gradient descent for linear regression
# ==========================================================================
# Model:   y_hat_i = w * x_i + b
# Loss:    L(w, b) = (1/n) * sum_i (y_hat_i - y_i)^2   (mean squared error)
#
# Partial derivatives (chain rule, with e_i = w*x_i + b - y_i):
#   dL/dw = (1/n) * sum_i 2 * e_i * d(e_i)/dw = (2/n) * sum_i e_i * x_i
#   dL/db = (1/n) * sum_i 2 * e_i * d(e_i)/db = (2/n) * sum_i e_i
#
# Update rule (move downhill, learning rate alpha):
#   w <- w - alpha * dL/dw        b <- b - alpha * dL/db
# ==========================================================================
class GDResult(NamedTuple):
    """What gradient descent returns."""

    w: float
    b: float
    losses: List[float]   # loss before training and after every step
    diverged: bool        # True if the loss blew up and we stopped early


def make_regression_data(n: int = 100, seed: int = 42, true_w: float = 3.5,
                         true_b: float = 7.0,
                         noise: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
    """Create x (e.g. ad spend) and y = true_w * x + true_b + noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 10, n)
    y = true_w * x + true_b + rng.normal(0, noise, n)
    return x, y


def validate_xy(x: np.ndarray, y: np.ndarray) -> None:
    """Raise ValueError if x and y cannot be used for a regression."""
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1-D arrays")
    if len(x) != len(y):
        raise ValueError(f"x has {len(x)} values but y has {len(y)}")
    if len(x) < 2:
        raise ValueError("need at least 2 data points")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must not contain NaN or infinity")
    if np.std(x) == 0:
        raise ValueError("x is constant, so no slope can be fitted")


def mse_loss(w: float, b: float, x: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error of the line w*x + b."""
    return float(np.mean((w * x + b - y) ** 2))


def gradients(w: float, b: float, x: np.ndarray,
              y: np.ndarray) -> Tuple[float, float]:
    """Analytic partial derivatives (dL/dw, dL/db) derived above."""
    error = w * x + b - y
    return float(2 * np.mean(error * x)), float(2 * np.mean(error))


def numerical_gradients(w: float, b: float, x: np.ndarray, y: np.ndarray,
                        eps: float = 1e-6) -> Tuple[float, float]:
    """Gradient estimated with finite differences, to check our maths."""
    dw = (mse_loss(w + eps, b, x, y) - mse_loss(w - eps, b, x, y)) / (2 * eps)
    db = (mse_loss(w, b + eps, x, y) - mse_loss(w, b - eps, x, y)) / (2 * eps)
    return dw, db


def gradient_descent(x: np.ndarray, y: np.ndarray, lr: float,
                     n_iters: int = 200) -> GDResult:
    """Fit y = w*x + b by repeatedly stepping against the gradient."""
    validate_xy(x, y)
    if lr <= 0:
        raise ValueError("learning rate must be positive")
    if n_iters < 1:
        raise ValueError("n_iters must be at least 1")
    w, b = 0.0, 0.0
    losses = [mse_loss(w, b, x, y)]
    for _ in range(n_iters):
        dw, db = gradients(w, b, x, y)
        w, b = w - lr * dw, b - lr * db
        loss = mse_loss(w, b, x, y)
        losses.append(loss)
        if not math.isfinite(loss) or loss > 1e15:
            return GDResult(w, b, losses, diverged=True)
    return GDResult(w, b, losses, diverged=False)


def standardize(x: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Rescale x to mean 0 and spread 1 (makes one learning rate suit all)."""
    mean, std = float(np.mean(x)), float(np.std(x))
    if std == 0:
        raise ValueError("cannot standardize a constant column")
    return (x - mean) / std, mean, std


def to_original_scale(w_z: float, b_z: float, mean: float,
                      std: float) -> Tuple[float, float]:
    """Convert a line fitted on standardized x back to the original x."""
    return w_z / std, b_z - w_z * mean / std


def r_squared(y: np.ndarray, pred: np.ndarray) -> float:
    """Share of the variation in y that the line explains (1 = perfect)."""
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1 - ss_res / ss_tot


def steps_to_converge(losses: List[float], best_loss: float,
                      tol: float = 0.01) -> str:
    """First iteration where loss is within `tol` of the best possible."""
    for step, loss in enumerate(losses):
        if loss - best_loss < tol:
            return str(step)
    return "never"


def plot_regression(x, y, w, b, true_w, true_b) -> None:
    """Save the data with the fitted line."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(x, y, s=14, alpha=0.6, label="data")
    line_x = np.array([x.min(), x.max()])
    ax.plot(line_x, w * line_x + b, "r", linewidth=2,
            label=f"gradient descent: y = {w:.2f}x + {b:.2f}")
    ax.plot(line_x, true_w * line_x + true_b, "k--", linewidth=1,
            label=f"true line: y = {true_w}x + {true_b}")
    ax.set_xlabel("x (e.g. ad spend)")
    ax.set_ylabel("y (e.g. sales)")
    ax.set_title("Linear regression fitted by gradient descent")
    ax.legend()
    save_figure(fig, "regression_fit.png")


def plot_loss_curves(runs: List[Tuple[float, str, GDResult]]) -> None:
    """Save loss versus iteration for every learning rate."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for lr, label, result in runs:
        suffix = " (diverged)" if result.diverged else ""
        ax.plot(result.losses, label=f"lr={lr} ({label}){suffix}")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss (MSE, log scale)")
    ax.set_title("Loss vs iteration for different learning rates")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, "loss_vs_iteration.png")


def compare_learning_rates(x_z: np.ndarray, y: np.ndarray,
                           best_loss: float) -> List[Tuple[float, str,
                                                           GDResult]]:
    """Run gradient descent with several learning rates and print a table."""
    rates = [(0.001, "too small"), (0.1, "good"), (0.3, "faster"),
             (1.05, "too large")]
    print("\nLearning-rate comparison (200 steps, x standardized):")
    print("lr     | verdict   | final loss   | steps to near-best")
    runs = []
    for lr, label in rates:
        result = gradient_descent(x_z, y, lr, n_iters=200)
        runs.append((lr, label, result))
        final = "DIVERGED" if result.diverged else f"{result.losses[-1]:.4f}"
        steps = steps_to_converge(result.losses, best_loss)
        print(f"{lr:<6} | {label:<9} | {final:>12} | {steps}")
    return runs


def report_polyfit_check(x: np.ndarray, y: np.ndarray, w: float, b: float,
                         true_w: float, true_b: float) -> None:
    """Compare our fitted line with np.polyfit and the true values."""
    poly_w, poly_b = np.polyfit(x, y, 1)
    print("\nCheck against np.polyfit (lr=0.1 run):")
    print("             slope    intercept")
    print(f"gradient d.  {w:7.4f}  {b:8.4f}")
    print(f"np.polyfit   {poly_w:7.4f}  {poly_b:8.4f}")
    print(f"true values  {true_w:7.4f}  {true_b:8.4f}")
    print(f"max difference from polyfit: "
          f"{max(abs(w - poly_w), abs(b - poly_b)):.2e}")
    print(f"R-squared = {r_squared(y, w * x + b):.4f}, "
          f"RMSE = {math.sqrt(mse_loss(w, b, x, y)):.3f}")


def demo_gradient_descent() -> None:
    """Run gradient descent, compare learning rates, check vs polyfit."""
    print("=== PART 1: gradient descent for linear regression ===")
    true_w, true_b = 3.5, 7.0
    x, y = make_regression_data(true_w=true_w, true_b=true_b)
    print(f"Data: {len(x)} points, true line y = {true_w}x + {true_b} "
          f"plus noise (seed 42)")

    num = numerical_gradients(0.5, 0.5, x, y)
    ana = gradients(0.5, 0.5, x, y)
    diff = max(abs(a - n) for a, n in zip(ana, num))
    print(f"Gradient check: analytic {ana[0]:.4f}, {ana[1]:.4f} vs numeric "
          f"{num[0]:.4f}, {num[1]:.4f} (max difference {diff:.1e})")

    x_z, mean, std = standardize(x)
    best_loss = mse_loss(*np.polyfit(x, y, 1), x, y)
    runs = compare_learning_rates(x_z, y, best_loss)
    w, b = to_original_scale(runs[1][2].w, runs[1][2].b, mean, std)
    report_polyfit_check(x, y, w, b, true_w, true_b)
    print("Reading: lr=0.001 is too small (still far from the answer after "
          "200 steps), lr=0.1 is smooth and reliable, lr=0.3 is faster, "
          "lr=1.05 is too large (each step overshoots the minimum and the "
          "loss explodes).")
    plot_loss_curves(runs)
    plot_regression(x, y, w, b, true_w, true_b)


# ==========================================================================
# PART 2 - A/B test on a conversion rate
# ==========================================================================
def format_p(p_value: float, floor: float = 0.0001) -> str:
    """Write a p-value for humans: tiny values become 'p < 0.0001'."""
    return f"p < {floor}" if p_value < floor else f"p = {p_value:.4f}"


def make_ab_data(n_a: int = 5000, n_b: int = 5000, rate_a: float = 0.10,
                 rate_b: float = 0.115,
                 seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate visitors: 1 = converted, 0 = did not (control A, variant B)."""
    rng = np.random.default_rng(seed)
    return rng.binomial(1, rate_a, n_a), rng.binomial(1, rate_b, n_b)


def validate_counts(conversions: int, n: int) -> None:
    """Raise ValueError for impossible visitor / conversion counts."""
    if n <= 0:
        raise ValueError("number of visitors must be positive")
    if not 0 <= conversions <= n:
        raise ValueError(f"conversions ({conversions}) must be between 0 "
                         f"and visitors ({n})")


def normal_cdf(z: float) -> float:
    """Probability that a standard normal value is below z."""
    return 0.5 * math.erfc(-z / math.sqrt(2))


def z_critical(confidence: float = 0.95) -> float:
    """z value that leaves (1 - confidence)/2 in each tail (bisection)."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    target = 0.5 + confidence / 2
    low, high = 0.0, 10.0
    for _ in range(80):
        mid = (low + high) / 2
        low, high = (mid, high) if normal_cdf(mid) < target else (low, mid)
    return (low + high) / 2


def two_proportion_z_test(conv_a: int, n_a: int, conv_b: int, n_b: int,
                          confidence: float = 0.95) -> Dict[str, float]:
    """Two-sided z-test that the two conversion rates are equal.

    H0: p_B - p_A = 0      H1: p_B - p_A != 0
    Under H0 both groups share one rate, so the standard error uses the
    pooled rate.  The confidence interval uses each group's own rate.
    """
    validate_counts(conv_a, n_a)
    validate_counts(conv_b, n_b)
    rate_a, rate_b = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    for count, size in ((conv_a, n_a), (conv_b, n_b)):
        if min(count, size - count) < 10:
            raise ValueError("too few conversions or non-conversions for a "
                             "z-test (need at least 10 of each)")
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (rate_b - rate_a) / se_pooled
    se_diff = math.sqrt(rate_a * (1 - rate_a) / n_a
                        + rate_b * (1 - rate_b) / n_b)
    margin = z_critical(confidence) * se_diff
    return {"rate_a": rate_a, "rate_b": rate_b, "diff": rate_b - rate_a,
            "relative_lift": (rate_b - rate_a) / rate_a if rate_a else
            float("nan"), "z": z, "p_value": math.erfc(abs(z) / math.sqrt(2)),
            "ci_low": rate_b - rate_a - margin,
            "ci_high": rate_b - rate_a + margin}


def permutation_p_value(conv_a: int, n_a: int, conv_b: int, n_b: int,
                        sims: int = 20000, seed: int = 0) -> float:
    """Cross-check: shuffle visitors between groups many times.

    If A and B really were the same, the number of converters landing in A
    follows a hypergeometric distribution, so we can simulate it directly.
    """
    total_conv = conv_a + conv_b
    observed = abs(conv_b / n_b - conv_a / n_a)
    rng = np.random.default_rng(seed)
    sim_a = rng.hypergeometric(total_conv, n_a + n_b - total_conv, n_a, sims)
    sim_b = total_conv - sim_a
    sim_diff = np.abs(sim_b / n_b - sim_a / n_a)
    return float(np.mean(sim_diff >= observed - 1e-12))


def business_conclusion(result: Dict[str, float], alpha: float = ALPHA) -> str:
    """Turn the test result into a plain-language recommendation."""
    diff_pp = result["diff"] * 100
    low_pp, high_pp = result["ci_low"] * 100, result["ci_high"] * 100
    if result["p_value"] < alpha and result["diff"] > 0:
        return (f"Variant B is better. Its conversion rate is "
                f"{diff_pp:.2f} percentage points higher "
                f"({result['relative_lift']:.1%} relative lift; 95% CI "
                f"{low_pp:.2f} to {high_pp:.2f} points). Because p < "
                f"{alpha}, this is unlikely to be luck: roll out B.")
    if result["p_value"] < alpha:
        return (f"Variant B is worse ({diff_pp:.2f} points). Do not roll "
                f"it out.")
    return (f"No clear difference (p >= {alpha}; 95% CI {low_pp:.2f} to "
            f"{high_pp:.2f} points includes 0). This does not prove B is "
            f"equal to A: keep testing with more visitors before deciding.")


def plot_ab(result: Dict[str, float], n_a: int, n_b: int) -> None:
    """Save a bar chart of the two conversion rates with 95% intervals."""
    z = z_critical(0.95)
    rates = [result["rate_a"], result["rate_b"]]
    sizes = (n_a, n_b)
    errors = [z * math.sqrt(r * (1 - r) / n) for r, n in zip(rates, sizes)]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(["A (control)", "B (variant)"], [r * 100 for r in rates],
           yerr=[e * 100 for e in errors], capsize=8,
           color=["#7f7f7f", "#1f77b4"])
    ax.set_ylabel("Conversion rate (%)")
    ax.set_title(f"A/B test: {format_p(result['p_value'])}")
    save_figure(fig, "ab_test_rates.png")


def demo_ab_test() -> None:
    """Analyse the simulated A/B test end to end."""
    print("\n=== PART 2: A/B test on conversion rate ===")
    a, b = make_ab_data()
    conv_a, conv_b, n_a, n_b = int(a.sum()), int(b.sum()), len(a), len(b)
    print("Group        | visitors | conversions | rate    | std error")
    for name, conv, n in (("A (control)", conv_a, n_a),
                          ("B (variant)", conv_b, n_b)):
        rate = conv / n
        print(f"{name:<12} | {n:8d} | {conv:11d} | {rate:6.2%} | "
              f"{math.sqrt(rate * (1 - rate) / n):.4f}")

    print("\nTest: two-proportion z-test (outcome is yes/no, so we compare "
          "proportions)")
    print("H0 (null):        conversion rate of B = conversion rate of A")
    print("H1 (alternative): conversion rate of B != conversion rate of A "
          f"(two-sided), significance level alpha = {ALPHA}")
    result = two_proportion_z_test(conv_a, n_a, conv_b, n_b)
    perm_p = permutation_p_value(conv_a, n_a, conv_b, n_b)
    print(f"Difference (B - A) = {result['diff'] * 100:.2f} percentage points "
          f"(relative lift {result['relative_lift']:.1%})")
    print(f"z = {result['z']:.3f}, {format_p(result['p_value'])}")
    print(f"95% CI for the difference: {result['ci_low'] * 100:.2f} to "
          f"{result['ci_high'] * 100:.2f} points")
    print(f"Cross-check, permutation test (20,000 shuffles): "
          f"p = {perm_p:.5f}")
    significant = result["p_value"] < ALPHA
    decision = "reject H0" if significant else "fail to reject H0"
    print(f"Decision at alpha={ALPHA}: {decision}")
    print("\nBusiness conclusion:", business_conclusion(result))
    plot_ab(result, n_a, n_b)


# ==========================================================================
# PART 3 - correlation analysis
# ==========================================================================
def make_business_data(n: int = 200, seed: int = 11) -> Dict[str, np.ndarray]:
    """Simulate daily website data with known relationships."""
    rng = np.random.default_rng(seed)
    ad_spend = rng.uniform(1, 10, n)                          # $ thousands
    visits = 200 + 80 * ad_spend + rng.normal(0, 60, n)       # driven by ads
    load_time = rng.uniform(1, 5, n)                          # seconds
    revenue = 4 * visits - 150 * load_time + rng.normal(0, 300, n)
    tickets = 0.05 * visits + rng.normal(0, 5, n)        # grows with traffic
    brand_searches = np.exp(0.4 * ad_spend) + rng.normal(0, 3, n)  # curved
    return {"ad_spend": ad_spend, "visits": visits, "load_time": load_time,
            "revenue": revenue, "support_tickets": tickets,
            "brand_searches": brand_searches}


def rank_data(values: np.ndarray) -> np.ndarray:
    """Ranks starting at 1; tied values share the average of their ranks."""
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values))
    start = 0
    while start < len(values):
        end = start
        while (end + 1 < len(values)
               and sorted_values[end + 1] == sorted_values[start]):
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation: covariance divided by both spreads (-1 to 1)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("need two 1-D arrays of the same length")
    if len(a) < 2:
        raise ValueError("need at least 2 observations")
    da, db = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float(np.sum(da ** 2) * np.sum(db ** 2)))
    if denominator == 0:
        raise ValueError("a column is constant, correlation is undefined")
    return float(np.sum(da * db) / denominator)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation: Pearson on the ranks (catches curved trends)."""
    return pearson(rank_data(np.asarray(a, dtype=float)),
                   rank_data(np.asarray(b, dtype=float)))


def correlation_matrix(
        data: Dict[str, np.ndarray],
        method: str = "pearson") -> Tuple[List[str], np.ndarray]:
    """Correlation of every pair of columns."""
    functions = {"pearson": pearson, "spearman": spearman}
    if method not in functions:
        raise ValueError(f"method must be one of {sorted(functions)}")
    if len(data) < 3:
        raise ValueError("need at least 3 variables")
    names = list(data)
    matrix = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            value = functions[method](data[names[i]], data[names[j]])
            matrix[i, j] = matrix[j, i] = value
    return names, matrix


def strongest_pairs(names: List[str], matrix: np.ndarray,
                    top: int = 4) -> List[Tuple[str, str, float]]:
    """The pairs with the largest absolute correlation."""
    pairs = [(names[i], names[j], matrix[i, j])
             for i in range(len(names)) for j in range(i + 1, len(names))]
    return sorted(pairs, key=lambda p: -abs(p[2]))[:top]


def plot_heatmaps(names: List[str], pearson_m: np.ndarray,
                  spearman_m: np.ndarray) -> None:
    """Save the Pearson and Spearman heatmaps side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, matrix, title in zip(axes, (pearson_m, spearman_m),
                                 ("Pearson (straight-line)",
                                  "Spearman (rank / any steady trend)")):
        image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.set_yticklabels(names)
        ax.set_title(title)
        for i in range(len(names)):
            for j in range(len(names)):
                color = "white" if abs(matrix[i, j]) > 0.8 else "black"
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center",
                        va="center", fontsize=8, color=color)
    axes[1].tick_params(labelleft=False)  # row names only on the left panel
    fig.colorbar(image, ax=axes, shrink=0.8, label="Correlation")
    save_figure(fig, "correlation_heatmaps.png", tight=False)


def demo_correlation() -> None:
    """Compute, print and plot the correlations."""
    print("\n=== PART 3: correlation analysis ===")
    data = make_business_data()
    names, pearson_m = correlation_matrix(data, "pearson")
    _, spearman_m = correlation_matrix(data, "spearman")
    numpy_m = np.corrcoef(np.vstack([data[n] for n in names]))
    print(f"{len(names)} variables, {len(data[names[0]])} days each. "
          f"Max difference from np.corrcoef: "
          f"{np.abs(pearson_m - numpy_m).max():.1e}")
    np.set_printoptions(precision=2, suppress=True, linewidth=120)
    print("Variables:", names)
    print("Pearson matrix:\n", pearson_m)
    print("Spearman matrix:\n", spearman_m)
    print("Strongest relationships (Pearson):")
    for a, b, r in strongest_pairs(names, pearson_m):
        print(f"  {a} vs {b}: r = {r:+.2f}")
    i, j = names.index("ad_spend"), names.index("brand_searches")
    print(f"Pearson vs Spearman: ad_spend vs brand_searches is curved, so "
          f"Pearson = {pearson_m[i, j]:.2f} but Spearman = "
          f"{spearman_m[i, j]:.2f}.")
    t, r = names.index("support_tickets"), names.index("revenue")
    print(f"NOTE - correlation is not causation: support_tickets and revenue "
          f"correlate (r = {pearson_m[t, r]:+.2f}), but tickets do not create "
          f"revenue. Both simply rise when traffic (visits) rises, a hidden "
          f"'common cause'. Reducing tickets would not raise revenue.")
    plot_heatmaps(names, pearson_m, spearman_m)


# ==========================================================================
def save_figure(fig: plt.Figure, name: str, tight: bool = True) -> None:
    """Save a figure into the output folder and close it."""
    if tight:
        fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, name), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run all three parts."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        demo_gradient_descent()
        demo_ab_test()
        demo_correlation()
    except (ValueError, OSError) as error:
        print(f"Analysis stopped: {error}")
        return
    print(f"\nPlots saved in the '{OUTPUT_DIR}' folder.")


if __name__ == "__main__":
    main()
