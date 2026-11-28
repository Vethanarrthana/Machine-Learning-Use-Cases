import os
from typing import List, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")  # draw to files, so it works without a screen
import matplotlib.pyplot as plt  # noqa: E402

OUTPUT_DIR = "outputs"
IMAGE_RANKS = [5, 20, 50]
ERROR_TARGET = 0.10  # "good enough" relative error used for the trade-off


class SingularMatrixError(ValueError):
    """Raised when a matrix has no inverse (determinant is ~0)."""


# ==========================================================================
# PART 1 - vector and matrix basics 
# ==========================================================================
def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product of two 1-D vectors: sum of a[i] * b[i]."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("dot_product needs two 1-D vectors")
    if a.shape != b.shape:
        raise ValueError(f"length mismatch: {a.shape[0]} vs {b.shape[0]}")
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine of the angle between two vectors (1 = same direction)."""
    norm_a = dot_product(a, a) ** 0.5
    norm_b = dot_product(b, b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        raise ValueError("cosine similarity is undefined for a zero vector")
    return dot_product(a, b) / (norm_a * norm_b)


def matrix_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Multiply two matrices with three loops (row of A . column of B)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matrix_multiply needs two 2-D matrices")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"cannot multiply {a.shape} by {b.shape}")
    result = np.zeros((a.shape[0], b.shape[1]))
    for i in range(a.shape[0]):
        for j in range(b.shape[1]):
            for k in range(a.shape[1]):
                result[i, j] += a[i, k] * b[k, j]
    return result


def safe_inverse(matrix: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return (determinant, inverse); raise SingularMatrixError if none."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("only square matrices have an inverse")
    det = float(np.linalg.det(matrix))
    if abs(det) < 1e-10:
        raise SingularMatrixError(f"determinant is {det:.2g}: no inverse")
    return det, np.linalg.inv(matrix)


def demo_basics() -> None:
    """Show the hand-written functions and check them against NumPy."""
    print("=== PART 1: vector and matrix basics ===")
    u, v = np.array([1, 2, 3]), np.array([4, 5, 6])
    print(f"dot_product      = {dot_product(u, v)}  "
          f"(np.dot = {np.dot(u, v)})")
    print(f"cosine_similarity= {cosine_similarity(u, v):.4f}  "
          f"(parallel vectors give 1.0: "
          f"{cosine_similarity(u, 2 * u):.1f})")

    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 10, (3, 4)), rng.integers(0, 10, (4, 2))
    ours, numpy_result = matrix_multiply(a, b), np.matmul(a, b)
    print(f"matrix_multiply matches np.matmul: "
          f"{np.allclose(ours, numpy_result)}")

    good = np.array([[4.0, 7.0], [2.0, 6.0]])
    det, inverse = safe_inverse(good)
    print(f"det = {det:.1f}, A @ inverse = identity: "
          f"{np.allclose(good @ inverse, np.eye(2))}")
    singular = np.array([[1.0, 2.0], [2.0, 4.0]])  # row 2 = 2 * row 1
    try:
        safe_inverse(singular)
    except SingularMatrixError as error:
        print(f"singular matrix handled -> {error}")


# ==========================================================================
# PART 2 - SVD image compression
# ==========================================================================
def make_image(size: int = 200, seed: int = 0) -> np.ndarray:
    """Build a grayscale test image (values 0..1) from simple shapes."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    image = 0.3 * x + 0.2 * y                               # smooth gradient
    image += 0.4 * (((x - 0.5) ** 2 + (y - 0.5) ** 2) < 0.08)  # circle
    image += 0.25 * (np.abs(x - y) < 0.05)                  # diagonal stripe
    image[int(0.7 * size):int(0.85 * size),
          int(0.1 * size):int(0.4 * size)] += 0.3           # rectangle
    image += 0.02 * rng.standard_normal((size, size))       # light noise
    return np.clip(image, 0, 1)


def reconstruct(u: np.ndarray, s: np.ndarray, vt: np.ndarray,
                rank: int) -> np.ndarray:
    """Rebuild the image from only the top `rank` singular values."""
    if not 1 <= rank <= len(s):
        raise ValueError(f"rank must be between 1 and {len(s)}")
    return (u[:, :rank] * s[:rank]) @ vt[:rank, :]


def relative_error(original: np.ndarray, approx: np.ndarray) -> float:
    """Frobenius-norm error as a fraction of the image's own size."""
    return float(np.linalg.norm(original - approx)
                 / np.linalg.norm(original))


def compression_ratio(shape: Tuple[int, int], rank: int) -> float:
    """Pixels in the image / numbers stored (U columns, S, Vt rows)."""
    rows, cols = shape
    return rows * cols / (rank * (rows + cols + 1))


def best_rank(errors: List[float], target: float) -> int:
    """Smallest rank (1-based) whose error is at or below the target."""
    for rank, error in enumerate(errors, start=1):
        if error <= target:
            return rank
    return len(errors)


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a figure into the output folder and close it."""
    fig.savefig(os.path.join(OUTPUT_DIR, name), bbox_inches="tight")
    plt.close(fig)


def plot_image_results(image, results, ratios, errors, chosen) -> None:
    """Save the reconstruction grid and the trade-off plots."""
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(14, 4.4))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Original")
    for ax, (rank, approx, err, ratio) in zip(axes[1:], results):
        ax.imshow(approx, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Rank {rank}\nerror {err:.1%}, {ratio:.1f}x smaller")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    save_figure(fig, "image_reconstructions.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ratios, np.array(errors) * 100, "-o", markersize=3)
    ax.plot(ratios[chosen - 1], errors[chosen - 1] * 100, "r*",
            markersize=15, label=f"best trade-off (rank {chosen})")
    ax.axvline(1, color="gray", linestyle="--", label="break-even (1x)")
    ax.set_xscale("log")
    ax.set_xlabel("Compression ratio (higher = smaller file)")
    ax.set_ylabel("Reconstruction error (%)")
    ax.set_title("Compression ratio vs error")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "compression_vs_error.png")


def demo_image() -> None:
    """Compress the image at several ranks and report the trade-off."""
    print("\n=== PART 2: SVD image compression ===")
    image = make_image()
    u, s, vt = np.linalg.svd(image, full_matrices=False)
    # U columns = vertical patterns, s = how important each pattern is,
    # Vt rows = horizontal patterns. Keeping the top few is the compression.
    all_errors = [relative_error(image, reconstruct(u, s, vt, k))
                  for k in range(1, len(s) + 1)]
    all_ratios = [compression_ratio(image.shape, k)
                  for k in range(1, len(s) + 1)]

    results = []
    print(f"Image size {image.shape}, {image.size} numbers")
    print("rank | error  | energy kept | compression ratio")
    for rank in IMAGE_RANKS:
        approx = reconstruct(u, s, vt, rank)
        error = all_errors[rank - 1]
        energy = float((s[:rank] ** 2).sum() / (s ** 2).sum())
        ratio = all_ratios[rank - 1]
        results.append((rank, approx, error, ratio))
        print(f"{rank:4d} | {error:5.1%} | {energy:10.1%}  | {ratio:6.1f}x")

    chosen = best_rank(all_errors, ERROR_TARGET)
    print(f"\nBest trade-off: rank {chosen} gives {all_errors[chosen - 1]:.1%}"
          f" error with {all_ratios[chosen - 1]:.1f}x compression.")
    print("Comment: error drops quickly for the first few ranks, then "
          "flattens (the rest is mostly noise), so a small rank keeps the "
          "picture while storing far fewer numbers.")
    plot_image_results(image, results, all_ratios, all_errors, chosen)


# ==========================================================================
# PART 3 - low-rank factorization of a user-item rating matrix
# ==========================================================================
def make_ratings(n_users: int = 10, n_items: int = 8, hidden: int = 2,
                 seed: int = 1) -> np.ndarray:
    """Create full 1-5 ratings driven by `hidden` taste dimensions."""
    rng = np.random.default_rng(seed)
    users = rng.standard_normal((n_users, hidden))
    items = rng.standard_normal((n_items, hidden))
    raw = 3 + 0.9 * users @ items.T + 0.2 * rng.standard_normal(
        (n_users, n_items))
    return np.clip(np.round(raw * 2) / 2, 1, 5)  # half-star ratings


def split_ratings(full: np.ndarray, missing_frac: float = 0.2,
                  test_frac: float = 0.15,
                  seed: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Hide some ratings: 'missing' (to predict) and 'test' (to score).

    Returns (train_matrix, test_mask).  The train matrix has NaN wherever
    a rating is missing or held out.
    """
    if not 0 < missing_frac + test_frac < 1:
        raise ValueError("missing_frac + test_frac must be between 0 and 1")
    rng = np.random.default_rng(seed)
    order = rng.permutation(full.size)
    n_missing = round(missing_frac * full.size)
    n_test = round(test_frac * full.size)
    hidden = np.zeros(full.size, dtype=bool)
    hidden[order[:n_missing + n_test]] = True
    test = np.zeros(full.size, dtype=bool)
    test[order[n_missing:n_missing + n_test]] = True
    train = np.where(hidden.reshape(full.shape), np.nan, full)
    return train, test.reshape(full.shape)


def factorize(ratings: np.ndarray, rank: int, reg: float = 0.5,
              lr: float = 0.02, steps: int = 3000,
              seed: int = 0) -> Tuple[float, np.ndarray, np.ndarray]:
    """Learn P (users x rank) and Q (items x rank) from known ratings.

    P row  = how much each user likes each hidden 'taste'.
    Q row  = how much each item has of each hidden 'taste'.
    predicted rating = average + P[user] . Q[item]
    Only known ratings are used; `reg` keeps the factors small so the
    model does not just memorise the few ratings it sees.
    """
    ratings = np.asarray(ratings, dtype=float)
    if ratings.ndim != 2:
        raise ValueError("ratings must be a 2-D matrix")
    if not 1 <= rank <= min(ratings.shape):
        raise ValueError(f"rank must be between 1 and {min(ratings.shape)}")
    known = ~np.isnan(ratings)
    if known.sum() == 0:
        raise ValueError("no known ratings to learn from")

    mean = float(ratings[known].mean())
    target = np.where(known, ratings - mean, 0.0)
    rng = np.random.default_rng(seed)
    p = 0.1 * rng.standard_normal((ratings.shape[0], rank))
    q = 0.1 * rng.standard_normal((ratings.shape[1], rank))
    for _ in range(steps):
        error = known * (target - p @ q.T)   # error on known entries only
        grad_p = error @ q - reg * p
        grad_q = error.T @ p - reg * q
        p, q = p + lr * grad_p, q + lr * grad_q
    return mean, p, q


def predict(mean: float, p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Predicted rating for every user-item pair, kept within 1..5."""
    return np.clip(mean + p @ q.T, 1, 5)


def rmse(truth: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    """Root-mean-square error on the entries selected by `mask`."""
    if not mask.any():
        raise ValueError("mask selects no entries")
    return float(np.sqrt(np.mean((truth[mask] - pred[mask]) ** 2)))


def plot_ratings(train: np.ndarray, filled: np.ndarray) -> None:
    """Save side-by-side heatmaps: known ratings vs completed matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, data, title in zip(
            axes, [train, filled],
            ["Known ratings (blank = missing)", "After filling gaps"]):
        image = ax.imshow(np.ma.masked_invalid(data), cmap="viridis",
                          vmin=1, vmax=5)
        ax.set_title(title)
        ax.set_xlabel("Item")
        ax.set_ylabel("User")
    fig.colorbar(image, ax=axes, shrink=0.8, label="Rating")
    save_figure(fig, "ratings_matrix.png")


def demo_recommender() -> None:
    """Fill missing ratings and measure error on held-out ratings."""
    print("\n=== PART 3: low-rank recommender ===")
    full = make_ratings()
    train, test = split_ratings(full)
    known = ~np.isnan(train)
    print(f"{full.shape[0]} users x {full.shape[1]} items: "
          f"{known.sum()} known, {test.sum()} held out for testing, "
          f"{(~known).sum() - test.sum()} truly missing")

    baseline = np.full(full.shape, np.nanmean(train))
    print(f"Baseline (always predict the average) held-out RMSE: "
          f"{rmse(full, baseline, test):.3f}")
    print("rank | train RMSE | held-out RMSE")
    for rank in [1, 2, 3, 4]:
        mean, p, q = factorize(train, rank)
        pred = predict(mean, p, q)
        print(f"{rank:4d} | {rmse(full, pred, known):10.3f} | "
              f"{rmse(full, pred, test):13.3f}")

    mean, p, q = factorize(train, rank=2)
    pred = predict(mean, p, q)
    filled = np.where(known, train, np.round(pred * 2) / 2)
    np.set_printoptions(linewidth=120)
    print("\nRatings with gaps filled by the model (rank 2; blanks and "
          "held-out entries are predictions):")
    print(filled)
    unrated = np.where(~known[0])[0]
    top = unrated[np.argsort(-pred[0, unrated])][:2]
    print(f"Recommend to user 0 (not yet rated): items {top.tolist()}")
    plot_ratings(train, filled)


# ==========================================================================
def main() -> None:
    """Run all three demos."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    try:
        demo_basics()
        demo_image()
        demo_recommender()
    except (ValueError, OSError) as error:
        print(f"Demo stopped: {error}")
        return
    print(f"\nPlots saved in the '{OUTPUT_DIR}' folder.")


if __name__ == "__main__":
    main()
