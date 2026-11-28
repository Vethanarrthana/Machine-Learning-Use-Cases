"""Simple tests. Run with:  python test_demos.py   (or pytest)."""

import numpy as np

import matrix_factorization_demos as mf


def raises(error_type, func, *args):
    """Return True if func(*args) raises error_type."""
    try:
        func(*args)
    except error_type:
        return True
    return False


def test_dot_and_cosine():
    assert mf.dot_product([1, 2, 3], [4, 5, 6]) == 32
    assert abs(mf.cosine_similarity([1, 0], [0, 1])) < 1e-12
    assert abs(mf.cosine_similarity([1, 2], [2, 4]) - 1) < 1e-12


def test_vector_validation():
    assert raises(ValueError, mf.dot_product, [1, 2], [1, 2, 3])
    assert raises(ValueError, mf.cosine_similarity, [0, 0], [1, 2])


def test_matrix_multiply_matches_numpy():
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(4, 3)), rng.normal(size=(3, 5))
    assert np.allclose(mf.matrix_multiply(a, b), np.matmul(a, b))
    assert raises(ValueError, mf.matrix_multiply, a, a)


def test_inverse_and_singular_case():
    det, inverse = mf.safe_inverse([[4, 7], [2, 6]])
    assert abs(det - 10) < 1e-9
    assert np.allclose(np.array([[4, 7], [2, 6]]) @ inverse, np.eye(2))
    assert raises(mf.SingularMatrixError, mf.safe_inverse, [[1, 2], [2, 4]])
    assert raises(ValueError, mf.safe_inverse, [[1, 2, 3], [4, 5, 6]])


def test_svd_error_shrinks_with_rank():
    image = mf.make_image(size=60)
    u, s, vt = np.linalg.svd(image, full_matrices=False)
    errors = [mf.relative_error(image, mf.reconstruct(u, s, vt, k))
              for k in (1, 5, 20, 60)]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-10          # full rank = perfect copy
    assert raises(ValueError, mf.reconstruct, u, s, vt, 0)


def test_compression_ratio_formula():
    expected = 40000 / (20 * 401)
    assert abs(mf.compression_ratio((200, 200), 20) - expected) < 1e-9


def test_factorization_beats_baseline_and_validates():
    full = mf.make_ratings()
    train, test = mf.split_ratings(full)
    mean, p, q = mf.factorize(train, rank=2)
    pred = mf.predict(mean, p, q)
    baseline = np.full(full.shape, np.nanmean(train))
    assert mf.rmse(full, pred, test) < mf.rmse(full, baseline, test)
    assert p.shape == (10, 2) and q.shape == (8, 2)
    assert raises(ValueError, mf.factorize, train, 99)
    assert raises(ValueError, mf.factorize, np.full((3, 3), np.nan), 1)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASSED  {test.__name__}")
    print(f"\nAll {len(tests)} tests passed.")
