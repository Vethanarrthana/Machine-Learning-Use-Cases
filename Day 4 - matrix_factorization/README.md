# Use case

A retail company wants to understand how matrix factorization powers compression and recommendations. Using only NumPy (and Matplotlib for plots), build two small demos: 
(1) compress a grayscale image using SVD and 
(2) predict missing ratings in a small user-item matrix using low-rank factorization. Generate the image and the ratings matrix in code.

# Your solution must have

Vector and matrix basics done by your own functions: dot product, cosine similarity, matrix multiplication check against np.matmul, and a determinant/inverse example with a singular-matrix case handled.

SVD image compression for at least 3 ranks (for example 5, 20, 50): show the reconstructed images and the reconstruction error for each rank.

A plot of the compression ratio against reconstruction error, with a short comment on the best trade-off.

A low-rank factorization of a small user-item matrix (for example 10 x 8 with missing entries), filling the missing ratings, with the error on held-out known ratings.

Comments or markdown explaining in plain language what each factor matrix means.

A README with how to run and a sample output.

# Image Compression and Recommender with Matrix Factorization

Two small demos built with **only NumPy** (maths) and **Matplotlib** (plots).
The image and the ratings matrix are both generated in code, so nothing needs
to be downloaded.

1. **SVD image compression** - shrink a grayscale image by keeping only its
   most important patterns.
2. **Low-rank recommender** - predict missing user-item ratings.

## Files
| File | Purpose |
|---|---|
| `matrix_factorization_demos.py` | All code (3 parts) |
| `test_demos.py` | 7 simple tests (maths, validation, SVD, recommender) |
| `requirements.txt` | numpy, matplotlib, pytest |
| `sample_output.txt` | Real console output of one run |
| `outputs/` | The 3 plots the script saves |

## How to run
```bash
pip install -r requirements.txt
python matrix_factorization_demos.py   # runs everything, saves plots to outputs/
python test_demos.py                   # run tests (or: python -m pytest -q)
```
Plots are saved to files (no window opens), so it also works on a server.

## What is covered
| Requirement | Where |
|---|---|
| Own functions: dot product, cosine similarity, matrix multiply (checked against `np.matmul`) | `dot_product`, `cosine_similarity`, `matrix_multiply`, `demo_basics` |
| Determinant / inverse with singular matrix handled | `safe_inverse` raises `SingularMatrixError`; the demo catches it and prints a message |
| SVD compression at 3+ ranks (5, 20, 50) with images and error | `demo_image` -> `outputs/image_reconstructions.png` |
| Plot of compression ratio vs error + comment on best trade-off | `outputs/compression_vs_error.png`, comment printed in the output |
| Low-rank factorization of a 10 x 8 matrix with missing entries, filled, with held-out error | `demo_recommender` |
| Plain-language meaning of the factor matrices | docstrings and comments (also below) |
| Validation | wrong shapes, zero vectors, bad ranks, no known ratings all raise clear `ValueError`s |

## What the factor matrices mean (plain language)
**Image (SVD: image = U x S x Vt).**
- `U` columns: vertical building-block patterns of the picture.
- `S`: how important each pattern is (big = matters a lot, small = mostly noise).
- `Vt` rows: horizontal building-block patterns.
- Keeping only the top `k` patterns gives a close copy while storing far fewer
  numbers: `k x (rows + cols + 1)` instead of `rows x cols`.

**Ratings (rating ~ average + P x Q-transpose).**
- `P` (users x k): each row says how much that user likes each hidden "taste"
  (e.g. "action" vs "romance"). The model finds the tastes itself.
- `Q` (items x k): each row says how much of each taste that item has.
- Multiplying a user's row by an item's row gives a predicted rating, even for
  pairs nobody has rated. Only known ratings are used for learning, and a small
  penalty (`reg`) stops the model memorising the few ratings it sees.

## Sample output
`python matrix_factorization_demos.py` (real output):
```text
=== PART 1: vector and matrix basics ===
dot_product      = 32.0  (np.dot = 32)
cosine_similarity= 0.9746  (parallel vectors give 1.0: 1.0)
matrix_multiply matches np.matmul: True
det = 10.0, A @ inverse = identity: True
singular matrix handled -> determinant is 0: no inverse

=== PART 2: SVD image compression ===
Image size (200, 200), 40000 numbers
rank | error  | energy kept | compression ratio
   5 | 14.8% |      97.8%  |   20.0x
  20 |  7.8% |      99.4%  |    5.0x
  50 |  4.8% |      99.8%  |    2.0x

Best trade-off: rank 13 gives 9.8% error with 7.7x compression.
Comment: error drops quickly for the first few ranks, then flattens (the rest is mostly noise), so a small rank keeps the picture while storing far fewer numbers.

=== PART 3: low-rank recommender ===
10 users x 8 items: 52 known, 12 held out for testing, 16 truly missing
Baseline (always predict the average) held-out RMSE: 0.673
rank | train RMSE | held-out RMSE
   1 |      0.423 |         0.597
   2 |      0.200 |         0.474
   3 |      0.175 |         0.450
   4 |      0.163 |         0.461

Ratings with gaps filled by the model (rank 2; blanks and held-out entries are predictions):
[[2.5 4.  1.  2.5 3.  3.  3.5 3.5]
 [3.5 2.  4.5 3.  3.  2.5 3.  2.5]
 [3.  4.5 1.  2.5 3.5 3.  3.5 3.5]
 [3.  3.  3.  2.5 3.  1.5 4.5 3. ]
 [2.5 3.5 2.  3.  3.  3.5 3.  3.5]
 [3.  3.  2.  2.5 3.5 2.5 3.5 3. ]
 [3.  2.  5.  3.5 3.  3.  3.  2.5]
 [3.  3.  3.  2.5 3.  1.5 4.  3. ]
 [3.  3.  3.  3.  3.  3.5 2.5 3. ]
 [3.5 2.  5.  3.  3.  2.  3.5 2.5]]
Recommend to user 0 (not yet rated): items [7, 6]

Plots saved in the 'outputs' folder.
```
(The filled matrix above is copied exactly from `sample_output.txt`.)

## Reading the results
- **Best trade-off (images):** error falls fast for the first ~10 ranks, then
  flattens because the remaining patterns are mostly the added noise. Rank 13
  (smallest rank with error <= 10%) keeps the picture clearly recognisable
  with 7.7x fewer numbers. Rank 50 is only 2x smaller; at very high ranks the
  ratio drops below 1x (more numbers than pixels), shown by the dashed line.
- **Recommender:** on the 12 held-out ratings, rank 2 gets RMSE 0.474 versus
  0.673 for "always predict the average". Rank 2 matches the 2 hidden taste
  dimensions the data was generated from; rank 3 is similar. With only 52 known
  ratings, exact numbers change if the random split changes, so the point is
  the clear gain over the baseline, not the third decimal.
- Train error keeps falling as rank grows but held-out error stops improving
  after rank 2-3: a sign of starting to memorise.
