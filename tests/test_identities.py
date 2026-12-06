"""The identities of Section 3 of the paper, by Monte Carlo with a fixed seed (brief of 29 Nov, block 4, item 3).

A centroid is the weighted mean c = sum_i w_i x_i of r independent rows x_i ~ N(mu, Sigma), with fixed weights
normalised to sum 1, so that m = 1 / sum_i w_i^2 is the Kish size of eq. (kish). Checked, each to four standard
errors of the Monte Carlo mean:
  1. for a new row x independent of c:          E|x - c|^2 = tr Sigma (1 + 1/m)               (eq. (bias), averaged)
  2. the factor m / (m + 1) brings it back:     E[m/(m+1) |x - c|^2] = tr Sigma
  3. for a row already in the centroid, x = x_1 with normalised weight a = w_1:
                                                E|x_1 - c|^2 = tr Sigma (1 + 1/m - 2a)
"""
import numpy as np

R = 200_000          # Monte Carlo replicates
D = 5


def _draws():
    rng = np.random.default_rng(29)
    lam = np.array([3.0, 2.0, 1.0, 0.5, 0.25])
    rot = np.linalg.qr(rng.standard_normal((D, D)))[0]
    root = rot * np.sqrt(lam)                         # Sigma = root root^T, tr Sigma = sum(lam)
    mu = rng.standard_normal(D)
    w = rng.uniform(0.2, 1.0, 12)
    w = np.sort(w / w.sum())[::-1]                    # w_1 the largest weight
    m = 1.0 / np.sum(w ** 2)
    X = mu + rng.standard_normal((R, len(w), D)) @ root.T
    c = np.einsum('i,rid->rd', w, X)
    xnew = mu + rng.standard_normal((R, D)) @ root.T
    return lam.sum(), m, w, X, c, xnew


def _within(sample, theory, label):
    mean, se = float(sample.mean()), float(sample.std(ddof=1) / np.sqrt(len(sample)))
    z = (mean - theory) / se
    print(f"{label}: Monte Carlo {mean:.5f} +- {se:.5f}, theory {theory:.5f}, z = {z:+.2f}")
    assert abs(z) <= 4, f"{label}: {z:+.2f} standard errors"


def test_new_row():
    tr, m, w, X, c, xnew = _draws()
    _within(np.sum((xnew - c) ** 2, axis=1), tr * (1 + 1 / m), 'new row, E|x - c|^2 = tr Sigma (1 + 1/m)')


def test_hartigan_factor():
    tr, m, w, X, c, xnew = _draws()
    _within(m / (m + 1) * np.sum((xnew - c) ** 2, axis=1), tr, 'factor m/(m+1) gives tr Sigma')


def test_row_in_centroid():
    tr, m, w, X, c, xnew = _draws()
    a = w[0]
    _within(np.sum((X[:, 0] - c) ** 2, axis=1), tr * (1 + 1 / m - 2 * a), 'row in the centroid, tr Sigma (1 + 1/m - 2a)')
