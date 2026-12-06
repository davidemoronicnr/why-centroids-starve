"""The Kish recursion of at_scale/gpu_driver.py against explicit per-row weights (brief of 29 Nov, block 4, item 1).

The code tested is that of the runs: kish_start, kish_update, kish_split and kish_weight, read from
at_scale/gpu_driver.py and executed alone (with torch, on the CPU).

What is simulated. Six centroids follow the moving average of e-means: at update t, with step a_t from the library's
cosine schedule (alpha0 0.36, floor 0.1 alpha0, 48 updates), each existing row of a centroid has its weight multiplied
by (1 - a_t) and each of the n_j rows of the batch enters with weight a_t. The mass is N_j = sum of the weights, as the
library's N_j <- (1 - a) N_j + a n_j; the starting centroid is one row of weight N_j(0) = 2**-16, the library's initial
mass. Three revival splits happen along the way.

Convention at a split (stated, as the brief asks): the donor's rows are shared between donor and child with half
their weight each, so each keeps half the donor's N and a quarter of its Q, and both keep the donor's m. This is what
the library does to N (it halves the donor's mass for both) and what gpu_driver does to Q.

Pass: m = N^2 / Q from the recursion equals (sum w)^2 / sum w^2 of the explicit weights to 1e-9 relative, at every
update, for every centroid; and kish_weight returns m / (m + 1) with m floored at 1.
"""
import math
import random

from _helpers import ROOT, Skip, load_functions, need


def _functions():
    torch = need('torch')
    ns = {'torch': torch}
    return torch, load_functions(ROOT / 'at_scale' / 'gpu_driver.py',
                                 ['kish_start', 'kish_update', 'kish_split', 'kish_weight'], ns)


def _alpha(alpha0, step, total):
    """The library's cosine schedule (faiss.contrib.e_means.base._scheduled_alpha, floor 0.1 alpha0), restated."""
    return alpha0 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))


def test_kish_recursion_matches_explicit_weights():
    torch, (kish_start, kish_update, kish_split, kish_weight) = _functions()
    rng = random.Random(29)
    k, total, alpha0 = 6, 48, 0.36
    splits = {7: (0, 5), 19: (2, 4), 33: (1, 3)}          # update -> (donor, child)
    w = [[2.0 ** -16] for _ in range(k)]                    # explicit weights per centroid
    N = torch.tensor([sum(v) for v in w], dtype=torch.float64)
    Q = kish_start(N)
    worst = 0.0
    for t in range(total):
        a = _alpha(alpha0, t, total)
        counts = [rng.choice([0, 0, 1, 2, 3, 5, 8]) for _ in range(k)]
        w = [[(1 - a) * x for x in v] + [a] * c for v, c in zip(w, counts)]
        N = (1 - a) * N + a * torch.tensor(counts, dtype=torch.float64)
        Q = kish_update(Q, a, torch.tensor(counts, dtype=torch.float64))
        if t in splits:
            src, tgt = splits[t]
            half = [x / 2 for x in w[src]]
            w[src], w[tgt] = half, list(half)
            N[src] = N[src] / 2
            N[tgt] = N[src]
            Q = kish_split(Q, torch.tensor([src]), torch.tensor([tgt]))
        for j in range(k):
            m_rec = float(N[j] ** 2 / Q[j])
            m_exp = sum(w[j]) ** 2 / sum(x * x for x in w[j])
            assert abs(sum(w[j]) - float(N[j])) <= 1e-12 * max(1.0, sum(w[j])), (t, j)
            worst = max(worst, abs(m_rec / m_exp - 1))
    assert worst <= 1e-9, f"largest relative difference {worst:.3e}"
    print(f"Kish recursion against explicit weights: largest relative difference {worst:.2e} over {total} updates, "
          f"{k} centroids, {len(splits)} splits")


def test_kish_weight_formula():
    torch, (kish_start, kish_update, kish_split, kish_weight) = _functions()
    N = torch.tensor([2.0 ** -16, 1.0, 4.0, 10.0], dtype=torch.float32)
    Q = torch.tensor([2.0 ** -32, 2.0, 1.0, 4.0], dtype=torch.float64)       # m = 1, 0.5 (floored to 1), 16, 25
    w = kish_weight(N, Q)
    want = [0.5, 0.5, 16 / 17, 25 / 26]
    assert w.dtype == torch.float32
    assert all(abs(float(a) - b) <= 1e-6 for a, b in zip(w, want)), (w, want)
