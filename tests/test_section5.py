"""Section 5 of the paper in float64 on small instances (brief of 29 Nov, block 4, item 4).

F(C) is the mean over the rows of the squared distance to the nearest centroid, as in the paper.
  1. Lemma 1 and eq. (delta): F(C \\ j) - F(C) equals the deletion cost delta_j (the mean over all rows of the gap
     between second-nearest and nearest squared distance, summed over the rows of j) and is >= 0; moving c_j anywhere
     keeps F <= F(C) + delta_j (part i); F does not rise on the segment from C to its Lloyd update (part ii).
  2. The example behind the remark on ties in Section 5.1 (the audit's, not printed in the paper): the rows -1, 0, 1,
     k = 2. The minima {-1 | 0, 1} and {-1, 0 | 1} have F = 1/6; the symmetric codebook (-2/3, 2/3) is a saddle at
     F = 2/9, and the two minima merge at 2/9 in the sublevel-set filtration (computed on a grid).
  3. The certificate against the exact one-dimensional merge tree on the cases of the first data set of
     probes/probe12b_certificate_toy.py (part 2, k = 5, n = 60): the certified levels F0 + b and F0 + b_seq are never
     below the exact merge level of C0 and the chain's end, and the recomputed values equal the stored ones.
"""
import json

import numpy as np

from _helpers import ROOT, need


def F(x, C):
    return float(np.min(((x[:, None, :] - C[None, :, :]) ** 2).sum(-1), axis=1).mean())


def test_lemma1_and_deletion_cost():
    rng = np.random.default_rng(5)
    worst = 0.0
    for case in range(25):
        n, d, k = 40, 3, 6
        x = rng.standard_normal((n, d))
        C = x[rng.choice(n, k, replace=False)] + 0.1 * rng.standard_normal((k, d))
        D2 = ((x[:, None, :] - C[None, :, :]) ** 2).sum(-1)
        order = np.argsort(D2, axis=1, kind='stable')
        a1, a2 = order[:, 0], order[:, 1]
        r = np.arange(n)
        F0 = float(D2[r, a1].mean())
        for j in range(k):
            delta = float(((D2[r, a2] - D2[r, a1]) * (a1 == j)).sum() / n)
            Fdel = F(x, np.delete(C, j, axis=0))
            worst = max(worst, abs((Fdel - F0) - delta) / F0)
            assert delta >= 0
            for _ in range(10):                                      # part (i): any position of c_j
                Cm = C.copy()
                Cm[j] = rng.standard_normal(d) * 2
                assert F(x, Cm) <= F0 + delta + 1e-12 * F0
        cnt = np.bincount(a1, minlength=k)
        sums = np.zeros((k, d))
        np.add.at(sums, a1, x)
        Cl = np.where(cnt[:, None] > 0, sums / np.maximum(cnt, 1)[:, None], C)
        for s in np.linspace(0, 1, 11):                               # part (ii): the segment to the Lloyd update
            assert F(x, (1 - s) * C + s * Cl) <= F0 + 1e-12 * F0
    assert worst <= 1e-12, worst
    print(f"Lemma 1 / eq. (delta): largest |F(C \\ j) - F(C) - delta_j| / F(C) = {worst:.1e} over 25 instances")


def test_tie_example_merges_at_two_ninths():
    need('scipy')
    from scipy import ndimage
    pts = np.array([-1.0, 0.0, 1.0])

    def Fk(c1, c2):
        return np.minimum((pts[:, None, None] - c1) ** 2, (pts[:, None, None] - c2) ** 2).mean(0)

    assert abs(Fk(np.array(-1.0), np.array(0.5)).item() - 1 / 6) < 1e-15
    assert abs(Fk(np.array(-0.5), np.array(1.0)).item() - 1 / 6) < 1e-15
    assert abs(Fk(np.array(-2 / 3), np.array(2 / 3)).item() - 2 / 9) < 1e-15
    a = np.linspace(0.0, 1.0, 100001)
    line = (2 * (1 - a) ** 2 + a ** 2) / 3                           # F(-a, a) on the symmetric line
    assert abs(a[np.argmin(line)] - 2 / 3) < 1e-4 and abs(line.min() - 2 / 9) < 1e-9
    h = 1 / 600
    g = np.arange(-1.5, 1.5 + h / 2, h)
    G = Fk(g[:, None], g[None, :])
    idx = lambda v: int(round((v + 1.5) / h))                        # noqa: E731
    p, q = (idx(-1.0), idx(0.5)), (idx(-0.5), idx(1.0))
    lo, hi = 1 / 6, 0.3
    for _ in range(40):                                              # least level at which p and q are connected
        mid = (lo + hi) / 2
        lab, _ = ndimage.label(G <= mid)
        if lab[p] and lab[p] == lab[q]:
            hi = mid
        else:
            lo = mid
    print(f"tie example: minima at 1/6, saddle at 2/9 = {2 / 9:.6f}; merge level on a grid of step 1/600: {hi:.6f}")
    assert abs(hi - 2 / 9) < 2e-3


def test_certificate_never_below_exact_merge_level():
    need('scipy')
    import probe12_certificate_toy as p12
    from probe2_escape import make, lloyd as lloyd_conv
    stored = [c for c in json.load(open(ROOT / 'probes' / 'probe12b_results.json')) if c['part'] == 'part 2']
    rng = np.random.default_rng(122)                                  # part 2 of probe 12b, its draws in order
    K, N, checked = 5, 60, 0
    for ds in range(1):
        x = make(N, rng)
        G = p12.landscape_graph(x, K)
        from kmeans_landscape import merge_tree
        mt = merge_tree(x, K)
        starts = [('A', lloyd_conv(x, np.sort(x[rng.choice(N, K, replace=False)]))) for _ in range(5)]
        starts += [('B', np.array(b['centroids'])) for b in mt['bars']
                   if np.isfinite(b['death']) and min(b['counts']) > 0 and b['pers'] >= 1e-3 * b['birth']]
        mine = [c for c in stored if c['ds'] == ds]
        for (kind, C0), ref in zip(starts, mine):
            C0 = np.sort(np.asarray(C0, float))
            Cf, F0, rec, curve = p12.chain(x, C0)
            Ff = p12.F(x, Cf)
            m = p12.merge_level(G, C0, Cf, F0, Ff)
            b, bs = curve[-1]['b'], curve[-1]['b_seq']
            assert m <= F0 + b + 1e-12 * F0 and m <= F0 + bs + 1e-12 * F0, (ds, kind, m, F0, b, bs)
            assert ref['kind'] == kind and abs(ref['merge_level'] - m) <= 1e-12 * max(1, m), (ds, kind)
            assert abs(ref['b_seq'] - bs) <= 1e-12 * max(1, F0), (ds, kind)
            checked += 1
    assert checked >= 5
    print(f"certificate: {checked} cases of probe 12b (part 2), certified level never below the exact merge level; "
          f"recomputed merge levels and barriers equal the stored ones")
