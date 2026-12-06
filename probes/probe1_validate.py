"""Probe 1: does the 'union of ellipsoids' merge tree equal the brute-force one?"""
import sys, time
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
sys.path.insert(0, HERE)
from kmeans_landscape import merge_tree, grid_merge_tree, loss

rng = np.random.default_rng(0)


def make(n, rng, G=None):
    G = G or rng.integers(3, 6)
    gaps = rng.uniform(2.0, 6.0, G - 1)
    means = np.concatenate([[0], np.cumsum(gaps)])
    w = rng.dirichlet(np.full(G, 1.5))
    comp = rng.choice(G, n, p=w)
    return means[comp] + rng.normal(0, 1.0, n)


worst = 0.0
for trial in range(6):
    k = 2 if trial < 3 else 3
    n = 40 if k == 2 else 30
    x = make(n, rng)
    t0 = time.time()
    mt = merge_tree(x, k)
    t1 = time.time()
    G = 500 if k == 2 else 110
    gb, h = grid_merge_tree(x, k, G)
    t2 = time.time()
    exact = [(b['birth'], b['death']) for b in mt['bars']]
    # keep grid bars whose persistence is well above the grid resolution
    scale = exact[0][0]
    thr = 0.01 * scale
    ex = sorted([(b, d) for b, d in exact if d - b > thr])
    gr = sorted([(b, d) for b, d in gb if d - b > thr])
    print(f"\ntrial {trial}: k={k} n={n} vertices={mt['n_vertices']} edges={mt['n_edges']} "
          f"exact {t1-t0:.2f}s grid(G={G}, h={h:.3f}) {t2-t1:.1f}s")
    print("  exact bars (birth, death) with persistence > 1% of the global minimum:")
    for b, d in ex:
        print(f"     {b:.5f}  {d:.5f}")
    print("  grid bars:")
    for b, d in gr:
        print(f"     {b:.5f}  {d:.5f}")
    if len(ex) == len(gr):
        err = max(max(abs(a[0] - b[0]), abs(a[1] - b[1]) if np.isfinite(a[1]) else 0.0) for a, b in zip(ex, gr))
        worst = max(worst, err / scale)
        print(f"  same number of bars; max |difference| = {err:.2e} ({err/scale:.2%} of the global minimum)")
    else:
        print("  DIFFERENT NUMBER OF BARS", len(ex), len(gr))
    # sanity: each exact minimum is a Lloyd fixed point with F = birth
    for b in mt['bars']:
        C = np.array(b['centroids'])
        if all(c > 0 for c in b['counts']):
            assert abs(loss(mt['x'], C) - b['birth']) < 1e-9, (loss(mt['x'], C), b['birth'])
print(f"\nworst relative discrepancy over trials: {worst:.2%}")
