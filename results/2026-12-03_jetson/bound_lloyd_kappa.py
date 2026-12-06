"""Written on 3 Dec 2026 to set the bounds of verify/probe_compare.py (run once; output in the .txt of the same name).
The cancellation factor kappa = sum |x|^2 / (n * birth) of the macroscopic bars of lines 2 and 3, and the
a-priori worst case n * eps * kappa of the sum-of-squares formula against the Lloyd residuals printed."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import emeans_theory as et
def blobs(n, centres, w, rng, sd=1.0):
    centres = np.atleast_2d(np.asarray(centres, float)); w = np.asarray(w, float) / np.sum(w)
    c = rng.choice(len(centres), n, p=w)
    return centres[c] + rng.normal(0, sd, (n, centres.shape[1]))
rng = np.random.default_rng(5)
for t in range(6):
    blobs(300, np.cumsum(rng.uniform(3, 7, 5))[:, None], rng.dirichlet(np.full(5, 2.0)) + 0.05, rng)
tri = np.array([[0, 0], [7, 0], [3.5, 6]])
D = [('line 2', blobs(27, tri, [1, 1, 1], rng, sd=0.8)) for t in range(3)]
D.append(('line 3', blobs(40, np.array([[0, 0, 0], [7, 0, 0], [3.5, 6, 0], [3.5, 2, 6]]), [1, 1, 1, 1], rng, sd=0.8)))
eps = np.finfo(float).eps / 2
for name, X in D:
    T = et.merge_tree_k2(X); n = len(X); thr = 0.02 * T['bars'][0]['birth']
    for r in T['bars']:
        if np.isfinite(r['death']) and r['pers'] > thr:
            kappa = (X ** 2).sum() / (n * r['birth'])
            res = abs(et.lloyd_runs(X, r['centroids'][None])[1][0] - r['birth']) / r['birth']
            print(f"{name} n={n}: kappa {kappa:6.1f}  n*eps*kappa {n * eps * kappa:.1e}  residual {res:.1e}")
