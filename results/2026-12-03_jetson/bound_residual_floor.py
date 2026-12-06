"""Written on 3 Dec 2026 to set the bounds of verify/probe_compare.py (run once; output in the .txt of the same name).
How the residuals of lines 1-3 of probes/test_theory.py depend on the golden-section search.
Replicates the data of lines 1-3 (same rng stream; the brute-force grid of line 2 uses no random numbers and is
skipped), then reruns with (i) other numbers of golden steps and (ii) the comparison f1 > f2 perturbed by a random
relative amount of size eps (what another order of floating-point operations can do)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import emeans_theory as et
from kmeans_landscape import loss as loss1
ORIG = et._golden_max

def golden(iters, noise, seed=0):
    r = np.random.default_rng(seed)
    def gm(g, m, iters_=48):
        lo = np.zeros(m); hi = np.ones(m); gr = (np.sqrt(5) - 1) / 2
        a1 = hi - gr * (hi - lo); a2 = lo + gr * (hi - lo); f1, f2 = g(a1), g(a2)
        for _ in range(iters):
            pert = 1 + noise * r.uniform(-1, 1, m)
            left = f1 * pert > f2
            hi = np.where(left, a2, hi); lo = np.where(left, lo, a1)
            a1 = hi - gr * (hi - lo); a2 = lo + gr * (hi - lo); f1, f2 = g(a1), g(a2)
        return np.where(f1 > f2, a1, a2), np.maximum(f1, f2)
    return gm

def blobs(n, centres, w, rng, sd=1.0):
    centres = np.atleast_2d(np.asarray(centres, float)); w = np.asarray(w, float) / np.sum(w)
    c = rng.choice(len(centres), n, p=w)
    return centres[c] + rng.normal(0, sd, (n, centres.shape[1]))

rng = np.random.default_rng(5)
D1 = [np.sort(blobs(300, np.cumsum(rng.uniform(3, 7, 5))[:, None], rng.dirichlet(np.full(5, 2.0)) + 0.05, rng)[:, 0]) for t in range(6)]
tri = np.array([[0, 0], [7, 0], [3.5, 6]])
D2 = [blobs(27, tri, [1, 1, 1], rng, sd=0.8) for t in range(3)]
D3 = blobs(40, np.array([[0, 0, 0], [7, 0, 0], [3.5, 6, 0], [3.5, 2, 6]]), [1, 1, 1, 1], rng, sd=0.8)

def residuals():
    w1 = 0.0
    for x in D1:
        for r in et.merge_tree_1d(x, 3)['bars']:
            if r['saddle'] is not None and np.all(np.isfinite(r['saddle'])) and r['pers'] > 1e-3 * r['birth']:
                w1 = max(w1, abs(loss1(x, np.sort(r['saddle'])) - r['death']) / r['death'])
    w2 = wb2 = 0.0
    for X in D2:
        T = et.merge_tree_k2(X); thr = 0.02 * T['bars'][0]['birth']
        for r in T['bars']:
            if np.isfinite(r['death']) and r['pers'] > thr:
                w2 = max(w2, abs(et.loss_runs(X, r['saddle'][None])[0] - r['death']) / r['death'])
                wb2 = max(wb2, abs(et.lloyd_runs(X, r['centroids'][None])[1][0] - r['birth']) / r['birth'])
    T = et.merge_tree_k2(D3)
    mac = [r for r in T['bars'] if np.isfinite(r['death']) and r['pers'] > 0.02 * T['bars'][0]['birth']]
    w3 = max([abs(et.loss_runs(D3, r['saddle'][None])[0] - r['death']) / r['death'] for r in mac] + [0])
    wb3 = max([abs(et.lloyd_runs(D3, r['centroids'][None])[1][0] - r['birth']) / r['birth'] for r in mac] + [0])
    return w1, w2, wb2, w3, wb3

print("as the library runs (48 steps): line1 F %.1e | line2 F %.1e L %.1e | line3 F %.1e L %.1e" % residuals())
for it in (36, 40, 44, 48, 52, 56, 60, 70, 80):
    et._golden_max = golden(it, 0.0)
    print(f"steps {it:>2} bracket {0.6180339887**it:.1e}: line1 F %.1e | line2 F %.1e | line3 F %.1e" % tuple(np.array(residuals())[[0, 1, 3]]))
for noise in (1e-16, 4e-16, 1e-15, 1e-14):
    worst = np.zeros(3)
    for s in range(20):
        et._golden_max = golden(48, noise, s)
        worst = np.maximum(worst, np.array(residuals())[[0, 1, 3]])
    print(f"48 steps, comparisons perturbed by up to {noise:.0e} relative, worst of 20 draws: line1 F %.1e | line2 F %.1e | line3 F %.1e" % tuple(worst))
et._golden_max = ORIG
