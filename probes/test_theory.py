"""Sanity tests for emeans_theory.py.

Run:  python probes/test_theory.py [OUT]

The checks are printed. They are stored only if a path OUT is given, and never over an existing
file. probes/test_theory.txt is the run of 21 Nov 2026 in the chat sandbox and stays as it is
(stored results are never overwritten); until the hand-off this script rewrote it on every run.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else None
if OUT is not None and os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten: give a new path")
import emeans_theory as et
from kmeans_landscape import merge_tree as old_tree, loss as loss1

rng = np.random.default_rng(5)
out = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

def blobs(n, centres, w, rng, sd=1.0):
    centres = np.atleast_2d(np.asarray(centres, float)); w = np.asarray(w, float) / np.sum(w)
    c = rng.choice(len(centres), n, p=w)
    return centres[c] + rng.normal(0, sd, (n, centres.shape[1]))

# ---- 1. 1-D, k = 3: same bars as yesterday's code; F(saddle) = death
nb = 0; worst = 0.0; same = True
for t in range(6):
    x = np.sort(blobs(300, np.cumsum(rng.uniform(3, 7, 5))[:, None], rng.dirichlet(np.full(5, 2.0)) + 0.05, rng)[:, 0])
    a = et.merge_tree_1d(x, 3); b = old_tree(x, 3)
    A = np.array([(r['birth'], r['death']) for r in a['bars']][:-1]); Bb = np.array([(r['birth'], r['death']) for r in b['bars']][:-1])
    same &= (A.shape == Bb.shape) and (len(A) == 0 or np.allclose(A, Bb))
    for r in a['bars']:
        if r['saddle'] is not None and np.all(np.isfinite(r['saddle'])) and r['pers'] > 1e-3 * r['birth']:
            nb += 1
            worst = max(worst, abs(loss1(x, np.sort(r['saddle'])) - r['death']) / r['death'])
P(f"1. 1-D, k=3, six data sets: bars identical to yesterday's code: {same}; {nb} macroscopic bars; "
  f"max |F(saddle) - death| / death = {worst:.1e}")

# ---- 2. k = 2 in the plane: exact dichotomy tree against a brute-force grid of R^4
tri = np.array([[0, 0], [7, 0], [3.5, 6]])
ok = 0; tot = 0; worst = 0.0; wsad = 0.0; wb = 0.0
for t in range(3):
    X = blobs(27, tri, [1, 1, 1], rng, sd=0.8)
    T = et.merge_tree_k2(X)
    thr = 0.02 * T['bars'][0]['birth']
    exact = sorted([(r['birth'], r['death']) for r in T['bars'] if np.isfinite(r['death']) and r['pers'] > thr])
    for r in T['bars']:
        if np.isfinite(r['death']) and r['pers'] > thr:
            wsad = max(wsad, abs(et.loss_runs(X, r['saddle'][None])[0] - r['death']) / r['death'])
            wb = max(wb, abs(et.lloyd_runs(X, r['centroids'][None])[1][0] - r['birth']) / r['birth'])
    G = 30
    gx = np.linspace(X[:, 0].min() - .3, X[:, 0].max() + .3, G); gy = np.linspace(X[:, 1].min() - .3, X[:, 1].max() + .3, G)
    S = np.array(np.meshgrid(gx, gy, indexing='ij')).reshape(2, -1).T
    D2 = ((X[None] - S[:, None]) ** 2).sum(-1)
    N2 = G * G
    F = np.empty((N2, N2), np.float32)
    for s in range(0, N2, 100):
        F[s:s + 100] = np.minimum(D2[s:s + 100, None, :], D2[None, :, :]).mean(-1)
    ia, ib = np.triu_indices(N2)
    val = F[ia, ib].astype(np.float64)
    order = np.argsort(val, kind='stable')
    pid = -np.ones((N2, N2), dtype=np.int32); pid[ia, ib] = np.arange(len(ia))
    parent = np.arange(len(ia)); birth = val.copy(); alive = np.zeros(len(ia), bool)
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    def nbrs(s):
        i, j = divmod(s, G)
        if i > 0: yield s - G
        if i < G - 1: yield s + G
        if j > 0: yield s - 1
        if j < G - 1: yield s + 1
    grid = []
    ia_l, ib_l = ia.tolist(), ib.tolist()
    for v in order.tolist():
        alive[v] = True
        a, b = ia_l[v], ib_l[v]
        for (a2, b2) in [(q, b) for q in nbrs(a)] + [(a, q) for q in nbrs(b)]:
            lo, hi = (a2, b2) if a2 <= b2 else (b2, a2)
            w = pid[lo, hi]
            if not alive[w]:
                continue
            rv, rw = find(v), find(w)
            if rv == rw:
                continue
            if birth[rv] > birth[rw]:
                rv, rw = rw, rv
            if val[v] - birth[rw] > thr:
                grid.append((float(birth[rw]), float(val[v])))
            parent[rw] = rv
    grid = sorted(grid)
    tot += 1
    if len(grid) == len(exact):
        ok += 1
        if exact:
            worst = max(worst, np.max(np.abs(np.array(grid) - np.array(exact))) / T['bars'][0]['birth'])
    P(f"   k=2, d=2, n=27, trial {t}: {T['n_vertices']} dichotomies; exact bars {np.round(exact, 3).tolist()}; grid (step {gx[1]-gx[0]:.2f}) {np.round(grid, 3).tolist()}")
P(f"2. k=2 in the plane: same number of macroscopic bars as the brute-force grid in {ok}/{tot} trials; "
  f"largest difference {100*worst:.1f}% of the optimum; max |F(saddle)-death|/death = {wsad:.1e}; max |Lloyd(minimum)-birth|/birth = {wb:.1e}")

# ---- 3. k = 2 in R^3: internal consistency
X = blobs(40, np.array([[0, 0, 0], [7, 0, 0], [3.5, 6, 0], [3.5, 2, 6]]), [1, 1, 1, 1], rng, sd=0.8)
t0 = time.time(); T = et.merge_tree_k2(X); t1 = time.time()
mac = [r for r in T['bars'] if np.isfinite(r['death']) and r['pers'] > 0.02 * T['bars'][0]['birth']]
ws = max([abs(et.loss_runs(X, r['saddle'][None])[0] - r['death']) / r['death'] for r in mac] + [0])
wb = max([abs(et.lloyd_runs(X, r['centroids'][None])[1][0] - r['birth']) / r['birth'] for r in mac] + [0])
P(f"3. k=2, d=3, n=40: {T['n_vertices']} dichotomies, {T['n_edges']} edges, {t1-t0:.1f}s; {len(mac)} macroscopic bars; "
  f"max |F(saddle)-death|/death = {ws:.1e}; max |Lloyd(minimum)-birth|/birth = {wb:.1e}")

# ---- 4. noise of the EMA centroid: epoch sampling against independent batches
n = 600; X = rng.normal(0, 1, (n, 1)); X -= X.mean(); var = float(X.var())
P("4. one cluster (k=1), n=600: variance of the EMA centroid / (var * alpha / ((2-alpha) B))")
P("   alpha   B    batches/epoch   independent batches   epochs: measured   epochs: formula")
worst = 0
for alpha, B in ((0.05, 60), (0.1, 60), (0.2, 60), (0.4, 120), (0.8, 20), (0.2, 20), (0.05, 180), (0.8, 180), (0.4, 60)):
    Pn = n // B; W = (2 - alpha) * B / alpha
    res = {}
    for mode in ('epoch', 'iid'):
        emp = []
        for extra in range(Pn):
            C = et.ema_runs(X, np.zeros((1, 1)), np.array([float(B)]), np.full(40 * Pn + extra, alpha), B, 1500, rng, replace=(mode == 'iid'))
            emp.append(C[:, 0, 0].var())
        res[mode] = np.mean(emp) / (var / W)
    th = et.rho_epoch(alpha, Pn, B / n)
    worst = max(worst, abs(res['epoch'] / th - 1))
    P(f"   {alpha:<6} {B:<4} {Pn:<15} {res['iid']:<21.3f} {res['epoch']:<18.3f} {th:.3f}")
P(f"   largest relative gap between measured and formula (epochs): {100*worst:.1f}%")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
