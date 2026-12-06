"""Probe 4: the k-means MSE certifies the DTM computed on the quantised measure.
 Chazal, Cohen-Steiner, Merigot (2011): ||d_{mu,m0} - d_{nu,m0}||_inf <= W2(mu,nu)/sqrt(m0);
 the assignment coupling gives W2^2(mu_n, sum_j p_j delta_{c_j}) <= MSE.  Hence the bound sqrt(MSE/m0)."""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
rng = np.random.default_rng(3)
n = 20000
t = rng.uniform(0, 2 * np.pi, n)
X = np.c_[np.cos(t), np.sin(t)] * (1 + 0.05 * rng.normal(size=(n, 1)))
out = rng.random(n) < 0.05
X[out] = rng.uniform(-1.6, 1.6, (out.sum(), 2))
g = np.linspace(-1.7, 1.7, 70); Q = np.array(np.meshgrid(g, g)).reshape(2, -1).T

def dtm_points(X, Q, m0):
    k0 = int(round(m0 * len(X)))
    d, _ = cKDTree(X).query(Q, k=k0)
    return np.sqrt((d ** 2).mean(1))

def dtm_weighted(C, w, Q, m0):
    d2 = ((Q[:, None, :] - C[None, :, :]) ** 2).sum(2)
    o = np.argsort(d2, 1)
    d2s = np.take_along_axis(d2, o, 1); ws = w[o]
    cum = np.cumsum(ws, 1)
    used = np.clip(m0 - (cum - ws), 0, ws)
    return np.sqrt((used * d2s).sum(1) / m0)

for m0 in (0.02, 0.005):
    ref = dtm_points(X, Q, m0)
    print(f"m0 = {m0} (DTM range on the grid: {ref.min():.3f} .. {ref.max():.3f})")
    for k in (50, 200, 800, 3200):
        km = KMeans(k, n_init=1, random_state=0, max_iter=50).fit(X)
        w = np.bincount(km.labels_, minlength=k) / n
        mse = km.inertia_ / n
        err = np.abs(dtm_weighted(km.cluster_centers_, w, Q, m0) - ref).max()
        # random subsample of the same size, equal weights, for comparison
        S = X[rng.choice(n, k, replace=False)]
        err_s = np.abs(dtm_weighted(S, np.full(k, 1 / k), Q, m0) - ref).max()
        print(f"   k={k:5d}  MSE={mse:.2e}  bound sqrt(MSE/m0)={np.sqrt(mse/m0):.4f}  sup error (k-means, weighted)={err:.4f}  sup error (random subsample)={err_s:.4f}  mass per cluster / m0 = {1/k/m0:.2f}")
