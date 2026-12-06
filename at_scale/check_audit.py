"""Check of the split-merge audit of at_scale/gpu_driver.py (22 Nov 2026, before S-H at the paper's setting and S3).

On a small mixture (n = 3,000, d = 8, k = 12, Lloyd 5 iterations from random rows; seed 0), compare:
  (1) the deletion costs with a brute force (remove c_t, reassign its rows to the nearest remaining centroid);
  (2) the split gains with a NumPy 2-means started at c_j +- sqrt(2 lambda_1 / pi) u_1 (exact eigenpair of the
      cluster's covariance around its mean), 10 Lloyd iterations, on the cluster's rows alone;
  (3) r, the count of beneficial moves, from those brute-force quantities;
  (4) r_P with PISCES's own function swap_audit, copied verbatim below from benchmarks/mechanism_analysis.py of their
      repository (commit c09a3f48), run on the same data.

Run:  python at_scale/check_audit.py OUT      (OUT must not exist)
"""
import math
import os
import sys

import faiss
import numpy as np
import torch

OUT = sys.argv[1]
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_driver as gd                                                       # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
lines = []


def P(s):
    print(s); lines.append(s)


def swap_audit(x, c, lab, D1):
    """How many global split-merge moves would still pay off? A move deletes cluster t (its rows go to
    their runner-up centroid, cost = sum of d2 - d1) and splits cluster j along its top axis (gain
    (2/pi) N_j lambda_1,j, Lemma 2). Greedy pairing of the richest donors with the cheapest clusters,
    never deleting a cluster that absorbs the rows of another deleted one."""
    D2, I2 = faiss.knn(x, c, 2)
    l2 = I2[:, 1]
    cost = np.bincount(lab, weights=(D2[:, 1] - D2[:, 0]).astype("float64"), minlength=len(c))
    e = x - c[lab]
    u = np.random.RandomState(0).standard_normal(c.shape).astype("float32")
    order = np.argsort(lab, kind="stable"); uniq, start = np.unique(lab[order], return_index=True)
    for _ in range(5):
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        p = np.einsum("ij,ij->i", e, u[lab])
        V = np.zeros_like(c); V[uniq] = np.add.reduceat((e * p[:, None])[order], start, axis=0); u = V
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    p = np.einsum("ij,ij->i", e, u[lab])
    gain = 2 / math.pi * np.bincount(lab, weights=p.astype("float64") ** 2, minlength=len(c))
    rich, cheap = np.argsort(-gain), np.argsort(cost)
    blocked = np.zeros(len(c), bool); moves, total, ci = 0, 0.0, 0
    for j in rich:
        if blocked[j]:
            continue
        while ci < len(cheap) and (blocked[cheap[ci]] or cheap[ci] == j):
            ci += 1
        if ci >= len(cheap) or gain[j] <= cost[cheap[ci]]:
            break
        t = cheap[ci]; ci += 1; moves += 1; total += gain[j] - cost[t]
        blocked[j] = blocked[t] = True; blocked[np.unique(l2[lab == t])] = True
    return dict(profitable_moves=moves, predicted_gain_per_row=total / len(x))


rng = np.random.default_rng(0)
n, d, k = 3000, 8, 12
centres = rng.normal(0, 3, (7, d))
X = (centres[rng.integers(0, 7, n)] + rng.normal(0, 1, (n, d)) * rng.uniform(0.3, 1.5, d)).astype(np.float32)
xg = torch.from_numpy(X).cuda(); xn = (xg * xg).sum(1)
C = gd.lloyd(xg, xn, xg[torch.from_numpy(rng.choice(n, k, replace=False)).cuda()].clone(), 5)
Cn = C.cpu().numpy().astype(np.float64)
res = gd.audit(xg, xn, C)
# brute force
D = ((X[:, None, :].astype(np.float64) - Cn[None]) ** 2).sum(-1)
lab = D.argmin(1); d1 = D[np.arange(n), lab]
cost_bf = np.zeros(k); gain_bf = np.zeros(k)
for t in range(k):
    rows = lab == t
    Dm = D[rows].copy(); Dm[:, t] = np.inf
    cost_bf[t] = (Dm.min(1) - d1[rows]).sum()
    Xr = X[rows].astype(np.float64)
    if rows.sum() >= 2:
        mu = Xr.mean(0); cov = (Xr - mu).T @ (Xr - mu) / rows.sum()
        ev, evec = np.linalg.eigh(cov)
        off = math.sqrt(2 * max(ev[-1], 0) / math.pi) * evec[:, -1]
        cp, cm = Cn[t] + off, Cn[t] - off
        for _ in range(10):
            sp = ((Xr - cp) ** 2).sum(1) < ((Xr - cm) ** 2).sum(1)
            if sp.any(): cp = Xr[sp].mean(0)
            if (~sp).any(): cm = Xr[~sp].mean(0)
        gain_bf[t] = ((Xr - Cn[t]) ** 2).sum() - np.minimum(((Xr - cp) ** 2).sum(1), ((Xr - cm) ** 2).sum(1)).sum()
sse = d1.sum()
ca, gdx = np.argsort(cost_bf), np.argsort(-gain_bf)
r_bf = int((gain_bf[gdx] > cost_bf[ca]).sum())
# the audit's own per-cluster numbers are not returned; compare through quantiles and r
P(f"cluster sizes: {np.bincount(lab, minlength=k).tolist()}")
P(f"(1)+(2) brute force: deletion costs / SSE quantiles {np.quantile(cost_bf / sse, [0, 0.5, 0.99]).round(6).tolist()}, "
  f"audit {np.array(res['cost_quantiles_frac'])[[0, 3, 5]].round(6).tolist()} (0, 50, 99 %)")
P(f"    split gains / SSE quantiles, brute force {np.quantile(gain_bf / sse, [0, 0.5, 0.99]).round(6).tolist()}, "
  f"audit {np.array(res['gain_quantiles_frac'])[[0, 3, 5]].round(6).tolist()}")
P(f"(3) r: brute force {r_bf}, audit {res['r']}; first-order gain / SSE: brute force "
  f"{((gain_bf[gdx][:r_bf] - cost_bf[ca][:r_bf]).sum() / sse):.6f}, audit {res['gain_total_frac']:.6f}")
sp = swap_audit(X, Cn.astype(np.float32), faiss.knn(X, Cn.astype(np.float32), 1)[1].ravel(), None)
P(f"(4) r_P: PISCES's function {sp['profitable_moves']}, audit {res['r_P']}; gain per row: PISCES "
  f"{sp['predicted_gain_per_row']:.6f}, audit {res['gain_P_total_frac'] * res['sse'] / n:.6f}")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, 'x').write('\n'.join(lines) + '\n')
