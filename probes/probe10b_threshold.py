"""Probe 10b - at which window does the starvation of a duplicate set in, and how does it scale with dimension?

Fixed before running (21 Nov 2026, after probe 10).  Same setting as probe 10 (one blob, two centroids),
alpha = 0.35 (the peak step of the published law at n = 1e6, k = 16,384) and alpha = 0.1,
B in {4, 8, 16, 32, 64, 128, 256}, d in {16, 32, 64, 128}, R = 200 runs, 150 updates, n0 = 4000.
Also a blob in R^128 whose variance sits in 8 directions (variance 1) with 0.01 in the other 120:
participation ratio (sum lambda)^2 / sum lambda^2 = 10.6.
Window per centroid: w = (2 - alpha) B / (2 alpha).  Reported: the starved fraction, and the window at
which it crosses 1/2 (log-linear interpolation).
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et
from probe10_starvation import min_share

SEED = 2026112114
N0, R, M = 4000, 200, 150
BS = (4, 8, 16, 32, 64, 128, 256)
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)

res = []
P("starved fraction (lighter share < 0.05) of two centroids on one blob; columns: batch size B")
for ci, (name, d, scale) in enumerate((('isotropic', 16, None), ('isotropic', 32, None), ('isotropic', 64, None), ('isotropic', 128, None),
                                       ('8 strong directions in R^128', 128, np.r_[np.ones(8), np.full(120, 0.1)]))):
    rng = np.random.default_rng([SEED, ci])
    X = rng.normal(0, 1, (N0, d)) * (1.0 if scale is None else scale[None, :])
    lam = np.ones(d) if scale is None else scale ** 2
    pr = lam.sum() ** 2 / (lam ** 2).sum()
    C0 = X[np.stack([rng.choice(N0, 2, replace=False) for _ in range(R)])]
    for ai, alpha in enumerate((0.35, 0.1)):
        fr = []
        for bi, B in enumerate(BS):
            C = et.ema_runs(X, C0, np.full((R, 2), 1e-10), np.full(M, alpha), B, R, np.random.default_rng([SEED, ci, ai, bi]))
            fr.append(float(np.mean(min_share(X, C) < 0.05)))
        w = np.array([(2 - alpha) * B / (2 * alpha) for B in BS]); fr = np.array(fr)
        half = float('nan')
        for i in range(len(BS) - 1):
            if fr[i] >= 0.5 > fr[i + 1]:
                t = (fr[i] - 0.5) / (fr[i] - fr[i + 1]); half = float(np.exp(np.log(w[i]) + t * (np.log(w[i + 1]) - np.log(w[i]))))
        res.append(dict(blob=name, d=d, participation_ratio=float(pr), alpha=alpha, B=list(BS), starved=fr.tolist(), half_window=half))
        P(f"   {name:<30} d={d:<4} eff.dim {pr:<6.1f} alpha={alpha:<5} " + '  '.join(f"{B}: {100*f:3.0f}%" for B, f in zip(BS, fr)) +
          f"   | half-starvation at a window of {half:.0f} points per centroid = {half/pr:.2f} x effective dimension")
json.dump(res, open(os.path.join(HERE, 'probe10b_results.json'), 'w'))
open(os.path.join(HERE, 'probe10b_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
