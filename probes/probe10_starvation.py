"""Probe 10 - do two centroids on the same blob starve one another under the mini-batch EMA update?

Fixed before running (21 Nov 2026, after probe 9b showed that the clusters deleted by revival are
nearly empty duplicates).  One isotropic Gaussian blob, n0 = 2000 points in R^d, k = 2 centroids started
at two random points of the blob (the situation of two centroids that fell on the same mixture component).
  dynamics  EMA update, constant alpha in {0.5, 0.2}, batch B in {8, 16, 64} (4 to 32 points per centroid
            per batch), shuffled epochs, 100 updates, no revival; R = 300 runs;
            controls: Lloyd from the same starts, and the EMA update on the full data (no noise)
  outcome   share of the blob held by the lighter centroid at the end (exact assignment);
            'starved' = share below 0.05 (i.e. below 10% of the mean share 0.5)
Prediction: in high dimension the centroid that has averaged more points is closer to the centre of the
blob and takes nearly every point (distances concentrate), so one centroid starves; in low dimension the
two split the blob; without noise they split it at every dimension.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et

SEED = 2026112113
N0, R, M = 2000, 300, 100
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)

def min_share(X, C):
    out = np.empty(len(C))
    for s in range(0, len(C), 50):
        a = ((X[None, :, None, :] - C[s:s + 50, None, :, :]) ** 2).sum(-1).argmin(-1)
        f = a.mean(1); out[s:s + 50] = np.minimum(f, 1 - f)
    return out

def main():
    res = []
    P("one Gaussian blob, n0 = 2000, two centroids started on two of its points; 300 runs, 100 updates")
    P("   d     alpha  B     points/centroid/batch   lighter share: median   starved (<0.05)  |  Lloyd: median, starved  |  no noise (full data): median, starved")
    for di, d in enumerate((2, 8, 32, 128)):
        rng = np.random.default_rng([SEED, di])
        X = rng.normal(0, 1, (N0, d))
        C0 = X[np.stack([rng.choice(N0, 2, replace=False) for _ in range(R)])]
        Cl, _ = et.lloyd_runs(X, C0, iters=100)
        sl = min_share(X, Cl)
        for ai, alpha in enumerate((0.5, 0.2)):
            Cf = et.ema_runs(X, C0, np.full((R, 2), 1e-10), np.full(M, alpha), 64, R, np.random.default_rng([SEED, di, ai, 9]), full_batch=True)
            sf = min_share(X, Cf)
            for bi, B in enumerate((8, 16, 64)):
                C = et.ema_runs(X, C0, np.full((R, 2), 1e-10), np.full(M, alpha), B, R, np.random.default_rng([SEED, di, ai, bi]))
                s = min_share(X, C)
                res.append(dict(d=d, alpha=alpha, B=B, median=float(np.median(s)), starved=float(np.mean(s < 0.05)),
                                lloyd_median=float(np.median(sl)), lloyd_starved=float(np.mean(sl < 0.05)),
                                full_median=float(np.median(sf)), full_starved=float(np.mean(sf < 0.05))))
                P(f"   {d:<5} {alpha:<6} {B:<5} {B/2:<23.0f} {np.median(s):<23.3f} {100*np.mean(s < 0.05):5.1f}%           |  {np.median(sl):.3f}, {100*np.mean(sl < 0.05):.1f}%            |  {np.median(sf):.3f}, {100*np.mean(sf < 0.05):.1f}%")
    json.dump(res, open(os.path.join(HERE, 'probe10_results.json'), 'w'))
    open(os.path.join(HERE, 'probe10_analysis.txt'), 'w').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
