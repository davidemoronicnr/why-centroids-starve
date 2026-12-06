"""Probe 2: is escape from a local minimum of k-means, under EMA mini-batch updates,
governed by the persistence of the minimum relative to the 'thermal' loss of the update?

Setting: 1-D mixtures, k=3, exact merge tree of the landscape (kmeans_landscape.py).
(A) Start the EMA dynamics AT each spurious local minimum (steady-state statistics),
    constant step alpha, batch B, no dead-cluster revival; then Lloyd to convergence to
    read off the basin reached. Escape = final loss lower than the starting minimum.
    Predictor: r = persistence / E_th, with
        E_th = alpha/(2-alpha) * (1 - B/n) * (1/B) * sum_j var_j     (loss units)
    the stationary excess loss of EMA centroids around the minimum.
(B) Blog-style comparison from random initialisations: Lloyd vs an e-means-like run
    (cosine-annealed step from alpha0 to 0.1 alpha0, last-epoch-mean finalisation),
    with controls that separate noise from under-relaxation.
"""
import sys, json, time
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
sys.path.insert(0, HERE)
from kmeans_landscape import merge_tree

K = 3
N = 600
SEED = 20261120


def make(n, rng):
    G = int(rng.integers(4, 7))
    gaps = rng.uniform(2.0, 7.0, G - 1)
    means = np.concatenate([[0], np.cumsum(gaps)])
    w = rng.dirichlet(np.full(G, 1.5))
    w = np.maximum(w, 0.05); w /= w.sum()
    comp = rng.choice(G, n, p=w)
    return np.sort(means[comp] + rng.normal(0, 1.0, n))


def full_loss(x, C):
    return float(np.mean(np.min((x[:, None] - C[None, :]) ** 2, axis=1)))


def lloyd(x, C, iters=500):
    C = np.sort(np.array(C, float))
    for _ in range(iters):
        a = np.argmin((x[:, None] - C[None, :]) ** 2, axis=1)
        cnt = np.bincount(a, minlength=len(C)).astype(float)
        s = np.bincount(a, weights=x, minlength=len(C))
        newC = np.where(cnt > 0, s / np.maximum(cnt, 1), C)
        if np.max(np.abs(newC - C)) < 1e-13:
            break
        C = newC
    return C


def ema(x, C0, N0, alphas, B, rng, revive=False, full_batch=False):
    """EMA updates of sums S and counts Nn; centroids are S/Nn (e-means, Algorithm 1)."""
    n = len(x); k = len(C0)
    Nn = np.array(N0, float); S = Nn * np.array(C0, float)
    t = 0; M = len(alphas)
    per_epoch = max(n // B, 1)
    last_C = np.array(C0, float)
    while t < M:
        perm = rng.permutation(n)
        for b in range(per_epoch):
            if t >= M:
                break
            xb = x if full_batch else x[perm[b * B:(b + 1) * B]]
            C = np.where(Nn > 1e-12, S / np.maximum(Nn, 1e-300), last_C)
            last_C = C
            a = np.argmin((xb[:, None] - C[None, :]) ** 2, axis=1)
            nb = np.bincount(a, minlength=k).astype(float)
            sb = np.bincount(a, weights=xb, minlength=k)
            al = alphas[t]
            Nn = (1 - al) * Nn + al * nb
            S = (1 - al) * S + al * sb
            dead0 = Nn <= 1e-12                      # step 1 with an empty cell: keep the old centroid
            if dead0.any():
                Nn[dead0] = 1e-10; S[dead0] = 1e-10 * C[dead0]
            if revive and (t + 1) % 5 == 0:
                thr = 0.1 * Nn.mean()
                for j in np.nonzero(Nn < thr)[0]:
                    p = Nn / Nn.sum()
                    d = rng.choice(k, p=p)
                    if d == j:
                        continue
                    cd = S[d] / Nn[d]
                    delta = 2.0 ** -7
                    Nn[d] /= 2; Nn[j] = Nn[d]
                    S[j] = Nn[j] * cd * (1 + delta) + 1e-9 * Nn[j]
                    S[d] = Nn[d] * cd * (1 - delta)
            t += 1
    return np.where(Nn > 1e-12, S / np.maximum(Nn, 1e-300), last_C)


def last_epoch_mean(x, C):
    a = np.argmin((x[:, None] - C[None, :]) ** 2, axis=1)
    cnt = np.bincount(a, minlength=len(C)).astype(float)
    s = np.bincount(a, weights=x, minlength=len(C))
    return np.where(cnt > 0, s / np.maximum(cnt, 1), C)


def cosine(alpha0, M, eps=0.1):
    t = np.arange(M)
    return alpha0 * (eps + (1 - eps) * 0.5 * (1 + np.cos(np.pi * t / M)))


def law_alpha(k, B, n, T):
    return min(0.824 * k ** -0.46 * B ** 0.90 * n ** -0.45 * T ** -0.11, 1.0)


def main(n_data=30, runs=12, inits=60):
    rng = np.random.default_rng(SEED)
    recA, recB = [], []
    t0 = time.time()
    for ds in range(n_data):
        x = make(N, rng)
        mt = merge_tree(x, K)
        bars = mt['bars']
        W0 = bars[0]['birth']
        fin = [b for b in bars if np.isfinite(b['death']) and min(b['counts']) > 0]
        by_birth = {round(b['birth'], 9): b for b in bars}
        # ---------- (A) escape from each spurious minimum
        for b in fin:
            C0 = np.array(b['centroids']); p = np.array(b['counts']) / N; var = np.array(b['var'])
            for alpha in (0.1, 0.3, 0.9):
                for B in (30, 120):
                    Eth = alpha / (2 - alpha) * (1 - B / N) * var.sum() / B
                    esc = 0; left = 0
                    for r in range(runs):
                        C = ema(x, C0, B * p, np.full(300, alpha), B, rng)
                        Cf = lloyd(x, C)
                        Ff = full_loss(x, Cf)
                        esc += Ff < b['birth'] * (1 - 1e-7)
                        left += abs(Ff - b['birth']) > 1e-7 * b['birth']
                    recA.append(dict(ds=ds, birth=b['birth'], pers=b['pers'], W0=W0, alpha=alpha, B=B,
                                     Eth=Eth, esc=esc / runs, left=left / runs,
                                     rel_excess=(b['birth'] - W0) / W0))
        # ---------- (B) random initialisations
        B = 64; per_epoch = N // B
        for it in range(inits):
            C0 = np.sort(rng.choice(x, K, replace=False))
            out = {}
            out['lloyd'] = full_loss(x, lloyd(x, C0))
            for name, T, rev in (('emeans_T5', 5, False), ('emeans_T25', 25, False), ('emeans_T25_revive', 25, True)):
                M = T * per_epoch
                a0 = law_alpha(K, B, N, T)
                C = ema(x, C0, np.full(K, 1e-10), cosine(a0, M), B, rng, revive=rev)
                C = last_epoch_mean(x, C)
                out[name] = full_loss(x, C)
                out[name + '_basin'] = full_loss(x, lloyd(x, C))
            # control 1: same schedule, full batch (no sampling noise): under-relaxed Lloyd
            M = 25 * per_epoch
            C = ema(x, C0, np.full(K, 1e-10), cosine(law_alpha(K, B, N, 25), M), B, rng, full_batch=True)
            out['fullbatch_T25_basin'] = full_loss(x, lloyd(x, last_epoch_mean(x, C)))
            # control 2: constant small step (cold), mini-batch
            C = ema(x, C0, np.full(K, 1e-10), np.r_[1.0, np.full(M - 1, 0.05)], B, rng)
            out['cold_T25_basin'] = full_loss(x, lloyd(x, last_epoch_mean(x, C)))
            # persistence of the basin each method ends in
            for key in list(out):
                bb = by_birth.get(round(out[key], 9))
                if bb is not None:
                    out[key + '_pers'] = bb['pers'] if np.isfinite(bb['pers']) else -1.0
            out.update(ds=ds, W0=W0)
            recB.append(out)
        print(f"dataset {ds}: {len(fin)} spurious minima, W0={W0:.4f}, elapsed {time.time()-t0:.0f}s", flush=True)
    json.dump(dict(A=recA, B=recB), open(os.path.join(HERE, 'probe2_results.json'), 'w'))


if __name__ == '__main__':
    main()
