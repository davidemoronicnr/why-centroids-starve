"""Reference re-implementation of the e-means update (Algorithm 1 of arXiv:2611.09501) in NumPy,
with the switches needed for the 'explaining e-means' experiments.

This is NOT the authors' code (faiss.contrib.e_means, in faiss 1.16.0 or later).  First task at
scale: check it against their NumpyEmeans (CPU) on the same data (see AT_SCALE_PLAN.md, step S0).

Switches
  sampling   'epoch'  fresh shuffle per epoch, batches without replacement (what the paper does)
             'iid'    independent batches drawn with replacement
             'full'   every update uses the whole data set (no noise; same number of updates)
  revive     dead-cluster revival: every 5 batches, clusters with N_j < 0.1 mean(N) are re-created by
             splitting a donor drawn with probability proportional to N (children c*(1 +- delta),
             alternating signs, delta = 2**-7; counts halved)
  schedule   'cosine' alpha0 -> 0.1 alpha0   |  'const'
  finalize   last-epoch mean: centroids = mean of the points assigned to them during the last epoch
Quantities logged per update (if log is a list): alpha, window per cluster, number of revived clusters.
revive_hook(t, dead, donors, C, N) is called just before a revival is applied (diagnostics).

Added on 21 Nov 2026 for step S0, after reading faiss.contrib.e_means of faiss 1.16.0 (base.py and
e_means.py). The defaults are the paper's Algorithm 1 and are unchanged, so earlier results (probes 9
and 9b) are reproduced; the other value of each switch is what the shipped library does.
  tail        'drop'  floor(n/B) batches per epoch, the rest of the shuffle is not used (paper)
              'keep'  the remaining n mod B points form a last, smaller batch (library)
  init_mass   initial N_j: 1e-10 (paper) | 2**-16 (library)
  delta       relative perturbation of a split: 2**-7 (paper: machine epsilon of BF16) | 1e-4 (library)
  reset_last  True: a cluster revived during the last epoch forgets the points it received before
              (this file, until now) | False: it keeps them in the last-epoch mean (library)
  draws       'numpy'  one Generator(seed) for shuffles and donors
              'faiss'  the library's draws: RandomState((seed*1000003 + epoch) % 2**32) for each
                       shuffle, and donors by Gumbel keys from RandomState(seed)
  assign_fn   function (x, C) -> (labels, squared distances); default: assign() of this file
  step_hook   step_hook(t, S, N) is called at the end of every update, after any revival (diagnostics)

Added on 22 Nov 2026 for S-H (AT_SCALE_PLAN.md, section 4b), after S0 had validated this file against NumpyEmeans:
  assign_rule 'nearest'         argmin_j |x - c_j|^2 (default; unchanged)
              'hartigan_kish'   argmin_j w_j |x - c_j|^2, w_j = m_j / (m_j + 1), m_j = N_j^2 / Q_j (Kish's effective
                                size of the weighted mean behind c_j), floor m_j >= 1;
                                Q_j <- (1 - a)^2 Q_j + a^2 n_j next to N_j, Q_j(0) = N_j(0)^2 (a start is one point);
                                at a revival the donor and the child get Q_donor / 4 with N_donor / 2 (m_j unchanged)
              'hartigan_count'  the same with N_j in place of m_j (floor 1)
              The weighted rules use weighted_assign() of this file (assign_fn is ignored). Kish's m_j assumes
              unscaled counts: it is meaningful with sampling 'epoch' or 'iid', not 'full'.
  Q is tracked under every rule (it is not used by 'nearest'), and returned by emeans_state() for diagnostics.
Step equal to one: a cluster that receives no point in the batch keeps its sum and count, as in the
library (the formula alone gives 0/0; before 21 Nov this file returned NaN centroids in that case).
"""
import numpy as np


def law(n, k, T):
    """Published scaling laws: batch size (power of two) and peak step."""
    B = 0.035 * k ** 0.13 * n ** 0.88 * T ** 0.81
    if n > 2e6:
        B /= 8
    B = int(min(2 ** round(np.log2(B)), n))
    return B, min(0.824 * k ** -0.46 * B ** 0.90 * n ** -0.45 * T ** -0.11, 1.0)


def window(alpha, B):
    """EMA window in points: the centroid of a cluster holding a fraction p of the data fluctuates
    like the mean of W*p independent points of that cluster (independent batches)."""
    return (2 - alpha) * B / alpha


def rho_epoch(alpha, P, f):
    """Variance reduction of the EMA centroid under shuffled epochs (P batches per epoch, each a
    fraction f of the data), averaged over the phase within the epoch."""
    beta = (1 - alpha) ** P
    q = np.arange(1, int(P) + 1)
    br = (1 - (1 - alpha) ** q) ** 2 + (1 - alpha) ** (2 * q) * (1 - beta) / (1 + beta)
    return float(np.mean(1 - (2 - alpha) * f / alpha * br))


def assign(X, C, chunk=16384):
    """Nearest centroid of every row of X (float32); returns (labels, squared distances)."""
    c2 = np.einsum('kd,kd->k', C, C)
    lab = np.empty(len(X), dtype=np.int64); d2 = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), chunk):
        xs = X[s:s + chunk]
        D = c2[None, :] - 2.0 * (xs @ C.T)
        j = D.argmin(1)
        lab[s:s + chunk] = j
        d2[s:s + chunk] = D[np.arange(len(xs)), j] + np.einsum('nd,nd->n', xs, xs)
    return lab, np.maximum(d2, 0)


def weighted_assign(X, C, w, chunk=16384):
    """argmin_j w_j |x - c_j|^2 for every row of X (float32); returns (labels, weighted squared distances)."""
    c2 = np.einsum('kd,kd->k', C, C)
    w = np.asarray(w, dtype=np.float32)
    lab = np.empty(len(X), dtype=np.int64); d2 = np.empty(len(X), dtype=np.float32)
    for s in range(0, len(X), chunk):
        xs = X[s:s + chunk]
        D = c2[None, :] - 2.0 * (xs @ C.T) + np.einsum('nd,nd->n', xs, xs)[:, None]
        np.maximum(D, 0, out=D)
        D *= w[None, :]
        j = D.argmin(1)
        lab[s:s + chunk] = j
        d2[s:s + chunk] = D[np.arange(len(xs)), j]
    return lab, d2


def loss(X, C, chunk=16384):
    return float(assign(X, C, chunk)[1].mean(dtype=np.float64))


def sums_counts(xs, lab, k):
    n = np.bincount(lab, minlength=k).astype(np.float64)
    order = np.argsort(lab, kind='stable')
    starts = np.searchsorted(lab[order], np.arange(k))
    s = np.add.reduceat(xs[order].astype(np.float64), np.minimum(starts, len(xs) - 1), axis=0)
    s[n == 0] = 0.0
    return s, n


def lloyd(X, C, iters=25, chunk=16384, tol=0.0):
    """Lloyd's algorithm; empty clusters keep their centroid. Returns (C, list of losses)."""
    C = C.astype(np.float32).copy(); k = len(C); hist = []
    for _ in range(iters):
        lab, d2 = assign(X, C, chunk); hist.append(float(d2.mean(dtype=np.float64)))
        s, n = sums_counts(X, lab, k)
        new = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], C).astype(np.float32)
        if tol and np.abs(new - C).max() <= tol:
            C = new; break
        C = new
    return C, hist


_STATE = {}


def emeans_state():
    """The masses N and Kish denominators Q after the last update of the last call of emeans() (diagnostics)."""
    return dict(_STATE)


def emeans(X, k, T, B=None, alpha0=None, seed=0, C0=None, N0=None, sampling='epoch', revive=True, schedule='cosine',
           finalize=True, chunk=16384, log=None, tau=0.1, revive_every=5, delta=2.0 ** -7, revive_hook=None,
           tail='drop', init_mass=1e-10, reset_last=True, draws='numpy', assign_fn=None, step_hook=None,
           assign_rule='nearest'):
    """Returns the final centroids (k, d), float32."""
    assert tail in ('drop', 'keep') and draws in ('numpy', 'faiss')
    assert assign_rule in ('nearest', 'hartigan_kish', 'hartigan_count')
    rng = np.random.default_rng(seed)
    X = np.ascontiguousarray(X, dtype=np.float32); n, d = X.shape
    Bl, al = law(n, k, T)
    B = Bl if B is None else int(B)
    alpha0 = (min(0.824 * k ** -0.46 * B ** 0.90 * n ** -0.45 * T ** -0.11, 1.0) if alpha0 is None else float(alpha0))
    sizes = [B] * max(n // B, 1)                    # batch sizes within one epoch
    if tail == 'keep' and n > B and n % B:
        sizes.append(n % B)
    first = np.concatenate([[0], np.cumsum(sizes)])
    per_epoch = len(sizes); M = T * per_epoch
    t_ = np.arange(M)
    alphas = alpha0 * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * t_ / M))) if schedule == 'cosine' else np.full(M, alpha0)
    C = (X[rng.choice(n, k, replace=False)] if C0 is None else np.asarray(C0, np.float32)).astype(np.float64)
    N = np.full(k, float(init_mass)) if N0 is None else np.asarray(N0, np.float64).copy()
    S = N[:, None] * C
    Q = N * N                                   # Kish: a starting centroid is one point (m = 1)
    sgn = np.where(np.arange(d) % 2 == 0, 1.0, -1.0)
    split_rng = np.random.RandomState(seed) if draws == 'faiss' else None
    if assign_fn is None:
        assign_fn = lambda x, c: assign(x, c, chunk)
    t = 0
    for ep in range(T):
        if sampling != 'epoch':
            perm = None
        elif draws == 'faiss':
            perm = np.random.RandomState((seed * 1000003 + ep) % 2 ** 32).permutation(n)
        else:
            perm = rng.permutation(n)
        last = (ep == T - 1)
        if last:
            Sl = np.zeros((k, d)); Nl = np.zeros(k)
        for b in range(per_epoch):
            Bt = sizes[b]                           # B, or n mod B for a kept tail
            if sampling == 'epoch':
                xb = X[perm[first[b]:first[b] + Bt]]
            elif sampling == 'iid':
                xb = X[rng.integers(0, n, Bt)]
            else:
                xb = X
            C = S / N[:, None]
            if assign_rule == 'nearest':
                lab, _ = assign_fn(xb, C.astype(np.float32))
            else:
                mm = np.maximum(N * N / Q, 1.0) if assign_rule == 'hartigan_kish' else np.maximum(N, 1.0)
                lab, _ = weighted_assign(xb, C.astype(np.float32), mm / (mm + 1.0), chunk)
            sb, nb = sums_counts(xb, lab, k)
            if sampling == 'full':
                sb *= Bt / n; nb *= Bt / n
            a = alphas[t]
            if a >= 1.0:                            # step one: clusters without points keep their statistics
                hit = nb > 0
                S[hit] = sb[hit]; N[hit] = nb[hit]; Q[hit] = nb[hit]
            else:
                S = (1 - a) * S + a * sb; N = (1 - a) * N + a * nb; Q = (1 - a) ** 2 * Q + a * a * nb
            if last:
                Sl += sb; Nl += nb
            nrev = 0
            if revive and (t + 1) % revive_every == 0:
                dead = np.nonzero(N < tau * N.mean())[0]
                if len(dead):
                    pr = N.copy(); pr[dead] = 0.0
                    m = min(len(dead), int((pr > 0).sum()))
                    if draws == 'faiss':            # Gumbel keys: the m largest are a draw without replacement prop. to N
                        u = np.maximum(split_rng.random_sample(k), np.finfo('float64').tiny)
                        keys = np.full(k, -np.inf); can = pr > 0
                        keys[can] = np.log(N[can]) - np.log(-np.log(u[can]))
                        donors = np.argsort(keys)[-m:][::-1]
                    else:
                        donors = rng.choice(k, size=m, replace=False, p=pr / pr.sum())
                    if revive_hook is not None:
                        revive_hook(t, dead[:m], donors, (S / N[:, None]).astype(np.float32), N.copy())
                    for j, dn in zip(dead[:m], donors):
                        cd = S[dn] / N[dn]
                        N[dn] /= 2; N[j] = N[dn]
                        Q[dn] /= 4; Q[j] = Q[dn]
                        S[j] = N[j] * cd * (1 + sgn * delta); S[dn] = N[dn] * cd * (1 - sgn * delta)
                        if last and reset_last:
                            Nl[j] = 0.0; Sl[j] = 0.0
                    nrev = m
            if log is not None:
                log.append(dict(t=t, alpha=float(a), window_per_cluster=window(a, Bt) / k, revived=nrev, batch=int(Bt)))
            if step_hook is not None:
                step_hook(t, S, N)
            _STATE.update(N=N, Q=Q)
            t += 1
    C = S / N[:, None]
    if finalize:
        ok = Nl > 0
        C[ok] = Sl[ok] / Nl[ok][:, None]
    return C.astype(np.float32)


if __name__ == '__main__':
    import time, sys
    rng = np.random.default_rng(0)
    n, k, d, G = 100_000, 1024, 32, 2000
    w = 1.0 / np.arange(1, G + 1) ** 0.7; w /= w.sum()
    cen = rng.normal(0, 1.0, (G, d)); comp = rng.choice(G, n, p=w)
    X = (cen[comp] + 0.35 * rng.normal(0, 1, (n, d))).astype(np.float32)
    Xte = (cen[rng.choice(G, 20000, p=w)] + 0.35 * rng.normal(0, 1, (20000, d))).astype(np.float32)
    C0 = X[rng.choice(n, k, replace=False)]
    t0 = time.time(); Cl, hist = lloyd(X, C0, 25); tl = time.time() - t0
    print(f"n={n}, k={k}, d={d} (Zipf mixture of {G} Gaussians), n/k = {n/k:.0f}; law: B, alpha0 for T=5 -> {law(n, k, 5)}")
    print(f"Lloyd 25 epochs: train {loss(X, Cl):.4f} test {loss(Xte, Cl):.4f}  ({tl:.1f}s)   after 5 epochs: train {hist[5]:.4f}")
    for name, kw in (('e-means T=5', {}), ('  no revival', dict(revive=False)), ('  independent batches', dict(sampling='iid')),
                     ('  full data (no noise)', dict(sampling='full')), ('  no finalisation', dict(finalize=False)), ('e-means T=3', dict(T=3))):
        T = kw.pop('T', 5); res = []
        t0 = time.time()
        for seed in range(3):
            lg = []
            C = emeans(X, k, T, seed=seed, C0=C0, log=lg, **kw)
            res.append((loss(X, C), loss(Xte, C), sum(l['revived'] for l in lg)))
        r = np.array(res)
        print(f"{name:<24} train {r[:,0].mean():.4f} test {r[:,1].mean():.4f}  revived {r[:,2].mean():.0f}  ({(time.time()-t0)/3:.1f}s per run; peak window {lg[0]['window_per_cluster']:.0f} pts/cluster, {len(lg)} updates)")
