"""Tools for 'explaining e-means' (second session, 21 Nov 2026).

Contents
  merge_tree_1d      exact H0 merge tree of the 1-D k-means loss, with the saddle of every bar
  merge_tree_k2      exact H0 merge tree for k = 2 in R^d (all linear dichotomies)
  lam_frozen         whitened barrier with the statistics of the minimum frozen
  lam_segment        geometric (Freidlin-Wentzell) action along the straight segment to the saddle
  quasi_potential_k2_1d   quasi-potential on a grid (k = 2, 1-D data): exact exit action
  ema_runs, lloyd_runs    the EMA dynamics and Lloyd, vectorised over runs, any dimension

Model of the EMA update (Algorithm 1 of arXiv:2611.09501) near a configuration C whose
Voronoi clusters have fractions p_j, means mu_j and covariances Sigma_j:
    drift       b_j = -alpha (c_j - mu_j)
    noise       Cov = alpha^2 Sigma_j / (B p_j)    per step
so each centroid is an Ornstein-Uhlenbeck particle with stationary law N(mu_j, Sigma_j / w_j),
w_j = W p_j,  W = (2 - alpha) B / (alpha (1 - B/n))  = the EMA window in points.
Large deviations: P(excursion) ~ exp(-(W/2) Lambda), with Lambda the minimum over paths of
    int 1/2 ( |phi'|_D |b0|_D - <phi', b0>_D ) ds,   b0_j = -(c_j - mu_j),  D_j = Sigma_j / (2 p_j).
With the statistics frozen at the minimum, Lambda = sum_j p_j delta_j^T Sigma_j^{-1} delta_j.
"""
import itertools
import numpy as np


# ----------------------------------------------------------------------------- 1-D
def _prefix(x):
    return (np.concatenate([[0.0], np.cumsum(x)]), np.concatenate([[0.0], np.cumsum(x * x)]))


def _seg(P1, P2, l, r):
    c = (r - l).astype(float)
    s = P1[r] - P1[l]
    q = P2[r] - P2[l]
    cc = np.maximum(c, 1.0)
    mu = np.where(c > 0, s / cc, 0.0)
    ss = np.where(c > 0, np.maximum(q - s * s / cc, 0.0), 0.0)
    return c, mu, ss


def enumerate_partitions(n, k):
    if k == 1:
        return np.array([[0, n]])
    if k == 2:
        b = np.arange(n + 1)[:, None]
    elif k == 3:
        i, j = np.triu_indices(n + 1)
        b = np.stack([i, j], 1)
    else:
        b = np.array(list(itertools.combinations_with_replacement(range(n + 1), k - 1)))
    m = len(b)
    return np.concatenate([np.zeros((m, 1), int), b, np.full((m, 1), n)], 1)


def _golden_max(g, m, iters=48):
    lo = np.zeros(m); hi = np.ones(m)
    gr = (np.sqrt(5) - 1) / 2
    a1 = hi - gr * (hi - lo); a2 = lo + gr * (hi - lo)
    f1, f2 = g(a1), g(a2)
    for _ in range(iters):
        left = f1 > f2
        hi = np.where(left, a2, hi); lo = np.where(left, lo, a1)
        a1 = hi - gr * (hi - lo); a2 = lo + gr * (hi - lo)
        f1, f2 = g(a1), g(a2)
    return np.where(f1 > f2, a1, a2), np.maximum(f1, f2)


def _union_find_bars(m, W, eu, ev, ee, tol):
    """Kruskal on edges sorted by level; returns bars (birth, death, vertex of the minimum,
    index of the killing edge)."""
    order = np.argsort(ee, kind='stable')
    parent = list(range(m))
    birth = W.tolist()
    rep = list(range(m))
    eu_l, ev_l, ee_l = eu.tolist(), ev.tolist(), ee.tolist()
    bars = []
    for i in order.tolist():
        a = eu_l[i]
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        b = ev_l[i]
        while parent[b] != b:
            parent[b] = parent[parent[b]]; b = parent[b]
        if a == b:
            continue
        if birth[a] > birth[b]:
            a, b = b, a                               # a older (lower minimum)
        d = ee_l[i]
        if d - birth[b] > tol:
            bars.append((birth[b], d, rep[b], i))
        parent[b] = a
    r = 0
    while parent[r] != r:
        r = parent[r]
    bars.append((birth[r], float('inf'), rep[r], -1))
    bars.sort()
    return bars


def merge_tree_1d(x, k, tol=1e-12):
    """Exact H0 sublevel persistence of the 1-D k-means loss on the chamber c_1<=...<=c_k.
    Each finite bar carries the configuration of its saddle (where it merges with an older one)."""
    x = np.sort(np.asarray(x, float)); n = len(x)
    P1, P2 = _prefix(x)
    Bk = enumerate_partitions(n, k); m = len(Bk)
    cnt = np.zeros((m, k)); mu = np.zeros((m, k)); ss = np.zeros((m, k))
    for j in range(k):
        cnt[:, j], mu[:, j], ss[:, j] = _seg(P1, P2, Bk[:, j], Bk[:, j + 1])
    W = ss.sum(1) / n
    base = n + 1
    code = np.zeros(m, dtype=np.int64)
    for j in range(1, k):
        code = code * base + Bk[:, j]
    order = np.argsort(code); scode = code[order]
    EU, EV, EE, EJ, EL = [], [], [], [], []
    for j in range(1, k):
        u = np.nonzero(Bk[:, j] + 1 <= Bk[:, j + 1])[0]
        if len(u) == 0:
            continue
        v = order[np.searchsorted(scode, code[u] + base ** (k - 1 - j))]
        terms = [(cnt[u, l] / n, cnt[v, l] / n, (mu[u, l] - mu[v, l]) ** 2) for l in (j - 1, j)]
        Wu, Wv = W[u], W[v]

        def g(lam):
            out = lam * Wu + (1 - lam) * Wv
            for p, pp, d2 in terms:
                den = lam * p + (1 - lam) * pp
                out = out + np.where((p > 0) & (pp > 0), lam * (1 - lam) * p * pp / np.maximum(den, 1e-300), 0.0) * d2
            return out
        lam, gm = _golden_max(g, len(u))
        EU.append(u); EV.append(v); EE.append(np.maximum(gm, np.maximum(Wu, Wv)))
        EJ.append(np.full(len(u), j)); EL.append(lam)
    eu, ev, ee, ej, el = (np.concatenate(a) for a in (EU, EV, EE, EJ, EL))
    bars = _union_find_bars(m, W, eu, ev, ee, tol)
    out = []
    for b, d, r, i in bars:
        rec = dict(birth=b, death=d, pers=d - b, bp=Bk[r].tolist(), centroids=mu[r].copy(),
                   counts=cnt[r].copy(), var=ss[r] / np.maximum(cnt[r], 1), saddle=None)
        if i >= 0:
            u, v, j, lam = int(eu[i]), int(ev[i]), int(ej[i]), float(el[i])
            cs = np.where(cnt[u] > 0, mu[u], mu[v]).copy()
            for l in (j - 1, j):
                p, pp = cnt[u, l] / n, cnt[v, l] / n
                den = lam * p + (1 - lam) * pp
                cs[l] = (lam * p * mu[u, l] + (1 - lam) * pp * mu[v, l]) / den if den > 0 else np.nan
            rec['saddle'] = cs
        out.append(rec)
    return dict(n=n, k=k, n_vertices=int(m), n_edges=int(len(ee)), bars=out, x=x)


# ----------------------------------------------------------------------------- k = 2 in R^d
def merge_tree_k2(X, tol=1e-12):
    """Exact H0 merge tree of the k-means loss for k = 2 in R^d, d >= 2: vertices are the
    linearly separable dichotomies (unordered), edges join dichotomies that differ by one point."""
    X = np.asarray(X, float); n, d = X.shape
    S = np.array(list(itertools.combinations(range(n), d)))
    T = len(S)
    P0 = X[S[:, 0]]
    A = X[S[:, 1:]] - P0[:, None, :]
    if d == 2:
        w = np.stack([-A[:, 0, 1], A[:, 0, 0]], 1)
    elif d == 3:
        w = np.cross(A[:, 0], A[:, 1])
    else:
        w = np.linalg.svd(A)[2][:, -1, :]
    side = (w @ X.T - np.einsum('td,td->t', w, P0)[:, None]) > 0
    V = 2 ** d
    bits = np.repeat(side[:, None, :], V, axis=1)
    tt = np.arange(T)[:, None]; vv = np.arange(V)[None, :]
    for b in range(d):
        bits[tt, vv, S[:, b][:, None]] = ((np.arange(V) >> b) & 1).astype(bool)[None, :]
    rows = bits.reshape(T * V, n); del bits
    sq = (X ** 2).sum(1)
    cnt1 = rows.sum(1).astype(float); cnt0 = n - cnt1
    sum1 = np.zeros((T * V, d)); q1 = np.zeros(T * V)
    for s in range(0, T * V, 200000):
        R = rows[s:s + 200000].astype(np.float64)
        sum1[s:s + 200000] = R @ X; q1[s:s + 200000] = R @ sq
    sum0 = X.sum(0)[None, :] - sum1; q0 = sq.sum() - q1
    cnt = np.stack([cnt0, cnt1], 1)
    mu = np.stack([sum0 / np.maximum(cnt0, 1)[:, None], sum1 / np.maximum(cnt1, 1)[:, None]], 1)   # (rows,2,d)
    ss = np.stack([np.where(cnt0 > 0, q0 - (sum0 ** 2).sum(1) / np.maximum(cnt0, 1), 0.0),
                   np.where(cnt1 > 0, q1 - (sum1 ** 2).sum(1) / np.maximum(cnt1, 1), 0.0)], 1)
    Wrow = np.maximum(ss, 0).sum(1) / n
    canon = np.where(rows[:, :1], ~rows, rows)
    packed = np.ascontiguousarray(np.packbits(canon, axis=1))
    key = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    m = len(first); W = Wrow[first]
    # edges inside each tuple: variant v (bit b = 0) and v | (1 << b)
    RA, RB = [], []
    for b in range(d):
        v0 = np.array([v for v in range(V) if not (v >> b) & 1])
        ra = (np.arange(T)[:, None] * V + v0[None, :]).ravel()
        RA.append(ra); RB.append(ra + (1 << b))
    ra = np.concatenate(RA); rb = np.concatenate(RB)
    ia, ib = inv[ra], inv[rb]
    lo = np.minimum(ia, ib); hi = np.maximum(ia, ib)
    ek = lo.astype(np.int64) * m + hi
    _, ue = np.unique(ek, return_index=True)
    ra, rb, ia, ib = ra[ue], rb[ue], ia[ue], ib[ue]
    terms = [(cnt[ra, l] / n, cnt[rb, l] / n, ((mu[ra, l] - mu[rb, l]) ** 2).sum(1)) for l in (0, 1)]
    Wa, Wb = Wrow[ra], Wrow[rb]

    def g(lam):
        out = lam * Wa + (1 - lam) * Wb
        for p, pp, d2 in terms:
            den = lam * p + (1 - lam) * pp
            out = out + np.where((p > 0) & (pp > 0), lam * (1 - lam) * p * pp / np.maximum(den, 1e-300), 0.0) * d2
        return out
    lam, gm = _golden_max(g, len(ra))
    ee = np.maximum(gm, np.maximum(Wa, Wb))
    bars = _union_find_bars(m, W, ia, ib, ee, tol)
    out = []
    for b, dth, r, i in bars:
        row = first[r]
        lab = rows[row]
        rec = dict(birth=b, death=dth, pers=dth - b, labels=lab.copy(), centroids=mu[row].copy(),
                   counts=cnt[row].copy(), saddle=None)
        if i >= 0:
            a_, b_, l_ = ra[i], rb[i], float(lam[i])
            cs = np.zeros((2, d))
            for l in (0, 1):
                p, pp = cnt[a_, l] / n, cnt[b_, l] / n
                den = l_ * p + (1 - l_) * pp
                cs[l] = (l_ * p * mu[a_, l] + (1 - l_) * pp * mu[b_, l]) / den if den > 0 else np.nan
            # match the saddle's two centroids to those of the minimum
            c0 = rec['centroids']
            if ((cs - c0) ** 2).sum() > ((cs[::-1] - c0) ** 2).sum():
                cs = cs[::-1].copy()
            rec['saddle'] = cs
        out.append(rec)
    return dict(n=n, k=2, d=d, n_vertices=int(m), n_edges=int(len(ee)), bars=out, X=X)


# ----------------------------------------------------------------------------- statistics of a configuration
def voronoi_stats(X, C):
    """Fractions, means and covariances of the Voronoi clusters of C (k,d) on X (n,d)."""
    n, d = X.shape; k = len(C)
    a = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1).argmin(1)
    p = np.zeros(k); mu = np.array(C, float).copy(); cov = np.zeros((k, d, d))
    for j in range(k):
        Z = X[a == j]
        p[j] = len(Z) / n
        if len(Z):
            mu[j] = Z.mean(0)
            cov[j] = np.atleast_2d(np.cov(Z.T, bias=True)) if len(Z) > 1 else np.zeros((d, d))
    return p, mu, cov, a


def lam_frozen(p, mu, cov, saddle):
    """sum_j p_j delta_j^T Sigma_j^{-1} delta_j with the statistics of the minimum."""
    tot = 0.0
    for j in range(len(p)):
        dl = np.atleast_1d(saddle[j] - mu[j])
        if not np.all(np.isfinite(dl)) or np.allclose(dl, 0):
            continue
        Sg = np.atleast_2d(cov[j])
        if p[j] <= 0 or np.linalg.eigvalsh(Sg).min() <= 1e-12:
            return float('inf')
        tot += p[j] * dl @ np.linalg.solve(Sg, dl)
    return float(tot)


def lam_segment(X, C0, C1, nseg=400):
    """Geometric action along the straight segment C0 -> C1 with the statistics of the current
    Voronoi clusters at every point (so a centroid that starts to capture far points heats up).
    Upper bound of the action needed to reach C1."""
    C0 = np.asarray(C0, float); C1 = np.asarray(C1, float)
    ell = (C1 - C0) / nseg
    tot = 0.0
    for s in (np.arange(nseg) + 0.5) / nseg:
        C = C0 + s * (C1 - C0)
        p, mu, cov, _ = voronoi_stats(X, C)
        ll = bb = lb = 0.0
        for j in range(len(C)):
            if np.allclose(ell[j], 0):
                continue
            Sg = np.atleast_2d(cov[j])
            if p[j] <= 0 or np.linalg.eigvalsh(Sg).min() <= 1e-12:
                return float('inf')
            Dinv = 2 * p[j] * np.linalg.inv(Sg)
            b0 = -(C[j] - mu[j])
            ll += ell[j] @ Dinv @ ell[j]; bb += b0 @ Dinv @ b0; lb += ell[j] @ Dinv @ b0
        # centroids that do not move still contribute to |b0| (their drift is non-zero in general)
        for j in range(len(C)):
            if np.allclose(ell[j], 0) and p[j] > 0:
                Sg = np.atleast_2d(cov[j])
                if np.linalg.eigvalsh(Sg).min() > 1e-12:
                    b0 = -(C[j] - mu[j])
                    bb += b0 @ (2 * p[j] * np.linalg.inv(Sg)) @ b0
        tot += 0.5 * (np.sqrt(ll * bb) - lb)
    return float(tot)


# ----------------------------------------------------------------------------- quasi-potential on a grid (k=2, 1-D)
def quasi_potential_k2_1d(x, Cmin, birth, G=320, pad=0.5):
    """Lambda(C) = least action from the minimum Cmin to every grid node of the chamber c1 < c2
    (1-D data, k = 2), by Dijkstra on a 16-neighbour grid with the local geometric action.
    Returns Lambda at the exit set (nodes from which Lloyd reaches a loss below `birth`)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    x = np.sort(np.asarray(x, float)); n = len(x)
    P1, P2 = _prefix(x)
    g = np.linspace(x[0] - pad, x[-1] + pad, G); h = g[1] - g[0]
    I, J = np.meshgrid(np.arange(G), np.arange(G), indexing='ij')
    valid = I < J
    c1, c2 = g[I], g[J]

    def stats(c1, c2):
        i = np.searchsorted(x, (c1 + c2) / 2)
        z = np.zeros_like(i)
        n1, m1, s1 = _seg(P1, P2, z, i)
        n2, m2, s2 = _seg(P1, P2, i, z + n)
        return n1 / n, n2 / n, m1, m2, s1 / np.maximum(n1, 1), s2 / np.maximum(n2, 1)
    p1, p2, m1, m2, v1, v2 = stats(c1, c2)
    b1 = np.where(p1 > 0, -(c1 - m1), 0.0); b2 = np.where(p2 > 0, -(c2 - m2), 0.0)
    eps = 1e-9
    Di1 = np.where((p1 > 0) & (v1 > eps), 2 * p1 / np.maximum(v1, eps), np.inf)      # 1/D
    Di2 = np.where((p2 > 0) & (v2 > eps), 2 * p2 / np.maximum(v2, eps), np.inf)
    idx = -np.ones((G, G), dtype=np.int64); idx[valid] = np.arange(valid.sum())
    src, dst, cost = [], [], []
    offs = [(a, b) for a in range(-2, 3) for b in range(-2, 3) if (a, b) != (0, 0) and np.gcd(abs(a), abs(b)) == 1]
    for di, dj in offs:
        I2, J2 = I + di, J + dj
        ok = valid & (I2 >= 0) & (I2 < G) & (J2 >= 0) & (J2 < G)
        ok[ok] &= valid[I2[ok], J2[ok]]
        ia, ja, ib, jb = I[ok], J[ok], I2[ok], J2[ok]
        l1, l2 = di * h, dj * h
        A1 = 0.5 * (Di1[ia, ja] + Di1[ib, jb]); A2 = 0.5 * (Di2[ia, ja] + Di2[ib, jb])
        B1 = 0.5 * (b1[ia, ja] + b1[ib, jb]); B2 = 0.5 * (b2[ia, ja] + b2[ib, jb])
        with np.errstate(invalid='ignore'):
            t1 = np.where(l1 == 0, 0.0, l1 * l1 * A1); t2 = np.where(l2 == 0, 0.0, l2 * l2 * A2)
            # a frozen coordinate (infinite 1/D) cannot move; if it does not move it adds nothing
            A1f = np.where(np.isfinite(A1), A1, 0.0); A2f = np.where(np.isfinite(A2), A2, 0.0)
            ll = t1 + t2
            bb = B1 * B1 * A1f + B2 * B2 * A2f
            lb = l1 * B1 * A1f + l2 * B2 * A2f
            c = 0.5 * (np.sqrt(ll * bb) - lb)
        c = np.where(np.isfinite(ll), np.maximum(c, 0.0), np.inf)
        keep = np.isfinite(c)
        src.append(idx[ia, ja][keep]); dst.append(idx[ib, jb][keep]); cost.append(c[keep] + 1e-15)
    nv = int(valid.sum())
    Gm = coo_matrix((np.concatenate(cost), (np.concatenate(src), np.concatenate(dst))), shape=(nv, nv)).tocsr()
    i0 = int(np.clip(np.searchsorted(g, Cmin[0]), 1, G - 1)); j0 = int(np.clip(np.searchsorted(g, Cmin[1]), 1, G - 1))
    cand = [(a, b) for a in (i0 - 1, i0) for b in (j0 - 1, j0) if a < b]
    a0, b0 = min(cand, key=lambda t: (g[t[0]] - Cmin[0]) ** 2 + (g[t[1]] - Cmin[1]) ** 2)
    dist = dijkstra(Gm, directed=True, indices=idx[a0, b0])
    Lam = np.full((G, G), np.inf); Lam[valid] = dist
    # exit set: Lloyd from the node ends below the birth of the minimum
    a, b = c1.copy(), c2.copy()
    for _ in range(200):
        _, _, mm1, mm2, _, _ = stats(a, b)
        pa, pb = stats(a, b)[:2]
        na = np.where(pa > 0, mm1, a); nb = np.where(pb > 0, mm2, b)
        if np.max(np.abs(na - a)) + np.max(np.abs(nb - b)) < 1e-12:
            break
        a, b = na, nb
    i = np.searchsorted(x, (a + b) / 2); z = np.zeros_like(i)
    F = (_seg(P1, P2, z, i)[2] + _seg(P1, P2, i, z + n)[2]) / n
    exitset = valid & (F < birth * (1 - 1e-7))
    if not exitset.any():
        return dict(lam_exit=float('inf'), exit=None, Lam=Lam, grid=g)
    k = np.argmin(np.where(exitset, Lam, np.inf))
    ii, jj = np.unravel_index(k, Lam.shape)
    return dict(lam_exit=float(Lam[ii, jj]), exit=(float(g[ii]), float(g[jj])), Lam=Lam, grid=g, exitset=exitset)


# ----------------------------------------------------------------------------- dynamics, vectorised over runs
def loss_runs(X, C):
    return ((X[None, :, None, :] - C[:, None, :, :]) ** 2).sum(-1).min(-1).mean(1)


def lloyd_runs(X, C, iters=300, tol=1e-12, chunk=None):
    """Lloyd to convergence from every configuration C[r] (R,k,d). Returns C and the loss."""
    C = np.array(C, float); R, k, d = C.shape; n = len(X)
    if chunk is None:
        chunk = max(1, int(4e7 // (n * k * d)))
    out = np.empty_like(C); L = np.empty(R)
    for s in range(0, R, chunk):
        Cc = C[s:s + chunk]
        active = np.ones(len(Cc), bool)
        for _ in range(iters):
            d2 = ((X[None, :, None, :] - Cc[active][:, None, :, :]) ** 2).sum(-1)
            a = d2.argmin(-1)
            oh = (a[..., None] == np.arange(k))
            cnt = oh.sum(1).astype(float)
            sm = np.einsum('rnk,nd->rkd', oh.astype(float), X)
            new = np.where(cnt[..., None] > 0, sm / np.maximum(cnt, 1)[..., None], Cc[active])
            moved = np.abs(new - Cc[active]).reshape(len(new), -1).max(1) > tol
            Cc[active] = new
            idx = np.nonzero(active)[0]
            active[idx[~moved]] = False
            if not active.any():
                break
        out[s:s + chunk] = Cc
        L[s:s + chunk] = ((X[None, :, None, :] - Cc[:, None, :, :]) ** 2).sum(-1).min(-1).mean(1)
    return out, L


def ema_runs(X, C0, N0, alphas, B, R, rng, revive=False, full_batch=False, replace=False):
    """R independent runs of the EMA mini-batch update (sums S and counts N; centroid S/N).
    C0 (k,d) or (R,k,d); N0 (k,) or (R,k). Returns the final centroids (R,k,d)."""
    X = np.asarray(X, float); n, d = X.shape
    C0 = np.broadcast_to(np.asarray(C0, float), (R,) + np.shape(C0)[-2:]).copy()
    k = C0.shape[1]
    N = np.broadcast_to(np.asarray(N0, float), (R, k)).copy()
    S = N[..., None] * C0
    last = C0.copy()
    M = len(alphas); t = 0
    per_epoch = max(n // B, 1)
    ar = np.arange(k)
    while t < M:
        if not full_batch and not replace:
            perm = np.argsort(rng.random((R, n)), axis=1)[:, :per_epoch * B].reshape(R, per_epoch, B)
        for b in range(per_epoch):
            if t >= M:
                break
            ok = N > 1e-12
            C = np.where(ok[..., None], S / np.maximum(N, 1e-300)[..., None], last); last = C
            if full_batch:
                xb = np.broadcast_to(X[None], (R, n, d))
            elif replace:
                xb = X[rng.integers(0, n, (R, B))]
            else:
                xb = X[perm[:, b, :]]
            a = ((xb[:, :, None, :] - C[:, None, :, :]) ** 2).sum(-1).argmin(-1)
            oh = (a[..., None] == ar).astype(float)
            nb = oh.sum(1)
            sb = np.einsum('rbk,rbd->rkd', oh, xb)
            if full_batch:                      # same scale as a batch of size B
                nb = nb * (B / n); sb = sb * (B / n)
            al = alphas[t]
            N = (1 - al) * N + al * nb
            S = (1 - al) * S + al * sb
            dead0 = N <= 1e-12
            if dead0.any():
                N[dead0] = 1e-10; S[dead0] = 1e-10 * C[dead0]
            if revive and (t + 1) % 5 == 0:
                thr = 0.1 * N.mean(1, keepdims=True)
                rr, jj = np.nonzero(N < thr)
                for r, j in zip(rr, jj):
                    pr = N[r] / N[r].sum()
                    dnr = rng.choice(k, p=pr)
                    if dnr == j:
                        continue
                    cd = S[r, dnr] / N[r, dnr]
                    N[r, dnr] /= 2; N[r, j] = N[r, dnr]
                    sgn = np.where(np.arange(d) % 2 == 0, 1.0, -1.0)       # (1 +- delta) with alternating signs (paper, App. H.1)
                    S[r, j] = N[r, j] * (cd * (1 + sgn * 2.0 ** -7) + 1e-9)
                    S[r, dnr] = N[r, dnr] * cd * (1 - sgn * 2.0 ** -7)
            t += 1
    ok = N > 1e-12
    return np.where(ok[..., None], S / np.maximum(N, 1e-300)[..., None], last)


def window(alpha, B, n):
    """Total EMA window in points: W = (2 - alpha) B / (alpha (1 - B/n))."""
    return (2 - alpha) * B / (alpha * (1 - B / n))


def cosine(alpha0, M, eps=0.1):
    t = np.arange(M)
    return alpha0 * (eps + (1 - eps) * 0.5 * (1 + np.cos(np.pi * t / M)))


def law_alpha(k, B, n, T):
    return min(0.824 * k ** -0.46 * B ** 0.90 * n ** -0.45 * T ** -0.11, 1.0)


# ----------------------------------------------------------------------------- noise of the EMA under epoch sampling
def rho_epoch(alpha, P, f=None, q=None):
    """Variance of an EMA centroid when batches are drawn WITHOUT replacement within epochs
    of P batches (a fraction f = B/n of the data per batch; P*f <= 1), relative to independent
    batches (alpha/(2-alpha) * sigma^2/(B p)).  Within an epoch the batch deviation sums have
    covariance B sigma^2 (delta_ss' - f), which gives
        rho(q) = 1 - (2-alpha) f / alpha * [ (1-(1-alpha)^q)^2 + (1-alpha)^(2q) (1-beta)/(1+beta) ],
    beta = (1-alpha)^P, q = batches already drawn in the current epoch (1..P).
    q=None: average over the phase q; q='max': the largest value over the epoch."""
    f = 1.0 / P if f is None else f
    beta = (1 - alpha) ** P
    qs = np.arange(1, int(P) + 1) if (q is None or isinstance(q, str)) else np.atleast_1d(q)
    br = (1 - (1 - alpha) ** qs) ** 2 + (1 - alpha) ** (2 * qs) * (1 - beta) / (1 + beta)
    r = 1 - (2 - alpha) * f / alpha * br
    if q is None:
        return float(np.mean(r))
    if isinstance(q, str):
        return float(np.max(r))
    return r


def window_eff(alpha, B, n, replace=False, phase=None):
    """Effective window in points: the number of independent points whose mean has the
    variance of the EMA centroid (per unit cluster fraction).  phase=None: phase average;
    phase='max': the noisiest phase of the epoch."""
    W = (2 - alpha) * B / alpha
    if replace:
        return W
    return W / max(rho_epoch(alpha, max(n // B, 1), B / n, q=phase), 1e-12)


# ----------------------------------------------------------------------------- fast 1-D tools (first passage)
def lloyd_1d(x, P1, P2, C, iters=300):
    """Exact 1-D Lloyd from every row of C (R,k), by prefix sums. Returns (C, loss)."""
    n = len(x)
    C = np.sort(np.array(C, float), axis=1); R, k = C.shape
    z = np.zeros((R, 1), dtype=np.int64); e = np.full((R, 1), n, dtype=np.int64)
    for _ in range(iters):
        idx = np.searchsorted(x, (C[:, :-1] + C[:, 1:]) / 2)
        l = np.concatenate([z, idx], 1); r = np.concatenate([idx, e], 1)
        cnt = r - l
        new = np.sort(np.where(cnt > 0, (P1[r] - P1[l]) / np.maximum(cnt, 1), C), axis=1)
        done = np.max(np.abs(new - C)) < 1e-12
        C = new
        if done:
            break
    idx = np.searchsorted(x, (C[:, :-1] + C[:, 1:]) / 2)
    l = np.concatenate([z, idx], 1); r = np.concatenate([idx, e], 1)
    cnt = r - l; s = P1[r] - P1[l]
    ss = np.where(cnt > 0, (P2[r] - P2[l]) - s * s / np.maximum(cnt, 1), 0.0)
    return C, ss.sum(1) / n


def first_passage_1d(x, C0, p, alpha, B, M, R, rng, birth, replace=True, check_every=1):
    """EMA dynamics from the minimum C0 (k,), constant alpha; returns for every run the first
    update after which Lloyd from the current centroids ends below `birth` (M+1 if never)."""
    x = np.asarray(x, float); n = len(x); k = len(C0)
    P1, P2 = _prefix(x)
    N = np.tile(B * np.asarray(p, float), (R, 1)); S = N * np.asarray(C0, float)[None, :]
    last = np.tile(np.asarray(C0, float), (R, 1))
    fp = np.full(R, M + 1, dtype=np.int64)
    alive = np.ones(R, bool)
    per_epoch = max(n // B, 1); ar = np.arange(k)
    t = 0
    while t < M and alive.any():
        if not replace:
            perm = np.argsort(rng.random((R, n)), axis=1)[:, :per_epoch * B].reshape(R, per_epoch, B)
        for b in range(per_epoch):
            if t >= M or not alive.any():
                break
            ia = np.nonzero(alive)[0]
            C = np.where(N[ia] > 1e-12, S[ia] / np.maximum(N[ia], 1e-300), last[ia]); last[ia] = C
            xb = x[rng.integers(0, n, (len(ia), B))] if replace else x[perm[ia, b, :]]
            a = ((xb[:, :, None] - C[:, None, :]) ** 2).argmin(-1)
            oh = (a[..., None] == ar)
            nb = oh.sum(1).astype(float); sb = (oh * xb[..., None]).sum(1)
            N[ia] = (1 - alpha) * N[ia] + alpha * nb
            S[ia] = (1 - alpha) * S[ia] + alpha * sb
            t += 1
            if t % check_every == 0:
                Cn = np.where(N[ia] > 1e-12, S[ia] / np.maximum(N[ia], 1e-300), last[ia])
                _, L = lloyd_1d(x, P1, P2, Cn)
                out = L < birth * (1 - 1e-7)
                fp[ia[out]] = t
                alive[ia[out]] = False
    return fp


def quasi_potential_box(x, Cmin, birth, target, G=400, margin=1.0, extra=0.3):
    """Quasi-potential for k = 2 on a fine grid of a box around the minimum and `target`
    (the saddle); see quasi_potential_k2_1d. Returns the least action to the exit set."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    x = np.sort(np.asarray(x, float)); n = len(x)
    P1, P2 = _prefix(x)
    Cmin = np.asarray(Cmin, float); target = np.asarray(target, float)
    span = np.abs(target - Cmin).max()
    lo = np.minimum(Cmin, target) - margin * span - extra; hi = np.maximum(Cmin, target) + margin * span + extra
    g1 = np.linspace(lo[0], hi[0], G); g2 = np.linspace(lo[1], hi[1], G)
    h1, h2 = g1[1] - g1[0], g2[1] - g2[0]
    c1, c2 = np.meshgrid(g1, g2, indexing='ij')
    valid = c1 < c2
    i = np.searchsorted(x, (c1 + c2) / 2); z = np.zeros_like(i)
    n1, m1, s1 = _seg(P1, P2, z, i); n2, m2, s2 = _seg(P1, P2, i, z + n)
    p1, p2 = n1 / n, n2 / n; v1, v2 = s1 / np.maximum(n1, 1), s2 / np.maximum(n2, 1)
    b1 = np.where(p1 > 0, -(c1 - m1), 0.0); b2 = np.where(p2 > 0, -(c2 - m2), 0.0)
    eps = 1e-9
    A1 = np.where((p1 > 0) & (v1 > eps), 2 * p1 / np.maximum(v1, eps), np.inf)
    A2 = np.where((p2 > 0) & (v2 > eps), 2 * p2 / np.maximum(v2, eps), np.inf)
    idx = -np.ones((G, G), dtype=np.int64); idx[valid] = np.arange(valid.sum())
    I, J = np.meshgrid(np.arange(G), np.arange(G), indexing='ij')
    src, dst, cost = [], [], []
    R_ = 3
    offs = [(a, b) for a in range(-R_, R_ + 1) for b in range(-R_, R_ + 1) if (a, b) != (0, 0) and np.gcd(abs(a), abs(b)) == 1]
    for di, dj in offs:
        I2, J2 = I + di, J + dj
        ok = valid & (I2 >= 0) & (I2 < G) & (J2 >= 0) & (J2 < G)
        ok[ok] &= valid[I2[ok], J2[ok]]
        ia, ja, ib, jb = I[ok], J[ok], I2[ok], J2[ok]
        l1, l2 = di * h1, dj * h2
        a1 = 0.5 * (A1[ia, ja] + A1[ib, jb]); a2 = 0.5 * (A2[ia, ja] + A2[ib, jb])
        B1 = 0.5 * (b1[ia, ja] + b1[ib, jb]); B2 = 0.5 * (b2[ia, ja] + b2[ib, jb])
        a1f = np.where(np.isfinite(a1), a1, 0.0); a2f = np.where(np.isfinite(a2), a2, 0.0)
        with np.errstate(invalid='ignore'):
            ll = (l1 * l1 * a1 if l1 != 0 else 0.0) + (l2 * l2 * a2 if l2 != 0 else 0.0)
            bb = B1 * B1 * a1f + B2 * B2 * a2f
            lb = l1 * B1 * a1f + l2 * B2 * a2f
            c = 0.5 * (np.sqrt(ll * bb) - lb)
        keep = np.isfinite(ll) & np.isfinite(c)
        src.append(idx[ia, ja][keep]); dst.append(idx[ib, jb][keep]); cost.append(np.maximum(c[keep], 0.0) + 1e-15)
    nv = int(valid.sum())
    Gm = coo_matrix((np.concatenate(cost), (np.concatenate(src), np.concatenate(dst))), shape=(nv, nv)).tocsr()
    # start: the four nodes around the minimum, with the (frozen) action from the true minimum to each
    i0 = int(np.clip(np.searchsorted(g1, Cmin[0]), 1, G - 1)); j0 = int(np.clip(np.searchsorted(g2, Cmin[1]), 1, G - 1))
    ii = np.searchsorted(x, Cmin.mean())
    pm = np.array([ii, n - ii]) / n
    vm = np.array([_seg(P1, P2, np.array([0]), np.array([ii]))[2][0] / max(ii, 1), _seg(P1, P2, np.array([ii]), np.array([n]))[2][0] / max(n - ii, 1)])
    best = None
    dist = np.full(nv, np.inf)
    for a in (i0 - 1, i0):
        for b in (j0 - 1, j0):
            if idx[a, b] < 0:
                continue
            d0 = pm[0] * (g1[a] - Cmin[0]) ** 2 / vm[0] + pm[1] * (g2[b] - Cmin[1]) ** 2 / vm[1]
            dist = np.minimum(dist, d0 + dijkstra(Gm, directed=True, indices=idx[a, b]))
    Lam = np.full((G, G), np.inf); Lam[valid] = dist
    Cf, F = lloyd_1d(x, P1, P2, np.stack([c1[valid], c2[valid]], 1))
    ex = np.zeros((G, G), bool); ex[valid] = F < birth * (1 - 1e-7)
    if not ex.any():
        return dict(lam_exit=float('inf'), exit=None, touches_border=False)
    kk = np.argmin(np.where(ex, Lam, np.inf)); a, b = np.unravel_index(kk, Lam.shape)
    border = a in (0, G - 1) or b in (0, G - 1)
    return dict(lam_exit=float(Lam[a, b]), exit=(float(g1[a]), float(g2[b])), touches_border=bool(border), h=(float(h1), float(h2)))


def ema_runs_1d(x, C0, N0, alphas, B, R, rng, replace=False, revive=False):
    """The EMA update for 1-D data and any k, fast: assignment by one global searchsorted,
    sums by bincount. C0 (k,) or (R,k); N0 (k,) or (R,k). Returns the final centroids (R,k)."""
    x = np.asarray(x, float); n = len(x)
    C0 = np.broadcast_to(np.asarray(C0, float), (R, np.shape(C0)[-1])).copy(); k = C0.shape[1]
    N = np.broadcast_to(np.asarray(N0, float), (R, k)).copy(); S = N * C0; last = C0.copy()
    BIG = (x.max() - x.min()) * 4 + 1000.0; off = (np.arange(R) * BIG)[:, None]; x0 = x.min()
    rk = (np.arange(R) * k)[:, None]
    M = len(alphas); t = 0; per_epoch = max(n // B, 1)
    while t < M:
        if not replace:
            perm = np.argsort(rng.random((R, n)), axis=1)[:, :per_epoch * B].reshape(R, per_epoch, B)
        for b in range(per_epoch):
            if t >= M:
                break
            C = np.where(N > 1e-12, S / np.maximum(N, 1e-300), last); last = C
            xb = x[rng.integers(0, n, (R, B))] if replace else x[perm[:, b, :]]
            order = np.argsort(C, axis=1); Cs = np.take_along_axis(C, order, 1)
            mid = np.clip((Cs[:, :-1] + Cs[:, 1:]) / 2, x0 - 400.0, x0 + BIG / 4 + 400.0)
            rank = np.searchsorted((mid - x0 + off).ravel(), (xb - x0 + off).ravel()).reshape(R, B) - np.arange(R)[:, None] * (k - 1)
            a = np.take_along_axis(order, np.clip(rank, 0, k - 1), 1)
            flat = (a + rk).ravel()
            nb = np.bincount(flat, minlength=R * k).reshape(R, k).astype(float)
            sb = np.bincount(flat, weights=xb.ravel(), minlength=R * k).reshape(R, k)
            al = alphas[t]
            N = (1 - al) * N + al * nb; S = (1 - al) * S + al * sb
            dead0 = N <= 1e-12
            if dead0.any():
                N[dead0] = 1e-10; S[dead0] = 1e-10 * C[dead0]
            if revive and (t + 1) % 5 == 0:
                rr, jj = np.nonzero(N < 0.1 * N.mean(1, keepdims=True))
                for r, j in zip(rr, jj):
                    dnr = rng.choice(k, p=N[r] / N[r].sum())
                    if dnr == j:
                        continue
                    cd = S[r, dnr] / N[r, dnr]
                    N[r, dnr] /= 2; N[r, j] = N[r, dnr]
                    S[r, j] = N[r, j] * (cd * (1 + 2.0 ** -7) + 1e-9); S[r, dnr] = N[r, dnr] * cd * (1 - 2.0 ** -7)
            t += 1
    return np.where(N > 1e-12, S / np.maximum(N, 1e-300), last)
