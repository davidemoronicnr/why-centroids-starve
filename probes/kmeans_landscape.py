"""Exact H0 persistence (merge tree) of the 1-D k-means loss landscape.

For sorted data x_1<=...<=x_n and k centroids, the loss
    F(C) = (1/n) sum_i min_j (x_i - c_j)^2
is the minimum, over assignments a, of the convex quadratics
    Q_a(C) = W(a) + sum_j p_j(a) (c_j - mu_j(a))^2 .
So {F <= t} is the union of the ellipsoids {Q_a <= t} and its connectivity can be read
from (i) the birth value W(a) of each ellipsoid and (ii) the level at which two
ellipsoids first meet,
    e(a,a') = min_C max(Q_a, Q_a') = max_{lam in [0,1]} g(lam),
    g(lam) = lam W + (1-lam) W' + sum_l [lam(1-lam) p_l p'_l / (lam p_l + (1-lam) p'_l)] (mu_l - mu'_l)^2 .
In 1-D, on the chamber c_1<=...<=c_k, Voronoi assignments are the contiguous
partitions (b_1<=...<=b_{k-1}), and it is enough to use pairs that differ by moving one
point across one boundary (a path crosses one wall c_j+c_{j+1}=2x_i at a time).
"""
import itertools
import numpy as np


def prefix(x):
    return (np.concatenate([[0.0], np.cumsum(x)]),
            np.concatenate([[0.0], np.cumsum(x * x)]))


def seg(P1, P2, l, r):
    c = (r - l).astype(float)
    s = P1[r] - P1[l]
    q = P2[r] - P2[l]
    cc = np.maximum(c, 1.0)
    mu = np.where(c > 0, s / cc, 0.0)
    ss = np.where(c > 0, np.maximum(q - s * s / cc, 0.0), 0.0)
    return c, mu, ss


def enumerate_partitions(n, k):
    """All nondecreasing (k-1)-tuples of breakpoints in [0,n]; returns (m, k+1) int array
    with b_0=0 and b_k=n added."""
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


def merge_tree(x, k, tol=1e-12):
    """Exact H0 sublevel persistence of the 1-D k-means loss on the chamber.
    Returns dict with bars (birth, death, breakpoints of the minimum) sorted by birth."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    P1, P2 = prefix(x)
    Bk = enumerate_partitions(n, k)                 # (m, k+1)
    m = len(Bk)
    cnt = np.zeros((m, k)); mu = np.zeros((m, k)); ss = np.zeros((m, k))
    for j in range(k):
        cnt[:, j], mu[:, j], ss[:, j] = seg(P1, P2, Bk[:, j], Bk[:, j + 1])
    W = ss.sum(1) / n
    base = n + 1
    code = np.zeros(m, dtype=np.int64)
    for j in range(1, k):
        code = code * base + Bk[:, j]
    order = np.argsort(code)
    scode = code[order]

    eu, ev, ee = [], [], []
    for j in range(1, k):                            # move boundary j by +1: point goes cluster j+1 -> j
        mask = Bk[:, j] + 1 <= Bk[:, j + 1]
        u = np.nonzero(mask)[0]
        if len(u) == 0:
            continue
        mult = base ** (k - 1 - j)
        v = order[np.searchsorted(scode, code[u] + mult)]
        # clusters j-1 and j (0-based) change
        terms = []
        for l in (j - 1, j):
            p, pp = cnt[u, l] / n, cnt[v, l] / n
            d2 = (mu[u, l] - mu[v, l]) ** 2
            terms.append((p, pp, d2))
        Wu, Wv = W[u], W[v]

        def g(lam):
            out = lam * Wu + (1 - lam) * Wv
            for p, pp, d2 in terms:
                den = lam * p + (1 - lam) * pp
                h = np.where((p > 0) & (pp > 0), lam * (1 - lam) * p * pp / np.maximum(den, 1e-300), 0.0)
                out = out + h * d2
            return out
        lo = np.zeros(len(u)); hi = np.ones(len(u))
        gr = (np.sqrt(5) - 1) / 2
        a1 = hi - gr * (hi - lo); a2 = lo + gr * (hi - lo)
        f1, f2 = g(a1), g(a2)
        for _ in range(48):
            left = f1 > f2                             # maximise
            hi = np.where(left, a2, hi); lo = np.where(left, lo, a1)
            a1n = hi - gr * (hi - lo); a2n = lo + gr * (hi - lo)
            f1, f2 = g(a1n), g(a2n)
            a1, a2 = a1n, a2n
        e = np.maximum(np.maximum(f1, f2), np.maximum(Wu, Wv))
        eu.append(u); ev.append(v); ee.append(e)
    eu = np.concatenate(eu); ev = np.concatenate(ev); ee = np.concatenate(ee)

    # union-find over events (vertices at W, edges at e)
    vals = np.concatenate([W, ee])
    typ = np.concatenate([np.zeros(m, int), np.ones(len(ee), int)])
    ev_order = np.lexsort((typ, vals))
    parent = np.arange(m)
    birth = W.copy()
    rep = np.arange(m)
    bars = []

    def find(a):
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r
    eu_l, ev_l, ee_l = eu.tolist(), ev.tolist(), ee.tolist()
    for idx in ev_order.tolist():
        if idx < m:
            continue
        i = idx - m
        ru, rv = find(eu_l[i]), find(ev_l[i])
        if ru == rv:
            continue
        if birth[ru] > birth[rv]:
            ru, rv = rv, ru                              # ru older
        d = ee_l[i]
        if d - birth[rv] > tol:
            bars.append((float(birth[rv]), float(d), int(rep[rv])))
        parent[rv] = ru
    root = find(0)
    bars.append((float(birth[root]), float('inf'), int(rep[root])))
    bars.sort()
    out = []
    for b, d, r in bars:
        out.append(dict(birth=b, death=d, pers=d - b, bp=Bk[r].tolist(),
                        centroids=mu[r].tolist(), counts=cnt[r].tolist(),
                        var=(ss[r] / np.maximum(cnt[r], 1)).tolist()))
    return dict(n=n, k=k, n_vertices=int(m), n_edges=int(len(ee)), bars=out, x=x)


def loss(x, C):
    return float(np.mean(np.min((x[:, None] - np.asarray(C)[None, :]) ** 2, axis=1)))


def grid_merge_tree(x, k, G, pad=0.5, tol=1e-9):
    """Brute-force H0 sublevel persistence of F on a regular grid of the chamber."""
    x = np.sort(np.asarray(x, float)); n = len(x)
    g = np.linspace(x.min() - pad, x.max() + pad, G)
    d2 = (x[None, :] - g[:, None]) ** 2                # (G, n)
    if k == 2:
        F = np.minimum(d2[:, None, :], d2[None, :, :]).mean(2)
        I, J = np.meshgrid(np.arange(G), np.arange(G), indexing='ij')
        valid = I <= J
    elif k == 3:
        F = np.empty((G, G, G))
        for i in range(G):
            m12 = np.minimum(d2[i][None, :], d2)        # (G, n) over c2
            F[i] = np.minimum(m12[:, None, :], d2[None, :, :]).mean(2)
        I, J, K = np.meshgrid(np.arange(G), np.arange(G), np.arange(G), indexing='ij')
        valid = (I <= J) & (J <= K)
    else:
        raise ValueError
    shape = F.shape
    flat = F.ravel(); vflat = valid.ravel()
    ids = np.nonzero(vflat)[0]
    order = ids[np.argsort(flat[ids], kind='stable')]
    parent = -np.ones(flat.size, dtype=np.int64)
    birth = np.zeros(flat.size)
    strides = [int(np.prod(shape[a + 1:])) for a in range(len(shape))]
    bars = []

    def find(a):
        r = a
        while parent[r] != r:
            r = parent[r]
        while parent[a] != r:
            parent[a], a = r, parent[a]
        return r
    for v in order.tolist():
        parent[v] = v; birth[v] = flat[v]
        coords = np.unravel_index(v, shape)
        for ax in range(len(shape)):
            for dlt in (-1, 1):
                c = coords[ax] + dlt
                if c < 0 or c >= shape[ax]:
                    continue
                w = v + dlt * strides[ax]
                if not vflat[w] or parent[w] < 0:
                    continue
                rv, rw = find(v), find(w)
                if rv == rw:
                    continue
                if birth[rv] > birth[rw]:
                    rv, rw = rw, rv
                if flat[v] - birth[rw] > tol:
                    bars.append((float(birth[rw]), float(flat[v])))
                parent[rw] = rv
    bars.append((float(flat[order[0]]), float('inf')))
    bars.sort()
    return bars, g[1] - g[0]
