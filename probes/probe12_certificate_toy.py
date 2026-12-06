r"""Probe 12: the delete-insert certificate against the exact 1-D merge tree (toy; 23 Nov 2026).

Written before it ran (Davide's brief of 23 Nov, section 3). It tests the certificate, not the embeddings (rule 7).

The certificate [derived; the lemmas are asserted numerically below]. F(C) = (1/n) sum_i min_j |x_i - c_j|^2.
  L1  adding a centroid never raises F;
  L2  moving c_j along any path, the others fixed, keeps F <= F(C \ c_j) = F(C) + delta_j, delta_j the sum over the
      rows of cluster j of (second nearest - nearest squared distance), over n;
  L3  if no row of a deleted cluster has another deleted centroid as its second nearest, deleting the set S costs
      exactly sum_{j in S} delta_j;
  L4  on the segment from C to its Lloyd update, F <= Q_a <= F(C) (Q_a convex, minimised at the update).
A round that moves a set S of pairwise non-adjacent centroids and then runs Lloyd iterations joins C_s to C_{s+1}
inside {F <= F(C_s) + sum_S delta}. Chaining from C_0: with b = max over rounds of (F(C_s) + sum delta) - F(C_0),
C_0 and C_final are in one connected component of {F <= F(C_0) + b}.
Added here (and in at_scale/landscape_certificate.py): b_seq, the same with the moves of a round made one at a time
in acceptance order; the level of move i is the exact loss of the configuration without the moving centroid (by L3,
from the nearest and second nearest of C_s and the distances to the centroids already inserted). b_seq <= b.

The chain in miniature (the at-scale algorithm with k = 3 in 1-D):
  - exact nearest and second nearest; delta_j; the split gain and the two children of every cluster as in the audit
    of gpu_driver.audit (children c_j +- sqrt(2 lam / pi) u, u the top eigenvector (here 1), then 10 Lloyd
    iterations of the two children on the cluster's rows; gain = SSE_j - SSE of the two children; 0 below 2 rows);
  - adjacency: j and g are adjacent if a row of one has the other as its second nearest;
  - Q1: j in ascending delta_j; donor = the cluster of largest split gain that is not j and not adjacent to j;
    c_j moves to the donor's child whose insertion (donor kept) lowers the donor's rows' loss most; the exact loss
    after the move; the first j for which it is below F(C_0) gives P_ub = delta_j;
  - Q2: thresholds theta = 1e-3, 1e-2, 1e-1, 1, 10 times F(C_0) (the at-scale grid, 1e-7 to 1e-3, is in units of
    rows: one row is about 1e-6 F at n = 10^6, and about 2e-3 F here, n = 600). At each theta, rounds until no pair
    is accepted or five rounds; candidates t with delta_t <= theta F(C_0) in ascending delta, donors by descending
    split gain, a pair accepted while gain_g > delta_t; the audit's blocking (PISCES's: donor, target and the second
    nearest of the target's rows are blocked) plus the reverse condition (no row of t has an already deleted centroid
    as second nearest) and donor-target non-adjacency, so that L3 holds; move, two Lloyd iterations, exact loss;
    a round whose end is not below its start is undone and retried with the first half of its pairs.
  - asserted in every round: L1-L2 (loss after the moves <= F(C_s) + sum delta), L3 (exact loss of C_s \ S equals
    F(C_s) + sum delta), L4 (no Lloyd iteration raises the loss; the loss at the midpoint of each Lloyd segment is
    at most the loss at its start), b_seq <= b; all to 1e-12 relative.

Validation against the exact tree (probes/kmeans_landscape.py, validated by brute force in probe 1):
  the component of a configuration C at level t is the component of the vertex of its Voronoi partition in the
  graph of the tree (vertices at W(a), edges between partitions that differ by one point across one boundary, at
  their meeting level e); the exact merge level of C_0 and C_final is the least t >= max(F(C_0), F(C_final)) at which
  their vertices are connected (computed by union-find over the edges in order). The graph is rebuilt here from the
  library's own functions and its bars are asserted equal to merge_tree's.

Settings. 40 data sets from probe2_escape.make (4-6 Gaussian blobs of unit variance, gaps 2-7, unequal weights),
n = 600, k = 3, numpy.random.default_rng(12) (probe 5 used 11). Starts C_0:
  A  Lloyd endpoints (probe2_escape.lloyd, to convergence) from 5 random starts per data set (3 distinct data rows);
  B  every bar of the exact tree with finite death, persistence above 1e-3 of its birth and no empty cluster (the
     spurious minima; their exact persistence is known).

Prediction and kill.
  K   (kill) one case, A or B, with C_0 and C_final not connected at F(C_0) + b, or at F(C_0) + b_seq, or a case B
      whose exact persistence exceeds P_ub: the certificate is wrong and nothing at scale is interpretable.
  V1  at least 20 of the 40 data sets have one start or more, A or B, whose chain accepts a round (otherwise the test
      is too weak and more data sets are needed before the at-scale step).
  Reported, no threshold: the ratio (exact merge level - F(C_0)) / b and / b_seq over the non-trivial chains; for B,
  exact persistence / P_ub (probe 5 found a median 0.105 for its best delete-insert bound). Conjecture: medians below
  0.5.

Output: probes/probe12_results.json and probes/probe12_analysis.txt. Unlike the earlier probes, it refuses to
overwrite them. Run from the repository root:  .venv/bin/python probes/probe12_certificate_toy.py
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kmeans_landscape import prefix, seg, enumerate_partitions, merge_tree   # noqa: E402
from probe2_escape import make, lloyd as lloyd_conv                           # noqa: E402

OUT_JSON = os.path.join(HERE, 'probe12_results.json')
OUT_TXT = os.path.join(HERE, 'probe12_analysis.txt')
K, N, NDATA, NSTART = 3, 600, 40, 5
THETAS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
ROUNDS = 5
RTOL = 1e-12


# ------------------------------------------------------------------ the exact graph of the 1-D landscape
def landscape_graph(x, k):
    """Vertices (contiguous partitions, birth W) and edges (one point across one boundary, meeting level e), built as
    in kmeans_landscape.merge_tree; returns W, Bk, edge arrays, and a lookup from breakpoints to vertex index."""
    x = np.sort(np.asarray(x, float)); n = len(x)
    P1, P2 = prefix(x)
    Bk = enumerate_partitions(n, k)
    m = len(Bk)
    cnt = np.zeros((m, k)); mu = np.zeros((m, k)); ss = np.zeros((m, k))
    for j in range(k):
        cnt[:, j], mu[:, j], ss[:, j] = seg(P1, P2, Bk[:, j], Bk[:, j + 1])
    W = ss.sum(1) / n
    base = n + 1
    code = np.zeros(m, dtype=np.int64)
    for j in range(1, k):
        code = code * base + Bk[:, j]
    order = np.argsort(code); scode = code[order]
    eu, ev, ee = [], [], []
    for j in range(1, k):
        mask = Bk[:, j] + 1 <= Bk[:, j + 1]
        u = np.nonzero(mask)[0]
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
        lo = np.zeros(len(u)); hi = np.ones(len(u)); gr = (math.sqrt(5) - 1) / 2
        a1 = hi - gr * (hi - lo); a2 = lo + gr * (hi - lo); f1, f2 = g(a1), g(a2)
        for _ in range(48):
            left = f1 > f2
            hi = np.where(left, a2, hi); lo = np.where(left, lo, a1)
            a1, a2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
            f1, f2 = g(a1), g(a2)
        eu.append(u); ev.append(v); ee.append(np.maximum(np.maximum(f1, f2), np.maximum(Wu, Wv)))
    eu = np.concatenate(eu); ev = np.concatenate(ev); ee = np.concatenate(ee)
    lookup = dict(zip(code.tolist(), range(m)))
    return dict(x=x, n=n, k=k, W=W, Bk=Bk, eu=eu, ev=ev, ee=ee, code_base=base, lookup=lookup,
                edge_order=np.argsort(ee, kind='stable'))


def find(parent, a):
    r = a
    while parent[r] != r:
        r = parent[r]
    while parent[a] != r:
        parent[a], a = r, parent[a]
    return r


def bars_from_graph(G, tol=1e-12):
    """H0 bars from the graph (elder rule), to check the graph against merge_tree."""
    m = len(G['W']); W = G['W']
    vals = np.concatenate([W, G['ee']]); typ = np.concatenate([np.zeros(m, int), np.ones(len(G['ee']), int)])
    parent = np.arange(m); birth = W.copy(); bars = []
    eu, ev, ee = G['eu'].tolist(), G['ev'].tolist(), G['ee'].tolist()
    for idx in np.lexsort((typ, vals)).tolist():
        if idx < m:
            continue
        i = idx - m
        ru, rv = find(parent, eu[i]), find(parent, ev[i])
        if ru == rv:
            continue
        if birth[ru] > birth[rv]:
            ru, rv = rv, ru
        if ee[i] - birth[rv] > tol:
            bars.append((float(birth[rv]), float(ee[i])))
        parent[rv] = ru
    bars.append((float(W.min()), float('inf')))
    return sorted(bars)


def vertex(G, C):
    """Index of the Voronoi partition of the configuration C (sorted) in the graph."""
    c = np.sort(np.asarray(C, float))
    x = G['x']
    bps = [int(np.searchsorted(x, 0.5 * (c[j] + c[j + 1]), side='left')) for j in range(len(c) - 1)]
    code = 0
    for b in bps:
        code = code * G['code_base'] + b
    return G['lookup'][code]


def merge_level(G, C0, C1, F0, F1):
    """Least t >= max(F0, F1) at which C0 and C1 lie in one component of {F <= t} (exact, on the graph)."""
    a, b = vertex(G, C0), vertex(G, C1)
    lo = max(F0, F1)
    if a == b:
        return lo
    parent = np.arange(len(G['W']))
    eu, ev, ee = G['eu'], G['ev'], G['ee']
    for i in G['edge_order'].tolist():
        ru, rv = find(parent, int(eu[i])), find(parent, int(ev[i]))
        if ru != rv:
            parent[rv] = ru
            if find(parent, a) == find(parent, b):
                return max(lo, float(ee[i]))
    raise AssertionError('vertices never connected')


# ------------------------------------------------------------------ the chain (1-D NumPy mirror of the at-scale code)
def exact2(x, C):
    D = (x[:, None] - np.asarray(C, float)[None, :]) ** 2
    o = np.argsort(D, axis=1, kind='stable')
    l1, l2 = o[:, 0], o[:, 1]
    r = np.arange(len(x))
    return l1, D[r, l1], l2, D[r, l2]


def F(x, C):
    return float(np.min((x[:, None] - np.asarray(C, float)[None, :]) ** 2, axis=1).mean())


def lloyd_step(x, C):
    l1 = np.argmin((x[:, None] - C[None, :]) ** 2, axis=1)
    cnt = np.bincount(l1, minlength=len(C)).astype(float)
    s = np.bincount(l1, weights=x, minlength=len(C))
    return np.where(cnt > 0, s / np.maximum(cnt, 1), C)


def split_gains(x, C, l1):
    k = len(C); n = len(x)
    gain = np.zeros(k); cp = C.copy(); cm = C.copy()
    for j in range(k):
        xs = x[l1 == j]
        if len(xs) < 2:
            continue
        lam = float(np.mean((xs - xs.mean()) ** 2))
        off = math.sqrt(2 * lam / math.pi)
        a, b = C[j] + off, C[j] - off
        for _ in range(11):
            side = (xs - a) ** 2 < (xs - b) ** 2
            if _ == 10:
                break
            if side.any():
                a = xs[side].mean()
            if (~side).any():
                b = xs[~side].mean()
        gain[j] = float(((xs - C[j]) ** 2).sum() - np.minimum((xs - a) ** 2, (xs - b) ** 2).sum())
        cp[j], cm[j] = a, b
    return gain / n, cp, cm


def child_for(x, C, l1, g, cp, cm):
    xs = x[l1 == g]
    base = (xs - C[g]) ** 2
    rp = np.maximum(0, base - (xs - cp[g]) ** 2).sum(); rm = np.maximum(0, base - (xs - cm[g]) ** 2).sum()
    return cp[g] if rp >= rm else cm[g]


def adjacency_sets(l1, l2, k):
    """second[j]: the set of second nearest of the rows of j."""
    return [set(np.unique(l2[l1 == j]).tolist()) for j in range(k)]


def adjacent(sec, j, g):
    return g in sec[j] or j in sec[g]


def q1(x, C0):
    k = len(C0); n = len(x)
    l1, d1, l2, d2 = exact2(x, C0)
    F0 = float(d1.mean())
    delta = np.bincount(l1, weights=d2 - d1, minlength=k) / n
    gain, cp, cm = split_gains(x, C0, l1)
    sec = adjacency_sets(l1, l2, k)
    for j in np.argsort(delta, kind='stable').tolist():
        donors = [g for g in np.argsort(-gain, kind='stable').tolist() if g != j and not adjacent(sec, j, g) and gain[g] > 0]
        if not donors:
            continue
        g = donors[0]
        C = C0.copy(); C[j] = child_for(x, C0, l1, g, cp, cm)
        Fm = F(x, C)
        assert Fm <= F0 + delta[j] + RTOL * F0, 'L1-L2 violated'
        # L2 along the straight path, 17 points
        for s in np.linspace(0, 1, 17):
            Cs = C0.copy(); Cs[j] = (1 - s) * C0[j] + s * C[j]
            assert F(x, Cs) <= F0 + delta[j] + RTOL * F0, 'L2 violated on the path'
        if Fm < F0:
            return dict(P_ub=float(delta[j]), j=int(j), donor=int(g), size=int((l1 == j).sum()), F_after=Fm, F0=F0)
    return dict(P_ub=None)


def round_pairs(x, C, theta_abs):
    k = len(C); n = len(x)
    l1, d1, l2, d2 = exact2(x, C)
    Fs = float(d1.mean())
    delta = np.bincount(l1, weights=d2 - d1, minlength=k) / n
    gain, cp, cm = split_gains(x, C, l1)
    sec = adjacency_sets(l1, l2, k)
    cand = [t for t in np.argsort(delta, kind='stable').tolist() if delta[t] <= theta_abs]
    blocked = np.zeros(k, bool); inS = np.zeros(k, bool); pairs = []; ci = 0
    for g in np.argsort(-gain, kind='stable').tolist():
        if blocked[g] or gain[g] <= 0:
            continue
        while ci < len(cand) and (blocked[cand[ci]] or cand[ci] == g or any(inS[s] for s in sec[cand[ci]])):
            ci += 1
        if ci >= len(cand) or gain[g] <= delta[cand[ci]]:
            break
        t = cand[ci]
        if adjacent(sec, t, g):
            continue
        ci += 1
        pairs.append((t, g)); inS[t] = True
        blocked[t] = blocked[g] = True
        for s in sec[t]:
            blocked[s] = True
    return dict(l1=l1, d1=d1, l2=l2, d2=d2, Fs=Fs, delta=delta, pairs=pairs, cp=cp, cm=cm)


def apply_round(x, C, R, pairs):
    """Moves, checks of L1-L3, sequential levels, two Lloyd iterations with checks of L4; returns the new C and
    the record."""
    n = len(x); k = len(C)
    l1, d1, l2, d2, Fs, delta = R['l1'], R['d1'], R['l2'], R['d2'], R['Fs'], R['delta']
    S = [t for t, _ in pairs]
    sum_delta = float(delta[S].sum())
    keep = np.setdiff1d(np.arange(k), S)
    F_del = F(x, C[keep])
    assert abs(F_del - (Fs + sum_delta)) <= RTOL * Fs, f'L3 violated: {F_del} vs {Fs + sum_delta}'
    Cn = C.copy()
    inS = np.zeros(k, bool); qmin = np.full(n, np.inf); seq = []
    for t, g in pairs:
        inS[t] = True
        base = np.where(inS[l1], d2, d1)
        seq.append(float(np.minimum(base, qmin).mean()))           # loss of the configuration without c_t
        q = child_for(x, C, l1, g, R['cp'], R['cm'])
        Cn[t] = q
        qmin = np.minimum(qmin, (x - q) ** 2)
    F_moved = F(x, Cn)
    base = np.where(inS[l1], d2, d1)
    assert abs(float(np.minimum(base, qmin).mean()) - F_moved) <= RTOL * Fs, 'incremental loss != exact loss'
    assert F_moved <= Fs + sum_delta + RTOL * Fs, 'L1-L2 violated'
    assert max(seq) <= Fs + sum_delta + RTOL * Fs, 'b_seq above b'
    lloyd_F = [F_moved]
    for _ in range(2):
        Cl = lloyd_step(x, Cn)
        Fmid = F(x, 0.5 * (Cn + Cl)); Fl = F(x, Cl)
        assert Fl <= lloyd_F[-1] + RTOL * Fs and Fmid <= lloyd_F[-1] + RTOL * Fs, 'L4 violated'
        Cn = Cl; lloyd_F.append(Fl)
    return Cn, dict(pairs=len(pairs), sum_delta=sum_delta, F_start=Fs, F_del=F_del, F_moved=F_moved,
                    level_sum=Fs + sum_delta, level_seq=max(seq), F_lloyd=lloyd_F, F_end=lloyd_F[-1])


def chain(x, C0, thetas=THETAS, rounds=ROUNDS):
    C = np.array(C0, float)
    F0 = F(x, C)
    rec = []; curve = []; top_sum = F0; top_seq = F0
    for th in thetas:
        for r in range(rounds):
            R = round_pairs(x, C, th * F0)
            pairs = R['pairs']
            done = False
            while pairs:
                Cn, info = apply_round(x, C, R, pairs)
                if info['F_end'] < info['F_start']:
                    C = Cn; top_sum = max(top_sum, info['level_sum']); top_seq = max(top_seq, info['level_seq'])
                    rec.append(dict(theta=th, round=r, **info)); done = True
                    break
                rec.append(dict(theta=th, round=r, undone=True, **info))
                pairs = pairs[:len(pairs) // 2]
            if not done:
                break
        curve.append(dict(theta=th, b=top_sum - F0, b_seq=top_seq - F0, d=F0 - F(x, C)))
    return C, F0, rec, curve


# ------------------------------------------------------------------ main
def main():
    for p in (OUT_JSON, OUT_TXT):
        if os.path.exists(p):
            sys.exit(f'{p} exists and is not overwritten')
    t0 = time.time()
    rng = np.random.default_rng(12)
    cases = []
    for ds in range(NDATA):
        x = make(N, rng)
        G = landscape_graph(x, K)
        mt = merge_tree(x, K)
        mine = bars_from_graph(G)
        lib = sorted((b['birth'], b['death']) for b in mt['bars'])
        assert len(mine) == len(lib) and all(abs(a[0] - b[0]) < 1e-12 and (a[1] == b[1] or abs(a[1] - b[1]) < 1e-12)
                                             for a, b in zip(mine, lib)), 'graph bars differ from merge_tree'
        starts = []
        for s in range(NSTART):
            c = np.sort(x[rng.choice(N, K, replace=False)])
            starts.append(('A', lloyd_conv(x, c), None))
        for b in mt['bars']:
            if np.isfinite(b['death']) and min(b['counts']) > 0 and b['pers'] >= 1e-3 * b['birth']:
                starts.append(('B', np.array(b['centroids']), b['pers']))
        for kind, C0, pers in starts:
            C0 = np.sort(np.asarray(C0, float))
            Cf, F0, rec, curve = chain(x, C0)
            Ff = F(x, Cf)
            m = merge_level(G, C0, Cf, F0, Ff)
            b, bs = curve[-1]['b'], curve[-1]['b_seq']
            ok = m <= F0 + b + 1e-12 * F0 and m <= F0 + bs + 1e-12 * F0
            Q = q1(x, C0)
            ok_q1 = True
            if kind == 'B' and Q['P_ub'] is not None:
                ok_q1 = pers <= Q['P_ub'] * (1 + 1e-9) + 1e-12
            cases.append(dict(ds=ds, kind=kind, F0=F0, F_final=Ff, merge_level=m, b=b, b_seq=bs, d=F0 - Ff,
                              accepted_rounds=sum(1 for r in rec if not r.get('undone')),
                              undone_rounds=sum(1 for r in rec if r.get('undone')),
                              ok=bool(ok), q1=Q, pers=pers, ok_q1=bool(ok_q1), curve=curve, C0=C0.tolist(),
                              C_final=np.sort(Cf).tolist()))
    lines = []
    P = lambda s: lines.append(s)
    viol = [c for c in cases if not c['ok']]; viol_q1 = [c for c in cases if not c['ok_q1']]
    nontriv = [c for c in cases if c['accepted_rounds'] > 0]
    ds_nontriv = sorted({c['ds'] for c in nontriv})
    P('Probe 12: the delete-insert certificate against the exact 1-D merge tree (toy: k = 3, n = 600, 40 data sets)')
    P(f'run {time.strftime("%Y-%m-%d %H:%M")}, {time.time() - t0:.0f} s; settings in the docstring')
    P('')
    P(f'cases: {len(cases)} (A: {sum(c["kind"] == "A" for c in cases)} Lloyd endpoints, B: {sum(c["kind"] == "B" for c in cases)} spurious minima of the tree)')
    P(f'chains with an accepted round: {len(nontriv)} (A {sum(c["kind"] == "A" for c in nontriv)}, B {sum(c["kind"] == "B" for c in nontriv)}), on {len(ds_nontriv)} of {NDATA} data sets')
    P(f'undone rounds (end not below start): {sum(c["undone_rounds"] for c in cases)}')
    P(f'K   C_0 and C_final not connected at F(C_0) + b or + b_seq: {len(viol)} cases; B with persistence > P_ub: {len(viol_q1)}'
      f' -> {"KILL: the certificate fails" if viol or viol_q1 else "not triggered"}')
    P(f'V1  data sets with a non-trivial chain: {len(ds_nontriv)} (>= 20?) -> {"HOLDS" if len(ds_nontriv) >= 20 else "FAILS"}')
    if nontriv:
        rb = np.array([(c['merge_level'] - c['F0']) / c['b'] for c in nontriv if c['b'] > 0])
        rs = np.array([(c['merge_level'] - c['F0']) / c['b_seq'] for c in nontriv if c['b_seq'] > 0])
        q = lambda v: f'median {np.median(v):.3f}, quartiles {np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}, max {v.max():.3f} (n = {len(v)})'
        P(f'(exact merge level - F(C_0)) / b      over non-trivial chains: {q(rb)}')
        P(f'(exact merge level - F(C_0)) / b_seq  over non-trivial chains: {q(rs)}')
        bb = np.array([c['b_seq'] / c['b'] for c in nontriv if c['b'] > 0])
        P(f'b_seq / b: {q(bb)}')
        dd = np.array([c['d'] / c['F0'] for c in nontriv])
        P(f'depth d / F(C_0): {q(dd)}')
        zero = sum(1 for c in nontriv if c['merge_level'] - c['F0'] <= 1e-12 * c['F0'])
        P(f'non-trivial chains whose exact merge level equals F(C_0) (a descending path exists): {zero}')
    qb = [c for c in cases if c['kind'] == 'B' and c['q1']['P_ub'] is not None]
    if qb:
        r = np.array([c['pers'] / c['q1']['P_ub'] for c in qb])
        P(f'B: exact persistence / P_ub (Q1): median {np.median(r):.3f}, quartiles {np.percentile(r, 25):.3f}-{np.percentile(r, 75):.3f}, max {r.max():.3f} (n = {len(r)} of {sum(c["kind"] == "B" for c in cases)})')
    qa = [c for c in cases if c['q1']['P_ub'] is not None]
    P(f'Q1 found a certified move in {len(qa)} of {len(cases)} cases')
    P('')
    P('per case: kind ds F0 d/F0 b/F0 b_seq/F0 (merge-F0)/F0 rounds ok')
    for c in cases:
        if c['accepted_rounds'] or not c['ok']:
            P(f"  {c['kind']} {c['ds']:>2} {c['F0']:.5f} {c['d'] / c['F0']:.4f} {c['b'] / c['F0']:.4f} {c['b_seq'] / c['F0']:.4f} "
              f"{(c['merge_level'] - c['F0']) / c['F0']:.4f} {c['accepted_rounds']} {c['ok']}")
    txt = '\n'.join(lines) + '\n'
    print(txt)
    with open(OUT_JSON, 'x') as f:
        json.dump(cases, f)
    with open(OUT_TXT, 'x') as f:
        f.write(txt)


if __name__ == '__main__':
    main()
