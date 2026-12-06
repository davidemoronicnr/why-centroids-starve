r"""Probe 12b: the delete-insert certificate against the exact 1-D merge tree, more cases (toy; 23 Nov 2026).

Written after probe 12 and before this probe ran. Probe 12 (probes/probe12_analysis.txt) did not trigger its kill (0
violations in 222 cases) but failed its V1: only 3 of 40 data sets had a chain that accepted a round, and with k = 3
in 1-D a round holds at most one pair (only the two outer centroids are non-adjacent), so L3 with |S| >= 2 and the
difference between b and b_seq were not exercised. This probe uses the code of probe 12 unchanged (imported) on new
data sets, and adds:
  part 1  k = 3, n = 600, 400 data sets, numpy.random.default_rng(121);
  part 2  k = 5, n = 60, 60 data sets, numpy.random.default_rng(122): in 1-D with k = 5 two disjoint non-adjacent
          pairs exist (e.g. c1 -> child of cluster 4 and c5 -> child of cluster 3), so a round can hold two pairs;
  both    probe2_escape.make for the data, 5 Lloyd endpoints from random rows (A) and the spurious minima of the tree
          (B: finite death, persistence >= 1e-3 of the birth, no empty cluster), the same chain and Q1 as probe 12
          (thresholds 1e-3 to 10 times F(C_0), at most five rounds per threshold).
  Exact merge levels from the minimum spanning tree of the graph (scipy.sparse.csgraph), asserted equal to probe 12's
  union-find merge level on the first 20 cases of each part.

Prediction and kill.
  K   (kill) as probe 12: one case not connected at F(C_0) + b or at F(C_0) + b_seq, or a B case whose exact
      persistence exceeds P_ub.
  V1  at least 20 data sets, over both parts, with a chain that accepts a round.
  V2  at least 5 accepted rounds of two pairs or more (part 2), so that L3 with |S| >= 2 is checked against the tree.
  Reported as in probe 12, per part.

Output: probes/probe12b_results.json and probes/probe12b_analysis.txt (not overwritten).
Run from the repository root:  .venv/bin/python probes/probe12b_certificate_toy.py
"""
import json
import os
import sys
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree, breadth_first_order

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe12_certificate_toy as p12                                         # noqa: E402
from kmeans_landscape import merge_tree                                       # noqa: E402
from probe2_escape import make, lloyd as lloyd_conv                           # noqa: E402

OUT_JSON = os.path.join(HERE, 'probe12b_results.json')
OUT_TXT = os.path.join(HERE, 'probe12b_analysis.txt')
PARTS = [dict(name='part 1', k=3, n=600, ndata=400, seed=121), dict(name='part 2', k=5, n=60, ndata=60, seed=122)]
NSTART = 5


def mst_of(G):
    m = len(G['W'])
    T = minimum_spanning_tree(coo_matrix((G['ee'], (G['eu'], G['ev'])), shape=(m, m)).tocsr())
    return (T + T.T).tocsr()


def merge_level_mst(G, T, C0, C1, F0, F1):
    a, b = p12.vertex(G, C0), p12.vertex(G, C1)
    lo = max(F0, F1)
    if a == b:
        return lo
    _, pred = breadth_first_order(T, a, directed=False, return_predecessors=True)
    assert pred[b] >= 0, 'not connected in the MST'
    top, v = -np.inf, b
    while v != a:
        p = pred[v]
        top = max(top, float(T[p, v]))
        v = p
    return max(lo, top)


def run_part(P, rng_seed_log):
    rng = np.random.default_rng(P['seed'])
    K, N = P['k'], P['n']
    cases = []; checked = 0
    for ds in range(P['ndata']):
        x = make(N, rng)
        G = p12.landscape_graph(x, K)
        mt = merge_tree(x, K)
        mine = p12.bars_from_graph(G)
        lib = sorted((b['birth'], b['death']) for b in mt['bars'])
        assert len(mine) == len(lib) and all(abs(a[0] - b[0]) < 1e-12 and (a[1] == b[1] or abs(a[1] - b[1]) < 1e-12)
                                             for a, b in zip(mine, lib)), 'graph bars differ from merge_tree'
        T = mst_of(G)
        starts = []
        for s in range(NSTART):
            c = np.sort(x[rng.choice(N, K, replace=False)])
            starts.append(('A', lloyd_conv(x, c), None))
        for b in mt['bars']:
            if np.isfinite(b['death']) and min(b['counts']) > 0 and b['pers'] >= 1e-3 * b['birth']:
                starts.append(('B', np.array(b['centroids']), b['pers']))
        for kind, C0, pers in starts:
            C0 = np.sort(np.asarray(C0, float))
            Cf, F0, rec, curve = p12.chain(x, C0)
            Ff = p12.F(x, Cf)
            m = merge_level_mst(G, T, C0, Cf, F0, Ff)
            if checked < 20:
                m2 = p12.merge_level(G, C0, Cf, F0, Ff)
                assert abs(m - m2) <= 1e-12 * max(1.0, abs(m)), f'MST merge level {m} != union-find {m2}'
                checked += 1
            b, bs = curve[-1]['b'], curve[-1]['b_seq']
            ok = m <= F0 + b + 1e-12 * F0 and m <= F0 + bs + 1e-12 * F0
            Q = p12.q1(x, C0)
            ok_q1 = True
            if kind == 'B' and Q['P_ub'] is not None:
                ok_q1 = pers <= Q['P_ub'] * (1 + 1e-9) + 1e-12
            acc = [r for r in rec if not r.get('undone')]
            cases.append(dict(part=P['name'], k=K, n=N, ds=ds, kind=kind, F0=F0, F_final=Ff, merge_level=m, b=b,
                              b_seq=bs, d=F0 - Ff, accepted_rounds=len(acc), max_pairs=max([r['pairs'] for r in acc], default=0),
                              multi_pair_rounds=sum(1 for r in acc if r['pairs'] >= 2),
                              undone_rounds=sum(1 for r in rec if r.get('undone')), ok=bool(ok), q1=Q, pers=pers,
                              ok_q1=bool(ok_q1), curve=curve, C0=C0.tolist(), C_final=np.sort(Cf).tolist()))
    return cases, checked


def summary(cases, label, P_):
    viol = [c for c in cases if not c['ok']]; viol_q1 = [c for c in cases if not c['ok_q1']]
    nontriv = [c for c in cases if c['accepted_rounds'] > 0]
    P_(f'{label}: cases {len(cases)} (A {sum(c["kind"] == "A" for c in cases)}, B {sum(c["kind"] == "B" for c in cases)}); '
       f'non-trivial chains {len(nontriv)} on {len({c["ds"] for c in nontriv})} data sets; '
       f'rounds of 2+ pairs {sum(c["multi_pair_rounds"] for c in cases)}; undone rounds {sum(c["undone_rounds"] for c in cases)}')
    P_(f'  violations: not connected at F0 + b or F0 + b_seq: {len(viol)}; B with persistence > P_ub: {len(viol_q1)}')
    q = lambda v: (f'median {np.median(v):.3f}, quartiles {np.percentile(v, 25):.3f}-{np.percentile(v, 75):.3f}, '
                   f'max {v.max():.3f} (n = {len(v)})') if len(v) else 'none'
    rb = np.array([(c['merge_level'] - c['F0']) / c['b'] for c in nontriv if c['b'] > 0])
    rs = np.array([(c['merge_level'] - c['F0']) / c['b_seq'] for c in nontriv if c['b_seq'] > 0])
    P_(f'  (exact merge level - F0) / b:     {q(rb)}')
    P_(f'  (exact merge level - F0) / b_seq: {q(rs)}')
    bb = np.array([c['b_seq'] / c['b'] for c in nontriv if c['b'] > 0])
    P_(f'  b_seq / b: {q(bb)}; chains with b_seq < b: {int((bb < 1 - 1e-12).sum())}')
    P_(f'  depth d / F0: {q(np.array([c["d"] / c["F0"] for c in nontriv]))}')
    P_(f'  non-trivial chains whose exact merge level equals F0: '
       f'{sum(1 for c in nontriv if c["merge_level"] - c["F0"] <= 1e-12 * c["F0"])}')
    qb = [c for c in cases if c['kind'] == 'B' and c['q1']['P_ub'] is not None]
    P_(f'  B: exact persistence / P_ub (Q1): {q(np.array([c["pers"] / c["q1"]["P_ub"] for c in qb]))} '
       f'of {sum(c["kind"] == "B" for c in cases)} B cases')
    P_(f'  Q1 found a certified move in {sum(1 for c in cases if c["q1"]["P_ub"] is not None)} of {len(cases)} cases')
    return viol, viol_q1, nontriv


def main():
    for p in (OUT_JSON, OUT_TXT):
        if os.path.exists(p):
            sys.exit(f'{p} exists and is not overwritten')
    t0 = time.time()
    allc = []; lines = []; P_ = lines.append
    P_('Probe 12b: the delete-insert certificate against the exact 1-D merge tree, more cases (toy)')
    times = {}
    for P in PARTS:
        t1 = time.time()
        cases, checked = run_part(P, None)
        times[P['name']] = time.time() - t1
        allc += cases
        print(f"{P['name']} done in {times[P['name']]:.0f} s; MST merge level checked on {checked} cases", flush=True)
    P_(f'run {time.strftime("%Y-%m-%d %H:%M")}, {time.time() - t0:.0f} s '
       f'({", ".join(f"{k}: {v:.0f} s" for k, v in times.items())}); settings in the docstring')
    P_('')
    V, VQ, NT = [], [], []
    for P in PARTS:
        v, vq, nt = summary([c for c in allc if c['part'] == P['name']], f"{P['name']} (k = {P['k']}, n = {P['n']}, {P['ndata']} data sets)", P_)
        V += v; VQ += vq; NT += nt
    nds = len({(c['part'], c['ds']) for c in NT})
    mp = sum(c['multi_pair_rounds'] for c in allc)
    P_('')
    P_(f'K   violations {len(V)} + {len(VQ)} -> {"KILL: the certificate fails" if V or VQ else "not triggered"}')
    P_(f'V1  data sets with a non-trivial chain: {nds} (>= 20?) -> {"HOLDS" if nds >= 20 else "FAILS"}')
    P_(f'V2  accepted rounds of two pairs or more: {mp} (>= 5?) -> {"HOLDS" if mp >= 5 else "FAILS"}')
    P_('')
    P_('non-trivial chains: part kind ds F0 d/F0 b/F0 b_seq/F0 (merge-F0)/F0 rounds max_pairs ok')
    for c in allc:
        if c['accepted_rounds'] or not c['ok']:
            P_(f"  {c['part']} {c['kind']} {c['ds']:>3} {c['F0']:.5f} {c['d'] / c['F0']:.4f} {c['b'] / c['F0']:.4f} "
               f"{c['b_seq'] / c['F0']:.4f} {(c['merge_level'] - c['F0']) / c['F0']:.4f} {c['accepted_rounds']} {c['max_pairs']} {c['ok']}")
    txt = '\n'.join(lines) + '\n'
    print(txt)
    with open(OUT_JSON, 'x') as f:
        json.dump(allc, f)
    with open(OUT_TXT, 'x') as f:
        f.write(txt)


if __name__ == '__main__':
    main()
