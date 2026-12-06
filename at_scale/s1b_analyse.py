"""Analysis of at_scale/s1b_cold_start.py: tables and the predictions A1-A5 written in its docstring.

Run:  python at_scale/s1b_analyse.py results/<date>_s1b_cold_start [OUT]
Prints the analysis; stores it in OUT if given, never over an existing file.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from emeans_np import rho_epoch                                               # noqa: E402

folder = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
if OUT is not None and os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten: give a new path")
meta = json.load(open(os.path.join(folder, 'meta.json')))
runs = [json.loads(l) for l in open(os.path.join(folder, 'runs.jsonl'))]
by = {(r['variant'], r['seed']): r for r in runs}
K, N = meta['k'], meta['n']
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def seeds_of(v):
    return sorted(s for (w, s) in by if w == v)


def col(v, f, seeds=None):
    return np.array([f(by[(v, s)]) for s in (seeds or seeds_of(v))], dtype=np.float64)


def pct(x):
    return 100.0 * np.asarray(x, dtype=np.float64) / K


def end_starved(r):
    return r['final']['starved']


def med_rng(x, f='.2f'):
    return f"{np.median(x):{f}} ({np.min(x):{f}} to {np.max(x):{f}})"


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"S1b: DEEP*, n = {N:,}, k = {K:,}, T = {meta['T']}, d = {meta['d']}; {meta['data']['n_test']:,} test rows; "
  f"the authors' GPU class (FP32) on {meta['gpu']}, no revival")
P(f"run {meta['started']} on {meta['host']}; torch {meta['versions']['torch']}, triton {meta['versions']['triton']}, "
  f"faiss {meta['versions']['faiss']}; code at git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}")
P(f"data identical to the paper's fingerprints: {meta['data']['fingerprints_match']}")
if not all(r.get('finite', True) for r in runs):
    P("WARNING: non-finite centroids in at least one run")
P()
main = [v for v in ('epoch', 'warm', 'warm_lloyd') if seeds_of(v)]
P("Variants at the fitted recipe: medians over the seeds")
P(f"{'variant':<11} {'seeds':>5} {'starved at the end, % of k':>28} {'<10 rows %':>10} {'imbal.':>7} {'test MSE':>9} "
  f"{'train MSE':>10}")
for v in main:
    P(f"{v:<11} {len(seeds_of(v)):>5} {med_rng(pct(col(v, end_starved))):>28} "
      f"{np.median(pct(col(v, lambda r: r['final']['lt10']))):>10.2f} {np.median(col(v, lambda r: r['final']['imbalance'])):>7.3f} "
      f"{np.median(col(v, lambda r: r['test_mse'])):>9.6f} {np.median(col(v, lambda r: r['train_mse'])):>10.6f}")
P()
P("Time course: median starved, % of k (start = the random starts; 0 = after the Lloyd step, warm_lloyd only)")
for v in main:
    cks = by[(v, seeds_of(v)[0])]['checkpoints']
    vals = [np.median(pct([by[(v, s)]['checkpoints'][i]['starved'] for s in seeds_of(v)])) for i in range(len(cks))]
    P(f"  {v:<11} " + '  '.join(f"{c['u']}:{x:.2f}" for c, x in zip(cks, vals)))
P()

if 'epoch' in main:
    pcs = [by[('epoch', s)]['per_cluster'] for s in seeds_of('epoch')]
    clusters = np.sum([p['clusters'] for p in pcs], axis=0)
    st_end = np.sum([p['starved_end'] for p in pcs], axis=0)
    st_u1 = np.sum([p['starved_u1'] for p in pcs], axis=0)
    both = sum(p['starved_end_and_u1'] for p in pcs)
    nj_max = meta['nj_max']
    P(f"Per cluster, epoch, pooled over {len(pcs)} seeds ({int(clusters.sum()):,} clusters): by the number n_j of rows "
      f"received in the first batch")
    P(f"  {'n_j':>5} {'clusters':>9} {'share':>6} {'starved after update 1':>23} {'starved at the end':>19}")
    frac = []
    for i in range(nj_max + 1):
        lab = f"{i}" if i < nj_max else f"{nj_max}+"
        f_end = st_end[i] / clusters[i] if clusters[i] else float('nan')
        frac.append(f_end)
        P(f"  {lab:>5} {clusters[i]:>9,} {100 * clusters[i] / clusters.sum():>5.1f}% "
          f"{(100 * st_u1[i] / clusters[i] if clusters[i] else float('nan')):>22.1f}% {100 * f_end:>18.1f}%")
    steps = all(frac[i + 1] <= frac[i] + 0.02 for i in range(6))
    ok1 = steps and frac[0] >= 0.5 and frac[1] >= 0.5 and all(f <= 0.10 for f in frac[6:] if not math.isnan(f))
    P(f"A1  falls from n_j = 0 to 6 (steps up of at most 2 points), at least 50 % for n_j = 0 and 1, at most 10 % from 6 on: "
      f"{' '.join(f'{100 * f:.1f}' for f in frac[:8])} ... -> {verdict(ok1)}")
    P(f"A2  of the clusters starved at the end, the share already starved after update 1 (at least 70 %): "
      f"{both:,} of {int(st_end.sum()):,} = {100 * both / st_end.sum():.1f} % -> {verdict(both >= 0.7 * st_end.sum())}")
    if all('by_start_size' in p for p in pcs):
        t = pcs[0]['by_start_size']
        e = t['size_edges'] + [None]
        cl = np.sum([p['by_start_size']['clusters'] for p in pcs], axis=0)
        se = np.sum([p['by_start_size']['starved_end'] for p in pcs], axis=0)
        P("Per cluster, epoch, pooled (descriptive): starved at the end / clusters, by the size of the starting cell "
          "and by n_j")
        P(f"  {'starting cell':>14} | " + ' '.join(f"{('n_j=' + str(j)) if j < t['nj_buckets'] - 1 else 'n_j>=' + str(j):>15}"
                                             for j in range(t['nj_buckets'])) + f" | {'all':>15}")
        for i in range(len(t['size_edges'])):
            lab = f"{e[i]}-{e[i + 1] - 1} rows" if e[i + 1] else f"{e[i]}+ rows"
            cells = ' '.join(f"{(f'{100 * s / c:5.1f}% of {c:<6,}' if c else '-'):>15}" for s, c in zip(se[i], cl[i]))
            P(f"  {lab:>14} | {cells} | {100 * se[i].sum() / max(cl[i].sum(), 1):5.1f}% of {int(cl[i].sum()):<6,}")
    P()
if {'epoch', 'warm'} <= set(main):
    a, b = np.median(pct(col('warm', end_starved))), np.median(pct(col('epoch', end_starved)))
    P(f"A3  warm below epoch (medians): {a:.2f} % against {b:.2f} % -> {verdict(a < b)}")
if {'epoch', 'warm_lloyd'} <= set(main):
    a, b = np.median(pct(col('warm_lloyd', end_starved))), np.median(pct(col('epoch', end_starved)))
    P(f"A4  warm_lloyd at most a third of epoch (medians): {a:.2f} % against {b:.2f} % (ratio {a / b:.2f}) -> "
      f"{verdict(a <= b / 3)}")
P()
settings = meta['settings']
rows = []
for v in [x for x in settings if x.startswith('wl_') and seeds_of(x)] + (['warm_lloyd'] if 'warm_lloyd' in main else []):
    r0 = by[(v, seeds_of(v)[0])]
    sw = meta['sweep_seeds']
    rows.append(dict(v=v, path=settings[v].get('path', 'both'), f=settings[v].get('factor', 1.0), B=r0['B'], a0=r0['alpha0'],
                     M=r0['updates'], sa=r0['sum_alpha'], W=r0['window_per_cluster_peak'],
                     rho=rho_epoch(r0['alpha0'], r0['steps_per_pass'], r0['B'] / N),
                     st=pct(col(v, end_starved, [s for s in seeds_of(v) if s in sw])),
                     te=col(v, lambda r: r['test_mse'], [s for s in seeds_of(v) if s in sw]),
                     tr=col(v, lambda r: r['train_mse'], [s for s in seeds_of(v) if s in sw])))
if len(rows) > 1:
    P(f"Window sweep without the cold start (warm_lloyd), seeds {meta['sweep_seeds']}: medians")
    P(f"{'variant':<15} {'f':>5} {'B':>8} {'alpha0':>7} {'updates':>7} {'sum alpha':>9} {'window/cluster':>14} {'rho':>5} "
      f"{'starved % (range)':>22} {'test MSE':>9} {'train MSE':>10}")
    for path in ('alpha', 'batch'):
        sel = sorted([r for r in rows if r['path'] in (path, 'both')], key=lambda r: r['W'])
        for r in sel:
            P(f"{r['v']:<15} {r['f']:>5g} {r['B']:>8,} {r['a0']:>7.4f} {r['M']:>7} {r['sa']:>9.2f} {r['W']:>14.1f} "
              f"{r['rho']:>5.2f} {med_rng(r['st']):>22} {np.median(r['te']):>9.6f} {np.median(r['tr']):>10.6f}")
        meds = [float(np.median(r['st'])) for r in sel]
        mono = all(meds[i + 1] < meds[i] or abs(meds[i + 1] - meds[i]) <= 1 for i in range(len(meds) - 1))
        wc = None
        for i, m in enumerate(meds):
            if m < 1:
                if i == 0:
                    wc = sel[0]['W']
                else:
                    x0, x1, y0 = math.log(sel[i - 1]['W']), math.log(sel[i]['W']), meds[i - 1]
                    wc = math.exp(x0 + (1 - y0) * (x1 - x0) / (m - y0))
                break
        P(f"  A5 ({path} path) falls as the window grows: {' > '.join(f'{m:.2f}' for m in meds)} -> {verdict(mono)}; "
          + (f"W_c' = {wc:.1f} rows per cluster (to be compared with D and 2 D in S4)" if wc
             else f"W_c' above the sweep (no setting below 1 %; largest window {sel[-1]['W']:.1f})"))
        P()
    P("Time course of the sweep: median starved, % of k (start; 0 = after the Lloyd step; u = update)")
    for r in sorted(rows, key=lambda r: (r['path'], r['W'])):
        sw = [s for s in seeds_of(r['v']) if s in meta['sweep_seeds']]
        cks = by[(r['v'], sw[0])]['checkpoints']
        vals = [np.median(pct([by[(r['v'], s)]['checkpoints'][i]['starved'] for s in sw])) for i in range(len(cks))]
        P(f"  {r['v']:<15} " + '  '.join(f"{c['u']}:{x:.1f}" for c, x in zip(cks, vals)))
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
