"""Analysis of at_scale/s1_starvation.py: tables and the predictions P1-P7 written in its docstring.

Run:  python at_scale/s1_analyse.py results/<date>_s1_starvation [OUT]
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


def col(v, f):
    return np.array([f(by[(v, s)]) for s in seeds_of(v)], dtype=np.float64)


def pct(x):
    return 100.0 * np.asarray(x, dtype=np.float64) / K


def end_starved(r):
    return r['final']['starved']


def ck(r, u):
    for c in r['checkpoints']:
        if c['u'] == u:
            return c
    return None


def med_rng(x, f='.2f'):
    return f"{np.median(x):{f}} ({np.min(x):{f}} to {np.max(x):{f}})"


P(f"S1: DEEP*, n = {N:,}, k = {K:,}, T = {meta['T']}, d = {meta['d']}; {meta['data']['n_test']:,} test rows; "
  f"the authors' GPU class (FP32) on {meta['gpu']}, no revival")
P(f"run {meta['started']} on {meta['host']}; torch {meta['versions']['torch']}, triton {meta['versions']['triton']}, "
  f"faiss {meta['versions']['faiss']}; code at git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}")
P(f"data identical to the paper's fingerprints: {meta['data']['fingerprints_match']}")
P(f"fitted recipe: B = {meta['law']['B']:,}, alpha0 = {meta['law']['alpha0']:.6f}; starved = fewer than "
  f"{meta['starved_threshold_rows']:.2f} rows (5 % of the mean size)")
if not all(r.get('finite', True) for r in runs):
    P("WARNING: non-finite centroids in at least one run")
P()
law = [v for v in ('epoch', 'epoch_own', 'iid', 'full', 'lloyd25') if seeds_of(v)]
P("Variants at the fitted recipe: medians over the seeds (range in brackets for the starved fraction)")
P(f"{'variant':<10} {'seeds':>5} {'starved at start':>16} {'starved at the end, % of k':>28} {'<10 rows %':>10} "
  f"{'empty':>6} {'imbal.':>7} {'test MSE':>9} {'train MSE':>10} {'sec':>6}")
for v in law:
    P(f"{v:<10} {len(seeds_of(v)):>5} {np.median(col(v, lambda r: r['checkpoints'][0]['starved'])):>16.0f} "
      f"{med_rng(pct(col(v, end_starved))):>28} {np.median(pct(col(v, lambda r: r['final']['lt10']))):>10.2f} "
      f"{np.median(col(v, lambda r: r['final']['empty'])):>6.0f} {np.median(col(v, lambda r: r['final']['imbalance'])):>7.3f} "
      f"{np.median(col(v, lambda r: r['test_mse'])):>9.6f} {np.median(col(v, lambda r: r['train_mse'])):>10.6f} "
      f"{np.median(col(v, lambda r: r['seconds_total'])):>6.0f}")
if 'lloyd25' in law:
    P("relative to lloyd25 from the same starts, per seed (median):")
    for v in [x for x in law if x != 'lloyd25']:
        common = sorted(set(seeds_of(v)) & set(seeds_of('lloyd25')))
        for key in ('train_mse', 'test_mse'):
            x = np.array([100 * (by[(v, s)][key] / by[('lloyd25', s)][key] - 1) for s in common])
            P(f"    {v:<10} {key[:-4]:<6} {np.median(x):+.3f} % ({x.min():+.3f} to {x.max():+.3f})")
P()


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


if {'epoch', 'full'} <= set(law):
    e, f = pct(col('epoch', end_starved)), pct(col('full', end_starved))
    ok = bool((f < 1).all() and (e >= 20).all())
    P(f"P1  full below 1 % in every seed and epoch at least 20 % in every seed: full {med_rng(f)}, epoch {med_rng(e)} "
      f"-> {verdict(ok)}" + ("; KILL (full median >= 10 %)" if np.median(f) >= 10 else ""))
if 'lloyd25' in law:
    x = pct(col('lloyd25', end_starved))
    P(f"P2  lloyd25 below 1 % (median): {med_rng(x)} -> {verdict(np.median(x) < 1)}")
if {'epoch', 'iid'} <= set(law):
    a, b = np.median(pct(col('iid', end_starved))), np.median(pct(col('epoch', end_starved)))
    P(f"P3  iid at least epoch (medians): iid {a:.2f} %, epoch {b:.2f} % -> {verdict(a >= b)}")
if {'epoch', 'epoch_own'} <= set(law):
    a, b = np.median(pct(col('epoch_own', end_starved))), np.median(pct(col('epoch', end_starved)))
    P(f"P4  epoch_own within one point of epoch (medians): {a:.2f} % and {b:.2f} % -> {verdict(abs(a - b) <= 1)}")
if 'epoch' in law:
    a = np.median(pct(col('epoch', lambda r: ck(r, 16)['starved'])))
    b = np.median(pct(col('epoch', end_starved)))
    P(f"P5  epoch, starved after update 16 at least two thirds of the end (medians): {a:.2f} % against {b:.2f} % "
      f"(ratio {a / b:.2f}) -> {verdict(a >= 2 * b / 3)}")
P()
P("Time course at the fitted recipe: median over the seeds, % of k (closing = the closing means)")
us = [c['u'] for c in by[(law[0], seeds_of(law[0])[0])]['checkpoints']] if law else []
for v in law:
    r0 = by[(v, seeds_of(v)[0])]
    us = [c['u'] for c in r0['checkpoints']]
    P(f"  {v}")
    P("    " + ' '.join(f"{str(u):>7}" for u in us))
    for label, key in (('starved', 'starved'), ('<10 rows', 'lt10'), ('starved at u = 0 too', 'starved_also_at_0'),
                       ('mass < 0.1 mean', 'mass_lt_0.1'), ('mass < 0.05 mean', 'mass_lt_0.05')):
        if all(key in c for c in r0['checkpoints'][1:]):
            vals = [np.median(pct([by[(v, s)]['checkpoints'][i].get(key, np.nan) for s in seeds_of(v)]))
                    for i in range(len(us))]
            P(f"    {' '.join(f'{x:7.2f}' for x in vals)}   {label}")
    vals = [np.median([by[(v, s)]['checkpoints'][i]['train_mse_f32'] for s in seeds_of(v)]) for i in range(len(us))]
    P(f"    {' '.join(f'{x:7.4f}' for x in vals)}   train MSE (float32)")
P()

# ---------------------------------------------------------------- window sweep
sweep = meta.get('sweep', {})
rows = []
for v in [x for x in sweep if seeds_of(x)] + (['epoch'] if 'epoch' in law else []):
    r0 = by[(v, seeds_of(v)[0])]
    path = sweep[v]['path'] if v in sweep else 'both'
    factor = sweep[v]['factor'] if v in sweep else 1.0
    rho = rho_epoch(r0['alpha0'], r0['steps_per_pass'], r0['B'] / N)
    rows.append(dict(v=v, path=path, f=factor, B=r0['B'], a0=r0['alpha0'], M=r0['updates'], sa=r0['sum_alpha'],
                     W=r0['window_per_cluster_peak'], rho=rho, st=pct(col(v, end_starved)),
                     lt10=pct(col(v, lambda r: r['final']['lt10'])), te=col(v, lambda r: r['test_mse']),
                     tr=col(v, lambda r: r['train_mse']), n=len(seeds_of(v))))
if rows:
    P("Window sweep: shuffled epochs, the library's statistics, no revival; medians over the seeds")
    P(f"{'variant':<12} {'f':>5} {'B':>8} {'alpha0':>7} {'updates':>7} {'sum alpha':>9} {'window/cluster':>14} "
      f"{'rho peak':>8} {'W/rho':>7} {'starved % (range)':>22} {'<10 rows %':>10} {'test MSE':>9} {'train MSE':>10}")
    W_c = {}
    for path in ('alpha', 'batch'):
        sel = sorted([r for r in rows if r['path'] in (path, 'both')], key=lambda r: r['W'])
        for r in sel:
            P(f"{r['v']:<12} {r['f']:>5g} {r['B']:>8,} {r['a0']:>7.4f} {r['M']:>7} {r['sa']:>9.2f} {r['W']:>14.1f} "
              f"{r['rho']:>8.2f} {r['W'] / r['rho']:>7.1f} {med_rng(r['st']):>22} {np.median(r['lt10']):>10.2f} "
              f"{np.median(r['te']):>9.6f} {np.median(r['tr']):>10.6f}")
        meds = [float(np.median(r['st'])) for r in sel]
        mono = all(meds[i + 1] < meds[i] or abs(meds[i + 1] - meds[i]) <= 1 for i in range(len(meds) - 1))
        P(f"  P6 ({path} path) the median starved fraction falls as the window grows: "
          f"{' > '.join(f'{m:.2f}' for m in meds)} -> {verdict(mono)}")
        wc = None
        for i, m in enumerate(meds):
            if m < 1:
                if i == 0:
                    wc = sel[0]['W']
                else:
                    x0, x1, y0, y1 = math.log(sel[i - 1]['W']), math.log(sel[i]['W']), meds[i - 1], m
                    wc = math.exp(x0 + (1 - y0) * (x1 - x0) / (y1 - y0))
                break
        W_c[path] = wc
        P(f"  P7 ({path} path) W_c = " + (f"{wc:.1f} rows per cluster (to be compared with D and 2 D in S4)" if wc
                                            else f"above the sweep (no setting below 1 %; largest window {sel[-1]['W']:.1f})"))
        P()
    P("The same settings ordered by number of updates (no prediction): starved at the end against updates and sum of alpha")
    for r in sorted(rows, key=lambda r: (r['M'], r['sa'])):
        P(f"  {r['v']:<12} updates {r['M']:>4}  sum alpha {r['sa']:6.2f}  window/cluster {r['W']:6.1f}  starved "
          f"{np.median(r['st']):6.2f} %")
    P()
    P("Time course of the sweep: median starved, % of k, at each checkpoint (u = update; closing = closing means)")
    for r in sorted(rows, key=lambda r: (r['path'], r['W'])):
        r0 = by[(r['v'], seeds_of(r['v'])[0])]
        cks = r0['checkpoints']
        vals = [np.median(pct([by[(r['v'], s)]['checkpoints'][i]['starved'] for s in seeds_of(r['v'])]))
                for i in range(len(cks))]
        P(f"  {r['v']:<12} " + '  '.join(f"{c['u']}:{x:.1f}" for c, x in zip(cks, vals)))
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
