"""Analysis of at_scale/sh_hartigan.py: tables and the predictions 1-3 and the kill of its docstring.

Run:  python at_scale/sh_analyse.py results/<date>_sh_hartigan_<profile> [OUT]
Prints the analysis; stores it in OUT if given, never over an existing file.
"""
import json
import os
import sys

import numpy as np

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


def ck(r, u):
    return next(c for c in r['checkpoints'] if c['u'] == u)


def mr(x, f='.2f'):
    return f"{np.median(x):{f}} ({np.min(x):{f}} to {np.max(x):{f}})"


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"S-H, profile {meta['profile']}: DEEP*, n = {N:,}, k = {K:,}, T = {meta['T']}; emeans_np.py with the library's choices "
  f"(B = {meta['library_choices']['B']:,}, alpha0 = {meta['library_choices']['alpha0']:.6f}); seeds {meta['seeds']}")
P(f"run {meta['started']} on {meta['host']} with {meta['threads']} threads; numpy {meta['versions']['numpy']}, faiss "
  f"{meta['versions']['faiss']} ({meta['versions']['faiss_install']}); code at git {meta['git_commit']}"
  f"{' + uncommitted changes' if meta['git_dirty'] else ''}; data fingerprints match: {meta['data']['fingerprints_match']}")
if not all(r.get('finite', True) for r in runs):
    P("WARNING: non-finite centroids in at least one run")
P()
vs = [v for v in ('L_rev', 'L_norev', 'H_rev', 'H_norev', 'lloyd25') if seeds_of(v)]
P("Medians over the seeds (range in brackets); starved = less than 5 % of the mean size, % of k")
P(f"{'variant':<8} {'seeds':>5} {'starved: start':>14} {'after u=1':>9} {'at the end':>22} {'revivals':>9} "
  f"{'train MSE':>10} {'test MSE':>9} {'train, +20 Lloyd':>16} {'test, +20 Lloyd':>15}")
for v in vs:
    rev = col(v, lambda r: (r['revivals'] or {}).get('total', 0))
    u1 = col(v, lambda r: ck(r, 1)['starved']) if v != 'lloyd25' else np.array([np.nan])
    P(f"{v:<8} {len(seeds_of(v)):>5} {np.median(pct(col(v, lambda r: ck(r, 0)['starved']))):>14.2f} "
      f"{np.nanmedian(pct(u1)):>9.2f} {mr(pct(col(v, lambda r: r['final']['starved']))):>22} {np.median(rev):>9.0f} "
      f"{np.median(col(v, lambda r: r['train_mse'])):>10.6f} {np.median(col(v, lambda r: r['test_mse'])):>9.6f} "
      f"{np.median(col(v, lambda r: r['train_mse_after20'])):>16.6f} {np.median(col(v, lambda r: r['test_mse_after20'])):>15.6f}")
if 'lloyd25' in vs:
    P("relative to lloyd25 from the same starts, per seed: median (range)")
    for v in [x for x in vs if x != 'lloyd25']:
        common = sorted(set(seeds_of(v)) & set(seeds_of('lloyd25')))
        for key in ('train_mse', 'test_mse', 'train_mse_after20'):
            x = np.array([100 * (by[(v, s)][key] / by[('lloyd25', s)][key] - 1) for s in common])
            P(f"    {v:<8} {key:<18} {np.median(x):+.3f} % ({x.min():+.3f} to {x.max():+.3f})")
P()
if {'L_norev', 'H_norev'} <= set(vs):
    a, b = np.median(pct(col('H_norev', lambda r: r['final']['starved']))), np.median(pct(col('L_norev', lambda r: r['final']['starved'])))
    P(f"1   H without revival at most a fifth of L's starved fraction (medians): H {a:.2f} %, L {b:.2f} % -> {verdict(a <= b / 5)}")
    P(f"Kill  H without revival at least half of L's: {'KILLED' if a >= b / 2 else 'not killed'}")
if {'L_rev', 'H_rev'} <= set(vs):
    a = np.median(col('H_rev', lambda r: r['revivals']['total'])); b = np.median(col('L_rev', lambda r: r['revivals']['total']))
    P(f"2   H with revival fires at most a third of L's revivals (medians): H {a:.0f}, L {b:.0f} -> {verdict(a <= b / 3)}")
if {'L_rev', 'L_norev', 'H_rev', 'H_norev'} <= set(vs):
    common = sorted(set.intersection(*[set(seeds_of(v)) for v in ('L_rev', 'L_norev', 'H_rev', 'H_norev')]))
    cl = np.array([100 * (by[('L_norev', s)]['train_mse'] / by[('L_rev', s)]['train_mse'] - 1) for s in common])
    ch = np.array([100 * (by[('H_norev', s)]['train_mse'] / by[('H_rev', s)]['train_mse'] - 1) for s in common])
    P(f"3   cost of removing revival (train MSE, per seed, median): H {np.median(ch):+.3f} % ({ch.min():+.3f} to "
      f"{ch.max():+.3f}), L {np.median(cl):+.3f} % ({cl.min():+.3f} to {cl.max():+.3f}); at most a third of L's -> "
      f"{verdict(np.median(ch) <= np.median(cl) / 3)}")
    for key in ('train_mse', 'test_mse'):
        x = np.array([100 * (by[('H_rev', s)][key] / by[('L_rev', s)][key] - 1) for s in common])
        y = np.array([100 * (by[('H_norev', s)][key] / by[('L_rev', s)][key] - 1) for s in common])
        P(f"    (no prediction) {key}: H_rev against L_rev {np.median(x):+.3f} % ({x.min():+.3f} to {x.max():+.3f}); "
          f"H_norev against L_rev {np.median(y):+.3f} % ({y.min():+.3f} to {y.max():+.3f})")
P()
P("Time course: median starved, % of k, at each checkpoint (u = update; closing = closing means)")
for v in [x for x in vs if x != 'lloyd25']:
    cks = by[(v, seeds_of(v)[0])]['checkpoints']
    vals = [np.median(pct([by[(v, s)]['checkpoints'][i]['starved'] for s in seeds_of(v)])) for i in range(len(cks))]
    P(f"  {v:<8} " + '  '.join(f"{c['u']}:{x:.2f}" for c, x in zip(cks, vals)))
P()
for v in [x for x in ('L_rev', 'H_rev') if x in vs]:
    r0 = by[(v, seeds_of(v)[0])]
    checks = [u for u, _ in r0['revivals']['per_check']]
    per = {}
    for s in seeds_of(v):
        for u, c in by[(v, s)]['revivals']['per_check']:
            per.setdefault(u, []).append(c)
    P(f"Revivals of {v} per check (median over the seeds where the check revived any): "
      + '  '.join(f"{u}:{np.median(per[u]):.0f}" for u in sorted(per)))
    le1 = col(v, lambda r: r['revivals']['first_batch_le1'] if r['revivals']['first_batch_le1'] is not None else np.nan)
    allle1 = col(v, lambda r: r['first_batch_le1_all'])
    P(f"  share of revived clusters that received at most one row in the first batch: median {np.nanmedian(le1):.3f} "
      f"(all clusters: {np.median(allle1):.3f})")
P()
for v in [x for x in vs if x != 'lloyd25']:
    P(f"Kish effective size m at the end, {v}: median over the seeds of the median over clusters "
      f"{np.median(col(v, lambda r: r['kish_m_median'])):.1f}, of the 10 % quantile {np.median(col(v, lambda r: r['kish_m_q10'])):.1f}")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
