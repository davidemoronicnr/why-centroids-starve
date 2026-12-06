"""Analysis of at_scale/sh_paper.py: tables, predictions 1-3 and 5, the kill, and the audit.

Run:  python at_scale/sh_paper_analyse.py results/<date>_sh_paper [OUT]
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
K = meta['k']
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def seeds_of(v):
    return sorted(s for (w, s) in by if w == v)


def col(v, f, seeds=None):
    return np.array([f(by[(v, s)]) for s in (seeds or seeds_of(v))], dtype=np.float64)


def rel(a, b, key, seeds):
    return np.array([100 * (by[(a, s)][key] / by[(b, s)][key] - 1) for s in seeds])


def mr(x, f='.3f'):
    return f"{np.median(x):{f}} ({np.min(x):{f}} to {np.max(x):{f}})"


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"S-H at the paper's setting: DEEP*, n = {meta['n']:,}, k = {K:,}, T = {meta['T']}; the authors' GPU class (FP32) on "
  f"{meta['gpu']}; seeds {meta['seeds']}")
P(f"run {meta['started']} on {meta['host']}; torch {meta['versions']['torch']}, faiss {meta['versions']['faiss']} "
  f"({meta['versions']['faiss_install']}); code at git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}; "
  f"data fingerprints match: {meta['data']['fingerprints_match']}")
if not all(r.get('finite', True) for r in runs):
    P("WARNING: non-finite centroids in at least one run")
P()
vs = [v for v in ('L_rev', 'L_norev', 'H_rev', 'H_norev', 'lloyd25') if seeds_of(v)]
P("Medians over the seeds (range). starved = clusters below 5 % of the mean size, % of k")
P(f"{'variant':<8} {'seeds':>5} {'starved at end':>22} {'revivals':>9} {'train MSE':>10} {'test MSE':>9} {'train +20':>10} "
  f"{'test +20':>9} {'audit r':>8} {'r_P':>6} {'1st-order gain':>15}")
for v in vs:
    P(f"{v:<8} {len(seeds_of(v)):>5} {mr(100 * col(v, lambda r: r['final']['starved']) / K, '.2f'):>22} "
      f"{np.median(col(v, lambda r: r.get('revivals', {}).get('total', 0))):>9.0f} {np.median(col(v, lambda r: r['train_mse'])):>10.6f} "
      f"{np.median(col(v, lambda r: r['test_mse'])):>9.6f} {np.median(col(v, lambda r: r['train_mse_after20'])):>10.6f} "
      f"{np.median(col(v, lambda r: r['test_mse_after20'])):>9.6f} {np.median(col(v, lambda r: r['audit']['r'])):>8.0f} "
      f"{np.median(col(v, lambda r: r['audit']['r_P'])):>6.0f} {np.median(col(v, lambda r: r['audit']['gain_total_frac'])):>15.5f}")
if 'lloyd25' in vs:
    P("relative to lloyd25 from the same starts, per seed: median (range)")
    for v in [x for x in vs if x != 'lloyd25']:
        common = sorted(set(seeds_of(v)) & set(seeds_of('lloyd25')))
        for key in ('train_mse', 'test_mse', 'train_mse_after20', 'test_mse_after20'):
            P(f"    {v:<8} {key:<18} {mr(rel(v, 'lloyd25', key, common))} %")
P()
if {'L_norev', 'H_norev'} <= set(vs):
    a = np.median(col('H_norev', lambda r: r['final']['starved'])); b = np.median(col('L_norev', lambda r: r['final']['starved']))
    P(f"1   H without revival at most a fifth of L's starved fraction: H {100 * a / K:.2f} %, L {100 * b / K:.2f} % -> {verdict(a <= b / 5)}")
    P(f"Kill  H without revival at least half of L's: {'KILLED' if a >= b / 2 else 'not killed'}")
if {'L_rev', 'H_rev'} <= set(vs):
    a = np.median(col('H_rev', lambda r: r['revivals']['total'])); b = np.median(col('L_rev', lambda r: r['revivals']['total']))
    P(f"2   H with revival at most a third of L's revivals: H {a:.0f}, L {b:.0f} -> {verdict(a <= b / 3)}")
if {'L_rev', 'L_norev', 'H_rev', 'H_norev'} <= set(vs):
    common = sorted(set.intersection(*[set(seeds_of(v)) for v in ('L_rev', 'L_norev', 'H_rev', 'H_norev')]))
    cl, ch = rel('L_norev', 'L_rev', 'train_mse', common), rel('H_norev', 'H_rev', 'train_mse', common)
    P(f"3   cost of removing revival (train MSE, per seed): H {mr(ch)} %, L {mr(cl)} %; H at most a third of L's -> "
      f"{verdict(np.median(ch) <= np.median(cl) / 3)}")
    tr, te = rel('H_rev', 'L_rev', 'train_mse', common), rel('H_rev', 'L_rev', 'test_mse', common)
    P(f"5   H_rev against L_rev: train {mr(tr)} % (below 0?), test {mr(te)} % (within 0.1 %?) -> "
      f"{verdict(np.median(tr) < 0 and abs(np.median(te)) <= 0.1)}")
    P(f"    (no prediction) H_norev against L_rev: train {mr(rel('H_norev', 'L_rev', 'train_mse', common))} %, "
      f"test {mr(rel('H_norev', 'L_rev', 'test_mse', common))} %")
P()
P("Time course: median starved, % of k (start; u = update; closing = closing means)")
for v in [x for x in vs if x != 'lloyd25']:
    cks = by[(v, seeds_of(v)[0])]['checkpoints']
    vals = [np.median([100 * by[(v, s)]['checkpoints'][i]['starved'] / K for s in seeds_of(v)]) for i in range(len(cks))]
    P(f"  {v:<8} " + '  '.join(f"{c['u']}:{x:.2f}" for c, x in zip(cks, vals)))
P()
for v in [x for x in ('L_rev', 'H_rev') if x in vs]:
    per = {}
    for s in seeds_of(v):
        for u, c in by[(v, s)]['revivals']['per_check']:
            per.setdefault(u, []).append(c)
    fc = col(v, lambda r: r['revivals']['first_check_nj_le1'] if r['revivals']['first_check_nj_le1'] is not None else np.nan)
    P(f"Revivals of {v} per check (median where the check revived any): " + '  '.join(f"{u}:{np.median(per[u]):.0f}" for u in sorted(per))
      + f"; first check, share with n_j <= 1: {np.nanmedian(fc):.3f}")
for v in [x for x in vs if x != 'lloyd25']:
    P(f"Kish effective size at the end, {v}: median {np.median(col(v, lambda r: r['kish_m_median'])):.1f}, "
      f"10 % quantile {np.median(col(v, lambda r: r['kish_m_q10'])):.1f}")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
