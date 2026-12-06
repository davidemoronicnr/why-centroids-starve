"""Analysis of at_scale/s2_revival_anatomy.py: tables and the predictions Q1-Q5 of its docstring.

Run:  python at_scale/s2_analyse.py results/<date>_s2_revival_anatomy [OUT]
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


def col(v, f):
    return np.array([f(by[(v, s)]) for s in seeds_of(v)], dtype=np.float64)


def med(x, f='.3f'):
    x = np.asarray(x, dtype=np.float64)
    return f"{np.nanmedian(x):{f}} ({np.nanmin(x):{f}} to {np.nanmax(x):{f}})"


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"S2: DEEP*, n = {N:,}, k = {K:,}, T = {meta['T']}; the authors' GPU class (FP32) on {meta['gpu']}; seeds {meta['seeds']}")
P(f"run {meta['started']} on {meta['host']}; torch {meta['versions']['torch']}, faiss {meta['versions']['faiss']} "
  f"({meta['versions']['faiss_install']}); code at git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}; "
  f"data fingerprints match: {meta['data']['fingerprints_match']}")
if not all(r.get('finite', True) for r in runs):
    P("WARNING: non-finite centroids in at least one run")
P()
vs = [v for v in ('mb_0.1', 'mb_0.3', 'full_0.1', 'full_0.3') if seeds_of(v)]
P("Medians over the seeds (range). Shares in units of the mean cluster size; cost = SSE increase if deleted, fraction of the SSE")
P(f"{'variant':<9} {'revivals':>18} {'at 1st check':>13} {'median share':>20} {'median cost (1e-6)':>22} "
  f"{'share <= 0.05':>14} {'n_j <= 1':>9} {'train MSE':>10} {'test MSE':>9}")
for v in vs:
    P(f"{v:<9} {med(col(v, lambda r: r['overall']['revivals']), '.0f'):>18} "
      f"{np.median(col(v, lambda r: r['overall']['first_check_revivals'])):>13.0f} "
      f"{med(col(v, lambda r: (r['overall']['share'] or {}).get('0.5', np.nan))):>20} "
      f"{med(1e6 * col(v, lambda r: (r['overall']['cost'] or {}).get('0.5', np.nan)), '.2f'):>22} "
      f"{np.nanmedian(col(v, lambda r: r['overall']['share_le_0_05'] if r['overall']['share_le_0_05'] is not None else np.nan)):>14.3f} "
      f"{np.nanmedian(col(v, lambda r: r['overall']['nj_le1'] if r['overall']['nj_le1'] is not None else np.nan)):>9.3f} "
      f"{np.median(col(v, lambda r: r['train_mse'])):>10.6f} {np.median(col(v, lambda r: r['test_mse'])):>9.6f}")
P()
P("Total cost of all deletions in a run, as a fraction of the SSE (median over the seeds):")
for v in vs:
    P(f"  {v:<9} {np.median(col(v, lambda r: r['overall']['sum_cost'])):.5f}")
P()
P("Children that starve again within one window (fraction of splits; size criterion / mass criterion):")
for v in vs:
    P(f"  {v:<9} size {med(col(v, lambda r: r['children']['restarve_size'] if r['children']['restarve_size'] is not None else np.nan))}"
      f"   mass {med(col(v, lambda r: r['children']['restarve_mass'] if r['children']['restarve_mass'] is not None else np.nan))}"
      f"   (splits per run {np.median(col(v, lambda r: r['children']['splits'])):.0f}; truncated by the end of the run "
      f"{np.median(col(v, lambda r: r['children']['truncated'])):.0f})")
P()
P("Duplicate criterion (distance to the nearest other centroid below that centroid's RMS radius), descriptive:")
for v in vs:
    rows = []
    for s in seeds_of(v):
        for c in by[(v, s)]['checks']:
            rows.append((c['u'], c['splits'], c['duplicate_fraction'], c.get('duplicate_fraction_all')))
    if rows:
        first = [r_ for r_ in rows if r_[0] == min(x[0] for x in rows)]
        P(f"  {v:<9} first check: targets {np.median([r_[2] for r_ in first]):.3f}, all live centroids "
          f"{np.median([r_[3] for r_ in first if r_[3] is not None]):.3f};  all checks pooled: targets "
          f"{np.average([r_[2] for r_ in rows], weights=[r_[1] for r_ in rows]):.3f}")
P()
if {'mb_0.1', 'full_0.3'} <= set(vs):
    sh = np.median(col('mb_0.1', lambda r: r['overall']['share']['0.5']))
    c1 = np.median(col('mb_0.1', lambda r: r['overall']['cost']['0.5']))
    c3 = np.median(col('full_0.3', lambda r: r['overall']['cost']['0.5']))
    P(f"Q1  mb_0.1: median share of revived clusters at most 0.05 ({sh:.3f}) and median cost at most a tenth of "
      f"full_0.3's ({c1:.2e} against {c3:.2e}) -> {verdict(sh <= 0.05 and c1 <= c3 / 10)}")
if {'mb_0.1', 'full_0.1'} <= set(vs):
    a = np.median(col('full_0.1', lambda r: r['overall']['revivals'])); b = np.median(col('mb_0.1', lambda r: r['overall']['revivals']))
    P(f"Q2  full_0.1 at most 2 % of mb_0.1's revivals: {a:.0f} against {b:.0f} ({100 * a / b:.2f} %) -> {verdict(a <= 0.02 * b)}")
if {'full_0.1', 'full_0.3'} <= set(vs):
    sh = np.median(col('full_0.3', lambda r: r['overall']['share']['0.5']))
    common = sorted(set(seeds_of('full_0.1')) & set(seeds_of('full_0.3')))
    d = np.array([100 * (by[('full_0.3', s)]['train_mse'] / by[('full_0.1', s)]['train_mse'] - 1) for s in common])
    P(f"Q3  full_0.3: median share at least 0.15 ({sh:.3f}); does not end below full_0.1 by more than 0.1 % in train MSE "
      f"(per seed, median {np.median(d):+.3f} %, range {d.min():+.3f} to {d.max():+.3f}) -> {verdict(sh >= 0.15 and np.median(d) >= -0.1)}")
if 'mb_0.1' in vs:
    x = np.median(col('mb_0.1', lambda r: r['children']['restarve_size']))
    P(f"Q4  mb_0.1: at least a fifth of the splits have a child that starves again (size criterion): {x:.3f} -> "
      f"{verdict(x >= 0.2)}" + ("; KILL (fewer than a twentieth)" if x < 0.05 else ""))
    f1 = np.median(col('mb_0.1', lambda r: r['overall']['first_check_revivals'] / r['overall']['revivals']))
    nj1 = np.median(col('mb_0.1', lambda r: r['checks'][0]['nj_le1']))
    P(f"Q5  mb_0.1: at least half of the revivals at the first check ({f1:.3f}) and at least 70 % of those had n_j <= 1 "
      f"({nj1:.3f}) -> {verdict(f1 >= 0.5 and nj1 >= 0.7)}")
P()
P("Revivals per check (median over the seeds, where the check revived any):")
for v in vs:
    per = {}
    for s in seeds_of(v):
        for c in by[(v, s)]['checks']:
            per.setdefault(c['u'], []).append(c['splits'])
    P(f"  {v:<9} " + '  '.join(f"{u}:{np.median(per[u]):.0f}" for u in sorted(per)))
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
