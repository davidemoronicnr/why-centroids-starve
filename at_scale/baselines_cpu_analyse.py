"""Analysis of at_scale/baselines_cpu.py: the table, predictions P1-P4 as registered, and the unpredicted order of H,
PISCES and h-means.

Run:  python at_scale/baselines_cpu_analyse.py results/<date>_baselines_cpu results/2026-11-22_sh_paper
          [--decompose results/<date>_sh_decompose] [--out OUT]

The GPU runs of S-H (sh_paper) give lloyd25, L_rev and H_norev on the paper's test rows; the decomposition, when
given, gives the same variants on the auxiliary test rows as well. Prints the analysis; stores it in OUT if given,
never over an existing file.
"""
import argparse
import json
import os
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('folder')
ap.add_argument('sh_paper')
ap.add_argument('--decompose', default=None)
ap.add_argument('--out', default=None)
a = ap.parse_args()
if a.out is not None and os.path.exists(a.out):
    sys.exit(f"{a.out} exists and is not overwritten: give a new path")
meta = json.load(open(os.path.join(a.folder, 'meta.json')))
cpu = {(r['method'], r['seed']): r for r in map(json.loads, open(os.path.join(a.folder, 'runs.jsonl')))}
shp = {(r['variant'], r['seed']): r for r in map(json.loads, open(os.path.join(a.sh_paper, 'runs.jsonl')))}
dec = {}
if a.decompose:
    dec = {(r['variant'], r['seed']): r for r in map(json.loads, open(os.path.join(a.decompose, 'runs.jsonl')))}
K, N = meta['k'], meta['n']
for ref in [a.sh_paper] + ([a.decompose] if a.decompose else []):
    m2 = json.load(open(os.path.join(ref, 'meta.json')))
    if (m2['n'], m2['k']) != (N, K):
        print(f"{ref} is at n = {m2['n']:,}, k = {m2['k']:,}, not at n = {N:,}, k = {K:,}: its comparisons are not made")
        if ref == a.sh_paper:
            shp = {}
        else:
            dec = {}
out = []


def P(*x):
    s = ' '.join(str(v) for v in x); print(s); out.append(s)


def seeds(d, m):
    return sorted(s for (w, s) in d if w == m)


def get(r, key):
    """Value of a metric; the S-H records call the paper's test MSE `test_mse`."""
    if key == 'test_mse_paper' and key not in r:
        return r['test_mse']
    return r[key]


def paired(d1, m1, d2, m2, key):
    ss = sorted(set(seeds(d1, m1)) & set(seeds(d2, m2)))
    return ss, np.array([100 * (get(d1[(m1, s)], key) / get(d2[(m2, s)], key) - 1) for s in ss])


def mr(x, f='.3f'):
    return f"{np.median(x):+{f}} ({np.min(x):+{f}} to {np.max(x):+{f}})" if len(x) else 'n/a'


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"External baselines on the CPU: DEEP*, n = {N:,}, k = {K:,}, T = {meta['T']}; seeds {meta['seeds']}; "
  f"{meta['threads']} threads on {meta['cpu']}")
P(f"run {meta['started']} on {meta['host']}; faiss {meta['versions']['faiss']}, numpy {meta['versions']['numpy']}, numba "
  f"{meta['versions']['numba']}; {meta['pisces_source']}; {meta['hmeans_source']}; code at git {meta['git_commit']}"
  f"{' + uncommitted changes' if meta['git_dirty'] else ''}; data fingerprints match: {meta['data']['fingerprints_match']}")
P(f"GPU references: {a.sh_paper}" + (f" and {a.decompose}" if a.decompose else ''))
if not all(r['finite'] for r in cpu.values()):
    P("WARNING: non-finite centroids in at least one run")
P()
methods = [m for m in ('faiss25', 'emeans_cpu', 'pisces', 'hmeans') if seeds(cpu, m)]
P("Medians over the seeds (range). starved = clusters below 5 % of the mean size; times in seconds")
P(f"{'method':<11} {'n':>2} {'train MSE':>10} {'test paper':>11} {'test aux':>9} {'starved':>8} {'empty':>6} {'splits':>7} "
  f"{'fit s':>7} {'score s':>8} {'peak MB':>8}")
for m in methods:
    rs = [cpu[(m, s)] for s in seeds(cpu, m)]
    md = lambda f: float(np.median([f(r) for r in rs]))
    P(f"{m:<11} {len(rs):>2} {md(lambda r: r['train_mse']):>10.6f} {md(lambda r: r['test_mse_paper']):>11.6f} "
      f"{md(lambda r: r['test_mse_aux']):>9.6f} {md(lambda r: r['final']['starved']):>8.0f} {md(lambda r: r['final']['empty']):>6.0f} "
      f"{md(lambda r: r['info'].get('splits', 0)):>7.0f} {md(lambda r: r['fit_s']):>7.1f} {md(lambda r: r['score_s']):>8.1f} "
      f"{md(lambda r: r['peak_rss_mb']):>8.0f}")
P()
P("Per-seed relative differences, % (median, range); same start where the method takes one")
if seeds(cpu, 'emeans_cpu'):
    for m in [x for x in methods if x not in ('emeans_cpu', 'hmeans')]:
        for key in ('train_mse', 'test_mse_paper', 'test_mse_aux'):
            P(f"  {m:<10} vs emeans_cpu  {key:<15} {mr(paired(cpu, m, cpu, 'emeans_cpu', key)[1])}")
P()
# P1
ss, tr = paired(cpu, 'faiss25', shp, 'lloyd25', 'train_mse')
_, te = paired(cpu, 'faiss25', shp, 'lloyd25', 'test_mse_paper')
if len(ss):
    ok = bool((np.abs(tr) <= 0.1).all() and (np.abs(te) <= 0.1).all())
    P(f"P1  faiss25 against lloyd25 of S-H (seeds {ss}): train {mr(tr)} %, test {mr(te)} %; every seed within 0.1 % -> "
      f"{verdict(ok)}")
# P2
ss, tr = paired(cpu, 'emeans_cpu', shp, 'L_rev', 'train_mse')
_, te = paired(cpu, 'emeans_cpu', shp, 'L_rev', 'test_mse_paper')
if len(ss):
    ok = abs(np.median(tr)) <= 0.05 and abs(np.median(te)) <= 0.1
    P(f"P2  emeans_cpu against L_rev of S-H (seeds {ss}): train {mr(tr)} % (median within 0.05 %?), test {mr(te)} % "
      f"(median within 0.1 %?) -> {verdict(ok)}")
# P3
ss, te = paired(cpu, 'pisces', cpu, 'emeans_cpu', 'test_mse_paper')
if len(ss):
    ok = -0.35 <= np.median(te) <= -0.19 and bool((te < 0).all())
    _, ta = paired(cpu, 'pisces', cpu, 'emeans_cpu', 'test_mse_aux')
    _, ttr = paired(cpu, 'pisces', cpu, 'emeans_cpu', 'train_mse')
    P(f"P3  pisces against emeans_cpu, test (paper) {mr(te)} %: median in [-0.35, -0.19] and {int((te < 0).sum())} of "
      f"{len(te)} seeds below -> {verdict(ok)}; (reported) test aux {mr(ta)} %, train {mr(ttr)} %")
# P4
if seeds(cpu, 'hmeans') and seeds(cpu, 'emeans_cpu'):
    h = np.array([cpu[('hmeans', s)]['train_mse'] for s in seeds(cpu, 'hmeans')])
    e = np.median([cpu[('emeans_cpu', s)]['train_mse'] for s in seeds(cpu, 'emeans_cpu')])
    d = 100 * (np.median(h) / e - 1)
    ok = -0.8 <= d <= -0.2 and bool((h < e).all())
    P(f"P4  hmeans train MSE, median {np.median(h):.6f} against the median of emeans_cpu {e:.6f}: {d:+.3f} % (in [-0.8, -0.2]?), "
      f"{int((h < e).sum())} of {len(h)} seeds below that median -> {verdict(ok)}")
    for key in ('test_mse_paper', 'test_mse_aux'):
        hv = np.median([cpu[('hmeans', s)][key] for s in seeds(cpu, 'hmeans')])
        ev = np.median([cpu[('emeans_cpu', s)][key] for s in seeds(cpu, 'emeans_cpu')])
        P(f"    (no prediction) hmeans {key}: {100 * (hv / ev - 1):+.3f} % against the median of emeans_cpu")
P()
P("No prediction: H (H_norev, GPU) against pisces and hmeans")
refs = [('S-H', shp)] + ([('decomposition', dec)] if dec else [])
for label, d in refs:
    if not seeds(d, 'H_norev'):
        continue
    keys = ('train_mse', 'test_mse_paper') + (('test_mse_aux',) if label == 'decomposition' else ())
    for m in ('pisces',):
        for key in keys:
            ss, x = paired(cpu, m, d, 'H_norev', key)
            P(f"  {m:<7} vs H_norev of {label:<13} paired (seeds {ss}) {key:<15} {mr(x)} %")
    for key in keys:
        hv = np.median([get(cpu[('hmeans', s)], key) for s in seeds(cpu, 'hmeans')]) if seeds(cpu, 'hmeans') else np.nan
        Hv = np.median([get(d[('H_norev', s)], key) for s in seeds(d, 'H_norev')])
        P(f"  hmeans  vs H_norev of {label:<13} medians (h-means {len(seeds(cpu, 'hmeans'))} seeds, H {len(seeds(d, 'H_norev'))}) "
          f"{key:<15} {100 * (hv / Hv - 1):+.3f} %")
if a.out is not None:
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out, 'x').write('\n'.join(out) + '\n')
