"""Analysis of at_scale/s0_paper_row.py: the paper's ablation of revival, criteria R1-R4 of its docstring.

Run:  python at_scale/s0_paper_row_analyse.py results/<date>_s0_paper_row [OUT]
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
recs = [json.loads(l) for l in open(os.path.join(folder, 'runs.jsonl'))]
checks = [r for r in recs if 'check' in r]
runs = {(r['arm'], r['seed'], r['revival']): r for r in recs if 'revival' in r}
k, n = meta['k'], meta['n']
PAPER = dict(test=0.3880, train=0.3613, test_norev=0.3967, train_norev=0.3721, d_test=2.24, d_train=2.97,
             dead_off=26.3, dead_on=0.3, imb_on=1.194, imb_off=1.647, t14_on=0.38762, t14_off=0.39448)
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def get(r, key):
    for part in key.split('.'):
        r = r[part]
    return r


P(f"S0, the paper's row: DEEP*, n = {n:,}, k = {k:,}, T = {meta['T']}, d = {meta['d']}; {meta['data']['n_test']:,} test rows; "
  f"the authors' GPU class on {meta['gpu']}")
P(f"run {meta['started']} on {meta['host']}; torch {meta['versions']['torch']}, triton {meta['versions']['triton']}, "
  f"faiss {meta['versions']['faiss']}; code at git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}")
P(f"data identical to the paper's fingerprints: {meta['data']['fingerprints_match']}")
for c in checks:
    P(f"scorer check (seed {c['seed']}, {c['arm']}): test MSE on the GPU {c['test_mse_gpu']:.8f}, on the CPU {c['test_mse_cpu']:.8f}, "
      f"same nearest centroid for {100 * c['test_labels_equal']:.3f} % of the test rows; first {meta['subset']:,} training rows: "
      f"{c['train_subset_mse_gpu']:.8f} and {c['train_subset_mse_cpu']:.8f}, {100 * c['train_subset_labels_equal']:.3f} % of labels equal")
    P(f"the library started by itself gives exactly the centroids it gives when handed the starts used here: "
      f"{c['library_own_start_equals_given_start']}")
if not all(r.get('finite', True) for r in runs.values()):
    P("WARNING: non-finite centroids in at least one run")
res = {}
for arm in meta['arms']:
    seeds = sorted(s for (a, s, rv) in runs if a == arm and rv and (a, s, False) in runs)
    if not seeds:
        continue
    col = lambda key, rv: np.array([get(runs[(arm, s, rv)], key) for s in seeds], dtype=np.float64)
    rel = lambda key: 100.0 * (col(key, False) - col(key, True)) / col(key, True)
    P()
    r0 = runs[(arm, seeds[0], True)]
    P(f"arm {arm}: {len(seeds)} seeds ({seeds[0]} to {seeds[-1]}); kernels {r0['kernels']}; B = {r0['B']:,}, alpha0 = {r0['alpha0']:.4f}, "
      f"{r0['updates']} updates; {col('seconds', True).mean():.1f} s per run, peak GPU memory {col('peak_gpu_mib', True).max():.0f} MiB")
    P(f"  {'':<34} {'with revival':>14} {'without':>10} {'paper, with':>12} {'paper, without':>15}")
    rows = (('test MSE, median', 'test_mse', PAPER['test'], PAPER['test_norev'], '.6f'),
            ('train MSE (a), median', 'train_mse_last_codes_subset', PAPER['train'], PAPER['train_norev'], '.6f'),
            ('train MSE (b), median', 'train_mse_final', None, None, '.6f'),
            ('clusters < 10 rows, final, median', 'final.dead_lt10', 47, 4313, '.0f'),
            ('clusters < 10 rows, last epoch', 'last_epoch.dead_lt10', None, None, '.0f'),
            ('clusters < 5 % of mean, final', 'final.starved_lt5pct', None, None, '.0f'),
            ('empty clusters, final', 'final.empty', None, None, '.0f'),
            ('imbalance, final, median', 'final.imbalance', PAPER['imb_on'], PAPER['imb_off'], '.3f'),
            ('imbalance, last epoch, median', 'last_epoch.imbalance', None, None, '.3f'),
            ('revived clusters, median', 'revived', None, None, '.0f'))
    for label, key, p_on, p_off, f in rows:
        a, b = np.median(col(key, True)), np.median(col(key, False))
        P(f"  {label:<34} {a:>14{f}} {b:>10{f}} {('' if p_on is None else format(p_on, f)):>12} {('' if p_off is None else format(p_off, f)):>15}")
    P(f"  spread over the seeds (standard deviation / mean), with revival: test {100 * col('test_mse', True).std(ddof=1) / col('test_mse', True).mean():.3f} %, "
      f"train (a) {100 * col('train_mse_last_codes_subset', True).std(ddof=1) / col('train_mse_last_codes_subset', True).mean():.3f} %")
    P("  cost of removing revival, per-seed relative difference:")
    res[arm] = {}
    for label, key, paper in (('test MSE', 'test_mse', PAPER['d_test']), ('train MSE (a)', 'train_mse_last_codes_subset', PAPER['d_train']),
                              ('train MSE (b)', 'train_mse_final', None)):
        x = rel(key)
        ratio = 100 * (np.median(col(key, False)) / np.median(col(key, True)) - 1)
        res[arm][key] = float(np.median(x))
        P(f"    {label:<14} median {np.median(x):+.3f} %   mean {x.mean():+.3f} % (sd {x.std(ddof=1):.3f}, {x.min():+.3f} to {x.max():+.3f})   "
          f"ratio of the medians {ratio:+.3f} %" + ('' if paper is None else f"   paper {paper:+.2f} %"))
    res[arm]['dead_off'] = float(100 * np.median(col('final.dead_lt10', False)) / k)
    res[arm]['dead_on'] = float(100 * np.median(col('final.dead_lt10', True)) / k)
    res[arm]['test'] = float(np.median(col('test_mse', True)))
    res[arm]['train'] = float(np.median(col('train_mse_last_codes_subset', True)))
    P(f"  clusters under ten rows in the final assignment: {res[arm]['dead_off']:.2f} % of k without revival "
      f"(range {100 * col('final.dead_lt10', False).min() / k:.2f} to {100 * col('final.dead_lt10', False).max() / k:.2f}), "
      f"{res[arm]['dead_on']:.2f} % with (paper {PAPER['dead_off']} % and {PAPER['dead_on']} %)")
    P(f"  against the paper's Table 14 (epochs not stated): test MSE {np.median(col('test_mse', True)):.5f} and {np.median(col('test_mse', False)):.5f} "
      f"here, {PAPER['t14_on']} and {PAPER['t14_off']} there")

P()
registered = meta.get('profile', 'paper') == 'paper' and meta.get('batch_law', 'throughput') == 'throughput'
if not registered:
    P(f"exploratory run (profile {meta.get('profile')}, batch law {meta.get('batch_law')}): no criterion")
elif meta['T'] != 3 and 'bf16' in res:
    b = res['bf16']
    med = lambda key, rv: float(np.median([get(runs[('bf16', sd, rv)], key) for (a, sd, r2) in runs if a == 'bf16' and r2 == rv]))
    t_on, t_off = med('test_mse', True), med('test_mse', False)
    d_on, d_off = 100 * (t_on / PAPER['t14_on'] - 1), 100 * (t_off / PAPER['t14_off'] - 1)
    ok5 = abs(d_on) <= 0.1 and abs(d_off) <= 0.2 and abs(b['dead_off'] - PAPER['dead_off']) <= 2
    P(f"T-scan, T = {meta['T']} (R1 to R4 are for T = 3 and are not evaluated here)")
    P(f"R5 at T = {meta['T']} (Table 14: test within 0.1 % of {PAPER['t14_on']} with revival, within 0.2 % of {PAPER['t14_off']} without, "
      f"dead clusters within 2 points of {PAPER['dead_off']} %): {t_on:.5f} ({d_on:+.3f} %), {t_off:.5f} ({d_off:+.3f} %), "
      f"{b['dead_off']:.2f} %  -> {'MATCHES' if ok5 else 'does not match'}")
elif 'bf16' in res:
    b = res['bf16']
    med = lambda key, rv: float(np.median([get(runs[('bf16', sd, rv)], key) for (a, sd, r2) in runs if a == 'bf16' and r2 == rv]))
    t_on, t_off = med('test_mse', True), med('test_mse', False)
    d_on, d_off = 100 * (t_on / PAPER['t14_on'] - 1), 100 * (t_off / PAPER['t14_off'] - 1)
    ok5 = abs(d_on) <= 0.1 and abs(d_off) <= 0.2 and abs(b['dead_off'] - PAPER['dead_off']) <= 2
    P(f"R5 at T = 3 (Table 14: test within 0.1 % of {PAPER['t14_on']} with revival, within 0.2 % of {PAPER['t14_off']} without, "
      f"dead clusters within 2 points of {PAPER['dead_off']} %): {t_on:.5f} ({d_on:+.3f} %), {t_off:.5f} ({d_off:+.3f} %), "
      f"{b['dead_off']:.2f} %  -> {'MATCHES' if ok5 else 'does not match'}")
    ok1 = 1.9 <= b['test_mse'] <= 2.6 and 2.6 <= b['train_mse_last_codes_subset'] <= 3.3
    P(f"R1 (bf16: test +1.9 to +2.6 %, train (a) +2.6 to +3.3 %): test {b['test_mse']:+.3f} %, train (a) "
      f"{b['train_mse_last_codes_subset']:+.3f} %  -> {'HOLDS' if ok1 else 'FAILS'}")
    dt, dr = 100 * (b['test'] / PAPER['test'] - 1), 100 * (b['train'] / PAPER['train'] - 1)
    ok2 = abs(dt) <= 0.3 and abs(dr) <= 0.5
    P(f"R2 (bf16, with revival: test within 0.3 % of {PAPER['test']}, train (a) within 0.5 % of {PAPER['train']}): test {b['test']:.5f} "
      f"({dt:+.3f} %), train (a) {b['train']:.5f} ({dr:+.3f} %)  -> {'HOLDS' if ok2 else 'FAILS'}")
    ok3 = 23 <= b['dead_off'] <= 30 and b['dead_on'] < 1
    P(f"R3 (bf16: 23 to 30 % of the clusters under ten rows without revival, below 1 % with): {b['dead_off']:.2f} % and "
      f"{b['dead_on']:.2f} %  -> {'HOLDS' if ok3 else 'FAILS'}")
    if 'fp32' in res:
        f = res['fp32']
        d1 = abs(f['test_mse'] - b['test_mse']); d2 = abs(f['train_mse_last_codes_subset'] - b['train_mse_last_codes_subset'])
        d3 = abs(f['dead_off'] - b['dead_off']); d4 = abs(f['dead_on'] - b['dead_on'])
        ok4 = d1 <= 0.2 and d2 <= 0.2 and d3 <= 2 and d4 <= 2
        P(f"R4 (fp32 against bf16: R1 medians within 0.2 points, R3 medians within 2 points): differences {d1:.3f} and {d2:.3f} points; "
          f"{d3:.2f} and {d4:.2f} points  -> {'HOLDS' if ok4 else 'FAILS'}")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
