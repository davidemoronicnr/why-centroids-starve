"""Analysis of at_scale/s0_compare.py: tables and the criteria C1-C3 and P4 written in its docstring.

Run:  python at_scale/s0_analyse.py results/<date>_s0_<profile> [OUT]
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
rows = [json.loads(l) for l in open(os.path.join(folder, 'runs.jsonl'))]
checks = [r for r in rows if r['variant'] == 'init_check']
rows = [r for r in rows if r['variant'] != 'init_check']
seeds = sorted({r['seed'] for r in rows})
by = {(r['variant'], r['seed']): r for r in rows}
names = [v for v in meta['variants'] if all((v, s) in by for s in seeds)]
n, k = meta['n'], meta['k']
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def col(v, key):
    return np.array([by[(v, s)][key] for s in seeds], dtype=np.float64)


def rel(v, r, key):
    """per-seed relative difference of variant v against variant r, in per cent"""
    return 100.0 * (col(v, key) - col(r, key)) / col(r, key)


def fmt(x):
    return f"{x.mean():+.3f} % (sd {x.std(ddof=1):.3f}, {x.min():+.3f} to {x.max():+.3f})"


P(f"S0, profile {meta['profile']}: n = {n:,}, k = {k:,}, T = {meta['T']}, d = {meta['d']}, seeds {seeds}; "
  f"{meta['data']['n_test']:,} test rows")
P(f"run {meta['started']} on {meta['host']} with {meta['threads']} threads; python {meta['versions']['python']}, "
  f"numpy {meta['versions']['numpy']}, faiss {meta['versions']['faiss']}; code at git {meta['git_commit']}"
  f"{' + uncommitted changes' if meta['git_dirty'] else ''}")
P(f"data identical to the paper's fingerprints: {meta['data']['fingerprints_match']}")
P(f"library: B = {meta['library']['B']:,}, alpha0 = {meta['library']['alpha0']:.6f}, initial mass {meta['library']['init_mass']:.3g}, "
  f"delta {meta['library']['delta']:g}   |   paper: B = {meta['paper']['B']:,}, alpha0 = {meta['paper']['alpha0']:.6f}, "
  f"initial mass {meta['paper']['init_mass']:g}, delta {meta['paper']['delta']:g}")
for c in checks:
    P(f"seed {c['seed']}: the library started by itself gives exactly the centroids it gives when handed the same start: {c['identical']}"
      + (f"; driven batch by batch it gives exactly the centroids of its train(): {c['manual_identical']}" if 'manual_identical' in c else ''))
if not all(by[(v, s)].get('finite', True) for v in names for s in seeds):
    P("WARNING: non-finite centroids in at least one run")
P()
P(f"{'variant':<15} {'train MSE':>10} {'test MSE':>10} {'revived':>8} {'<10 pts':>8} {'  %':>6} {'<5% mean':>9} {'imbal.':>7} "
  f"{'updates':>7} {'alpha0':>7} {'sec':>6}")
for v in names:
    P(f"{v:<15} {col(v, 'train_mse').mean():>10.6f} {col(v, 'test_mse').mean():>10.6f} {col(v, 'revived').mean():>8.1f} "
      f"{col(v, 'dead_lt10').mean():>8.1f} {100 * col(v, 'dead_lt10').mean() / k:>6.2f} {col(v, 'starved_lt5pct').mean():>9.1f} "
      f"{col(v, 'imbalance').mean():>7.3f} {col(v, 'updates').mean():>7.0f} {col(v, 'alpha0').mean():>7.4f} {col(v, 'seconds').mean():>6.1f}")
P("(means over the seeds)")
P()

have = set(names)
if {'ref', 'ours'} <= have:
    sd_tr = 100 * col('ref', 'train_mse').std(ddof=1) / col('ref', 'train_mse').mean()
    sd_te = 100 * col('ref', 'test_mse').std(ddof=1) / col('ref', 'test_mse').mean()
    P(f"spread of ref over the seeds (standard deviation / mean): train {sd_tr:.3f} %, test {sd_te:.3f} %")
    P()
    P("C1  ours against ref, per-seed relative difference (criterion: |mean| <= 0.3 %)")
    ok1 = True
    for a, b in (('ours', 'ref'), ('ours_norev', 'ref_norev')):
        if {a, b} <= have:
            for key in ('train_mse', 'test_mse'):
                x = rel(a, b, key); ok1 &= abs(x.mean()) <= 0.3
                P(f"    {a:<11} vs {b:<10} {key[:-4]:<6} {fmt(x)}")
    P(f"    -> C1 {'HOLDS' if ok1 else 'FAILS'}")
    P()
if {'ref', 'mirror'} <= have:
    P("C2  mirror against ref, seed by seed (criterion: every |difference| <= spread of ref / 5; revived within 2 %)")
    ok2 = True
    for a, b in (('mirror', 'ref'), ('mirror_norev', 'ref_norev')):
        if {a, b} <= have:
            for key in ('train_mse', 'test_mse'):
                x = rel(a, b, key)
                lim = (100 * col(b, key).std(ddof=1) / col(b, key).mean()) / 5
                ok2 &= bool(np.abs(x).max() <= lim)
                P(f"    {a:<12} vs {b:<10} {key[:-4]:<6} max |difference| {np.abs(x).max():.5f} %   limit {lim:.5f} %   "
                  f"per seed: {' '.join(f'{v:+.5f}' for v in x)}")
    ra, rb = col('mirror', 'revived'), col('ref', 'revived')
    ok2 &= bool((np.abs(ra - rb) <= 0.02 * rb).all())
    P(f"    revived clusters, mirror / ref per seed: {' '.join(f'{int(a)}/{int(b)}' for a, b in zip(ra, rb))}")
    P(f"    -> C2 {'HOLDS' if ok2 else 'FAILS'}")
    if 'ref_ulp' in have:
        P("C2b mirror against ref compared with ref_ulp against ref (criterion: root-mean-square differences within a factor 3)")
        ok2b = True
        for key in ('train_mse', 'test_mse'):
            a, b = rel('mirror', 'ref', key), rel('ref_ulp', 'ref', key)
            ra_, rb_ = float(np.sqrt((a ** 2).mean())), float(np.sqrt((b ** 2).mean()))
            ratio = ra_ / rb_ if rb_ > 0 else float('inf')
            ok2b &= (1 / 3 <= ratio <= 3)
            P(f"    {key[:-4]:<6} rms mirror-ref {ra_:.5f} %   rms ref_ulp-ref {rb_:.5f} %   ratio {ratio:.2f}   "
              f"ref_ulp per seed: {' '.join(f'{v:+.5f}' for v in b)}")
        ru = col('ref_ulp', 'revived')
        P(f"    revived clusters, ref_ulp / ref per seed: {' '.join(f'{int(a)}/{int(b)}' for a, b in zip(ru, rb))}")
        P(f"    -> C2b {'HOLDS' if ok2b else 'FAILS'}")
    if {'aligned'} <= have:
        P("    aligned (own draws, own assignment code) against ref:")
        for a, b in (('aligned', 'ref'), ('aligned_norev', 'ref_norev')):
            if {a, b} <= have:
                for key in ('train_mse', 'test_mse'):
                    P(f"    {a:<13} vs {b:<10} {key[:-4]:<6} {fmt(rel(a, b, key))}")
    P()
singles = [v for v in ('mirror-tail', 'mirror-mass', 'mirror-delta', 'mirror-alpha', 'mirror-reset') if v in have]
if singles and 'mirror' in have:
    P("C3  one choice put back to what emeans_np.py did before S0, against mirror (prediction: |mean| <= 0.1 % each)")
    ok3 = True
    for v in singles:
        for key in ('train_mse', 'test_mse'):
            x = rel(v, 'mirror', key); ok3 &= abs(x.mean()) <= 0.1
            P(f"    {v:<13} {key[:-4]:<6} {fmt(x)}")
        P(f"    {v:<13} revived {col(v, 'revived').mean():.1f} (mirror {col('mirror', 'revived').mean():.1f}), "
          f"updates {col(v, 'updates').mean():.0f}")
    P(f"    -> prediction C3 {'HOLDS' if ok3 else 'FAILS'}")
    P()
if {'ref', 'ref_norev'} <= have:
    P("P4  without revival against with revival (paper, n = 10^6, k = 16,384, T = 3: train +2.97 %, test +2.24 %;")
    P("    clusters under ten points 26.3 % without revival and 0.3 % with it)")
    for a, b in (('ref_norev', 'ref'), ('ours_norev', 'ours'), ('mirror_norev', 'mirror')):
        if {a, b} <= have:
            for key in ('train_mse', 'test_mse'):
                P(f"    {a:<13} vs {b:<7} {key[:-4]:<6} {fmt(rel(a, b, key))}")
            P(f"    clusters under ten points: {a} {100 * col(a, 'dead_lt10').mean() / k:.2f} % "
              f"({' '.join(str(int(v)) for v in col(a, 'dead_lt10'))} of {k:,}), {b} {100 * col(b, 'dead_lt10').mean() / k:.2f} %; "
              f"under 5 % of the mean size: {100 * col(a, 'starved_lt5pct').mean() / k:.2f} % and {100 * col(b, 'starved_lt5pct').mean() / k:.2f} %; "
              f"empty: {100 * col(a, 'empty').mean() / k:.2f} % and {100 * col(b, 'empty').mean() / k:.2f} %")
    if meta['profile'] == 'reduced':
        x = rel('ref_norev', 'ref', 'test_mse').mean(); f10 = 100 * col('ref_norev', 'dead_lt10').mean() / k
        P(f"    -> predicted for ref_norev: test +1.5 to +3 % ({'inside' if 1.5 <= x <= 3 else 'OUTSIDE'}: {x:+.2f} %), "
          f"18 to 35 % under ten points ({'inside' if 18 <= f10 <= 35 else 'OUTSIDE'}: {f10:.1f} %)")
    P()
if 'lloyd25' in have:
    P("Reference line: against Lloyd at 25 iterations from the same starts (empty clusters kept)")
    for v in [x for x in ('ref', 'ours', 'ref_norev', 'ours_norev') if x in have]:
        P(f"    {v:<11} train {fmt(rel(v, 'lloyd25', 'train_mse'))}   test {fmt(rel(v, 'lloyd25', 'test_mse'))}")
    P(f"    lloyd25: clusters under ten points {100 * col('lloyd25', 'dead_lt10').mean() / k:.2f} %, empty {100 * col('lloyd25', 'empty').mean() / k:.2f} %, "
      f"imbalance {col('lloyd25', 'imbalance').mean():.3f}")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
