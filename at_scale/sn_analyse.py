"""Analysis of at_scale/sn_negative.py: per configuration the table of arms, D, duplicates, and predictions N1-N7 and
the kill as registered.

Run:  python at_scale/sn_analyse.py results/<date>_sn_negative [OUT]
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
by = {(r['dataset'], r['k'], r['arm'], r['seed']): r for r in runs}
HURTS = [('kddcup99', 256), ('kddcup99', 1024), ('kddcup99', 4096), ('shuttle', 256), ('shuttle', 1024), ('covertype', 256)]
LEVEL = [('covertype', 1024), ('covertype', 4096)]
ARMS = ['lloyd25', 'L_rev', 'L_norev', 'H_rev', 'H_norev']
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def seeds(ds, k, arm):
    return sorted(s for (d, kk, a, s) in by if d == ds and kk == k and a == arm)


def paired(ds, k, a, b, key):
    ss = sorted(set(seeds(ds, k, a)) & set(seeds(ds, k, b)))
    return np.array([100 * (by[(ds, k, a, s)][key] / by[(ds, k, b, s)][key] - 1) for s in ss])


def med(ds, k, arm, f):
    v = [f(by[(ds, k, arm, s)]) for s in seeds(ds, k, arm)]
    return float(np.median(v)) if v else float('nan')


def u1(r):
    return next((c['starved'] for c in r.get('checkpoints', []) if c['u'] == 1), float('nan'))


def mr(x, f='.2f'):
    return f"{np.median(x):+{f}} ({np.min(x):+{f}} to {np.max(x):+{f}})" if len(x) else 'n/a'


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"S-N: T = {meta['T']}, seeds {meta['seeds']}; the authors' GPU class (FP32) on {meta['gpu']}; run {meta['started']}; code at "
  f"git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}")
for ds, info in meta['data'].items():
    P(f"  {ds}: n = {info['n_train']:,}, d = {info['d']}, test {info['n_test']:,}; archive SHA-256 {info['archive_sha256'][:16]}..., "
      f"train {info['train_sha256'][:16]}...")
configs = sorted({(r['dataset'], r['k']) for r in runs}, key=lambda c: (c[0], c[1]))
D = {}
for ds, k in configs:
    first = by.get((ds, k, 'lloyd25', meta['seeds'][0]))
    dim = (first or {}).get('dimension', {})
    any_r = next(r for r in runs if r['dataset'] == ds and r['k'] == k)
    P()
    P(f"{ds}, k = {k:,}: B = {any_r['B']:,} (B/k = {any_r['B_per_centroid']:.2f}), alpha0 = {any_r['alpha0']:.4f}, window per centroid "
      f"{any_r['window_per_centroid']:.1f} rows")
    for th in ('ge200', 'ge20'):
        x = dim.get(th, {})
        if x:
            P(f"  D over clusters with {th[2:]}+ rows ({x['clusters']}): plugin {x['plugin']}, gauss {x['gauss']}, ustat {x['ustat']}")
    D[(ds, k)] = dim.get('ge200', {}).get('plugin')
    P(f"  {'arm':<8} {'n':>2} {'starved u1':>10} {'starved end':>11} {'revivals':>8} {'train':>10} {'test':>10} {'test/lloyd':>10} "
      f"{'dup':>12} {'calib':>8}")
    for arm in ARMS:
        ss = seeds(ds, k, arm)
        if not ss:
            continue
        dups = [by[(ds, k, arm, s)].get('duplicates') for s in ss if by[(ds, k, arm, s)].get('duplicates')]
        dup = (f"{sum(d['dup'] for d in dups)}/{sum(d['targets'] for d in dups)}" if dups else '')
        cal = (f"{sum(d['calib_dup'] for d in dups) / max(1, sum(d['calib_n'] for d in dups)):.2f}" if dups else '')
        tl = paired(ds, k, arm, 'lloyd25', 'test_mse_test') if arm != 'lloyd25' else np.array([0.0])
        P(f"  {arm:<8} {len(ss):>2} {100 * med(ds, k, arm, u1) / k:>9.2f}% {100 * med(ds, k, arm, lambda r: r['final']['starved']) / k:>10.2f}% "
          f"{med(ds, k, arm, lambda r: r.get('revivals', {}).get('total', 0)):>8.0f} {med(ds, k, arm, lambda r: r['train_mse']):>10.5g} "
          f"{med(ds, k, arm, lambda r: r['test_mse_test']):>10.5g} {np.median(tl):>+9.2f}% {dup:>12} {cal:>8}")
P()
P("Predictions (medians over seeds; paired differences of test MSE in %)")
dsets = sorted({ds for ds, _ in configs})
ok1 = True
for ds in dsets:
    d = D.get((ds, 256))
    o = d is not None and d < 8
    ok1 &= o
    P(f"N1  {ds}: D (plugin, clusters with 200+ rows, k = 256) = {d} -> {'below 8' if o else 'not below 8'}")
P(f"-> N1 {verdict(ok1)}")
ok2, kill = True, False
for ds, k in configs:
    st = 100 * med(ds, k, 'L_norev', lambda r: r['final']['starved']) / k
    ok2 &= st < 2
    dD = D.get((ds, 256))
    if st > 10 and dD is not None and dD < 8:
        kill = True
    P(f"N2  {ds} k = {k}: L_norev starved at the end {st:.2f} %")
P(f"-> N2 {verdict(ok2)}; kill (more than 10 % starved on a data set with D below 8) {'TRIGGERED' if kill else 'not triggered'}")
ok2p, killp = True, False                       # added after the code test: the excess over lloyd25 of the same seed
for ds, k in configs:
    ss = sorted(set(seeds(ds, k, 'L_norev')) & set(seeds(ds, k, 'lloyd25')))
    ex = 100 * np.median([by[(ds, k, 'L_norev', s)]['final']['starved'] - by[(ds, k, 'lloyd25', s)]['final']['starved']
                          for s in ss]) / k
    ok2p &= ex < 2
    dD = D.get((ds, 256))
    if ex > 10 and dD is not None and dD < 8:
        killp = True
    P(f"N2' {ds} k = {k}: excess of L_norev's starved fraction over lloyd25's (median per seed) {ex:+.2f} % of k "
      f"(lloyd25 itself {100 * med(ds, k, 'lloyd25', lambda r: r['final']['starved']) / k:.2f} %)")
P(f"-> N2' {verdict(ok2p)}; kill' (excess above 10 % on a data set with D below 8) {'TRIGGERED' if killp else 'not triggered'}")
ok3, tested = True, 0
for ds, k in configs:
    dups = [by[(ds, k, 'L_rev', s)].get('duplicates') for s in seeds(ds, k, 'L_rev') if by[(ds, k, 'L_rev', s)].get('duplicates')]
    if not dups:
        P(f"N3  {ds} k = {k}: no revival observed")
        continue
    frac = sum(d['dup'] for d in dups) / max(1, sum(d['targets'] for d in dups))
    cal = sum(d['calib_dup'] for d in dups) / max(1, sum(d['calib_n'] for d in dups))
    if cal >= 0.5:
        P(f"N3  {ds} k = {k}: duplicates {frac:.2f} of the revived; calibration {cal:.2f} -> not testable here")
        continue
    tested += 1
    ok3 &= frac <= 1 / 3
    P(f"N3  {ds} k = {k}: duplicates {frac:.2f} of the revived (calibration {cal:.2f}) -> {verdict(frac <= 1 / 3)}")
P(f"-> N3 {verdict(ok3) if tested else 'not testable in any configuration'} ({tested} configurations testable)")
ok4 = True
for c in HURTS + LEVEL:
    if c not in configs:
        continue
    x = paired(*c, 'L_norev', 'L_rev', 'test_mse_test')
    o = np.median(x) < -5 if c in HURTS else abs(np.median(x)) <= 1
    ok4 &= o
    P(f"N4  {c[0]} k = {c[1]}: L_norev against L_rev, test {mr(x)} % ({'below -5 %?' if c in HURTS else 'within 1 %?'}) -> {verdict(o)}")
P(f"-> N4 {verdict(ok4)}")
ok5, ok6 = True, True
for ds, k in configs:
    sH = med(ds, k, 'H_norev', lambda r: r['final']['starved'])
    sL = med(ds, k, 'L_norev', lambda r: r['final']['starved'])
    x = paired(ds, k, 'H_norev', 'L_norev', 'test_mse_test')
    ok5 &= sH <= sL
    ok6 &= abs(np.median(x)) <= 1
    P(f"N5/N6  {ds} k = {k}: starved H_norev {sH:.0f}, L_norev {sL:.0f}; H_norev against L_norev, test {mr(x)} %")
P(f"-> N5 {verdict(ok5)}; N6 {verdict(ok6)}")
ok7 = True
for c in HURTS:
    if c not in configs:
        continue
    x = paired(*c, 'H_norev', 'H_rev', 'test_mse_test')
    ok7 &= np.median(x) < -5
    P(f"N7  {c[0]} k = {c[1]}: H_norev against H_rev, test {mr(x)} % (below -5 %?) -> {verdict(np.median(x) < -5)}")
P(f"-> N7 {verdict(ok7)}")
P()
P("Reported without prediction: H_rev against L_rev, test MSE, %")
for ds, k in configs:
    P(f"  {ds} k = {k}: {mr(paired(ds, k, 'H_rev', 'L_rev', 'test_mse_test'))}")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
