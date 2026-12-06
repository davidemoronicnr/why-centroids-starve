"""Analysis of at_scale/sh_decompose.py: the table of arms, decision rules DR1, DR2, DR2b and DR3 as registered, the
time course of starvation, and the wall-clock per update.

Run:  python at_scale/sh_decompose_analyse.py results/<date>_sh_decompose [OUT]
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
L_NOREV_STARVED = 28.66              # % of k, S-H at the paper's setting (results/2026-11-22_sh_paper/analysis.txt)
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def seeds(v):
    return sorted(s for (w, s) in by if w == v)


def common(*vs):
    return sorted(set.intersection(*[set(seeds(v)) for v in vs]))


def col(v, f, ss=None):
    return np.array([f(by[(v, s)]) for s in (ss if ss is not None else seeds(v))], dtype=np.float64)


def rel(a, b, key, ss):
    return np.array([100 * (by[(a, s)][key] / by[(b, s)][key] - 1) for s in ss])


def mr(x, f='.3f'):
    return f"{np.median(x):+{f}} ({np.min(x):+{f}} to {np.max(x):+{f}})" if len(x) else 'n/a'


P(f"Decomposition of H: DEEP*, n = {meta['n']:,}, k = {K:,}, T = {meta['T']}; the authors' GPU class (FP32) on {meta['gpu']}")
P(f"run {meta['started']} on {meta['host']}; torch {meta['versions']['torch']}, faiss {meta['versions']['faiss']}; code at git "
  f"{meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}; data fingerprints match: "
  f"{meta['data']['fingerprints_match']}; auxiliary test rows {meta['data']['aux_file']}")
if not all(r.get('finite', True) for r in runs):
    P("WARNING: non-finite centroids in at least one run")
order = ['L_rev', 'H_norev', 'H_hm_norev', 'H_hm_rev', 'H_cnt_norev', 'H_until5_norev', 'H_until16_norev', 'H_until5_rev',
         'Hartigan25', 'Hartigan3', 'lloyd25', 'L_rev_lib']
arms = [a for a in order if seeds(a)]
P()
P("Medians over the seeds. starved = below 5 % of the mean size, % of k, at the end; test on the paper's 5,000 rows and on "
  "the auxiliary 100,000; +20 = after 20 more Lloyd iterations")
P(f"{'arm':<16} {'n':>2} {'starved':>8} {'revivals':>8} {'train':>9} {'test':>9} {'aux':>9} {'train+20':>9} {'imbal':>6} "
  f"{'r':>5} {'r_P':>5} {'run s':>6} {'ms/upd':>7}")
for a in arms:
    au = [by[(a, s)]['audit'] for s in seeds(a) if by[(a, s)].get('audit')]
    tpu = [by[(a, s)].get('time_per_update_median_s') for s in seeds(a) if by[(a, s)].get('time_per_update_median_s')]
    P(f"{a:<16} {len(seeds(a)):>2} {100 * np.median(col(a, lambda r: r['final']['starved'])) / K:>7.2f}% "
      f"{np.median(col(a, lambda r: r.get('revivals', {}).get('total', 0))):>8.0f} {np.median(col(a, lambda r: r['train_mse'])):>9.6f} "
      f"{np.median(col(a, lambda r: r['test_mse_paper'])):>9.6f} {np.median(col(a, lambda r: r['test_mse_aux'])):>9.6f} "
      f"{np.median(col(a, lambda r: r['after20']['train_mse'])):>9.6f} {np.median(col(a, lambda r: r['final']['imbalance'])):>6.3f} "
      f"{(np.median([x['r'] for x in au]) if au else float('nan')):>5.0f} {(np.median([x['r_P'] for x in au]) if au else float('nan')):>5.0f} "
      f"{np.median(col(a, lambda r: r['seconds_run'])):>6.1f} {(1000 * np.median(tpu) if tpu else float('nan')):>7.1f}")
P()
for ref in ('L_rev', 'lloyd25'):
    if not seeds(ref):
        continue
    P(f"Per-seed relative differences against {ref} (same starts), %: median (range)")
    for a in [x for x in arms if x != ref]:
        ss = common(a, ref)
        P(f"  {a:<16} seeds {len(ss):>2}  train {mr(rel(a, ref, 'train_mse', ss))}  test {mr(rel(a, ref, 'test_mse_paper', ss))}  "
          f"aux {mr(rel(a, ref, 'test_mse_aux', ss))}")
    P()
# DR1
if seeds('H_hm_norev'):
    st = 100 * np.median(col('H_hm_norev', lambda r: r['final']['starved'])) / K
    reading = ("Kish's m is not what removes starvation" if st < L_NOREV_STARVED / 5 else
               "Kish's m is what removes starvation" if st > L_NOREV_STARVED / 2 else "Kish's m partly removes it")
    P(f"DR1  H_hm_norev starved at the end {st:.2f} % against L without revival {L_NOREV_STARVED} % (S-H); thresholds "
      f"{L_NOREV_STARVED / 5:.2f} and {L_NOREV_STARVED / 2:.2f} % -> {reading}")


def G(a):
    ss = common(a, 'lloyd25')
    return float(np.median([(by[('lloyd25', s)]['train_mse'] - by[(a, s)]['train_mse']) / by[('lloyd25', s)]['train_mse']
                            for s in ss])) if ss else float('nan')


if seeds('H_norev') and seeds('lloyd25'):
    gH = G('H_norev')
    for name, tag in (('Hartigan25', 'DR2 '), ('Hartigan3', 'DR2b')):
        if seeds(name):
            g = G(name)
            reading = ("H's gain does not need the bias-under-noise reading: the noise-free Hartigan rule gets most of it"
                       if g > gH / 2 else "the noise-free Hartigan rule accounts for at most half of H's gain")
            P(f"{tag} G({name}) = {100 * g:.3f} %, G(H_norev) = {100 * gH:.3f} %, half of it {50 * gH:.3f} % -> {reading}")
if seeds('L_rev') and seeds('H_norev'):
    for a in ('H_until5_norev', 'H_until16_norev', 'H_until5_rev'):
        ss = common(a, 'L_rev', 'H_norev')
        if not ss:
            continue
        sh = [(by[('L_rev', s)]['train_mse'] - by[(a, s)]['train_mse']) / (by[('L_rev', s)]['train_mse'] - by[('H_norev', s)]['train_mse'])
              for s in ss]
        P(f"DR3  {a:<16} keeps {np.median(sh):+.2f} of H_norev's train gain over L_rev (seeds {ss}; range {min(sh):+.2f} to {max(sh):+.2f})")
P()
P("Time course: median starved, % of k (u = update; closing = the closing means)")
for a in [x for x in arms if by[(x, seeds(x)[0])].get('checkpoints')]:
    cks = by[(a, seeds(a)[0])]['checkpoints']
    vals = [np.median([100 * by[(a, s)]['checkpoints'][i]['starved'] / K for s in seeds(a)]) for i in range(len(cks))]
    P(f"  {a:<16} " + '  '.join(f"{c['u']}:{v:.2f}" for c, v in zip(cks, vals)))
P()
tp = {a: np.median(col(a, lambda r: r['time_per_update_median_s'])) for a in arms
      if all(by[(a, s)].get('time_per_update_median_s') for s in seeds(a))}
if 'L_rev' in tp:
    P("Wall-clock per update (median over seeds of each run's median), against L_rev on the same code path: " +
      ', '.join(f"{a} {1000 * v:.1f} ms ({100 * (v / tp['L_rev'] - 1):+.0f} %)" for a, v in tp.items()))
for a in ('Hartigan25', 'Hartigan3', 'lloyd25'):
    if seeds(a):
        P(f"Wall-clock of {a}: median {np.median(col(a, lambda r: r['seconds_run'])):.1f} s per run")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
