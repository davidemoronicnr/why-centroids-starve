"""Paired comparisons for the findings of the landscape certificate (written 24 Nov 2026 at about 05:16, after the registered run
had ended and its analysis had been read; descriptive, none of these numbers is a registered outcome).

Run:  python at_scale/landscape_certificate_paired.py results/<folder> [OUT]     (OUT must not exist)

The arms share their starts seed by seed (S-H's laptop starts; h-means uses its own warm start), so seed s of one arm is
paired with seed s of another. Version lloyd20 unless stated.
  1. Barriers in units of the median one-row deletion term (resolution.json), and b_seq / d.
  2. The largest b_seq over all seeds of each arm, and over all arms.
  3. How much of the gap between an arm's start and another arm's start its chain closes, per seed.
  4. The chain ends compared across arms, per seed: train and auxiliary test MSE.
  5. Fingerprints of the +20 codebooks against the stored +20 values, per arm.
  6. Depth at a fixed barrier: per seed, d at the largest threshold whose b_seq is at most 1e-6, 1e-5, 1e-4 times F0
     (b_seq and d only grow along the chain, so this is the depth the chain certifies below that barrier).
"""
import json
import os
import sys

import numpy as np

folder = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
if out and os.path.exists(out):
    sys.exit(f'{out} exists and is not overwritten')
runs = [json.loads(line) for line in open(os.path.join(folder, 'runs.jsonl'))]
res = json.load(open(os.path.join(folder, 'resolution.json')))
row = res['one_row_delta_median_over_F']
ORDER = ['L_norev', 'lloyd25', 'L_rev', 'H_norev', 'Hartigan25', 'pisces', 'hmeans']
lines = []
P = lines.append


def get(version, arm):
    return {r['seed']: r for r in runs if r['version'] == version and r['arm'] == arm}


def s(v, f='{:.3g}'):
    v = np.asarray(v, float)
    return f"{f.format(np.median(v))} ({f.format(v.min())} to {f.format(v.max())})"


for version in ('lloyd20', 'raw'):
    P(f'=== version {version}')
    P(f'1-2. barriers: b_seq / F0, the same in median one-row deletion terms ({row:.3e} F), b_seq / d, d / F0; '
      'medians (range) over the seeds, and the largest b_seq')
    allmax = []
    for a in ORDER:
        R = get(version, a)
        c = [R[k]['curve'][-1] for k in sorted(R)]
        bs = [q['b_seq'] for q in c]
        allmax.append((max(bs), a))
        P(f"  {a:<11} b_seq {s(bs)} = {s([b / row for b in bs], '{:.1f}')} rows; b_seq / d {s([q['b_seq'] / q['d'] for q in c])}; "
          f"d {s([q['d'] for q in c])}; largest b_seq {max(bs):.3e}")
    P(f"  largest b_seq over all arms and seeds: {max(allmax)[0]:.3e} ({max(allmax)[1]})")
    P('')
    P('3. gap closed by the chain of arm A towards the start of arm B, per seed: (F0_A - Fend_A) / (F0_A - F0_B)')
    for a, b in (('lloyd25', 'L_rev'), ('lloyd25', 'H_norev'), ('L_rev', 'H_norev'), ('L_norev', 'L_rev'), ('lloyd25', 'Hartigan25')):
        A, B = get(version, a), get(version, b)
        f = [(A[k]['F0'] - A[k]['F_final']) / (A[k]['F0'] - B[k]['F0']) for k in sorted(A) if k in B]
        P(f"  {a:<10} towards {b:<10} {s(f)}  (seeds {sorted(set(A) & set(B))})")
    P('')
    P('4. chain end of arm A against chain end and start of arm B, per seed (relative difference, %): train; auxiliary test rows')
    for a, b in (('L_norev', 'L_rev'), ('L_norev', 'H_norev'), ('L_norev', 'pisces'), ('lloyd25', 'L_rev'),
                 ('L_rev', 'H_norev'), ('H_norev', 'pisces'), ('Hartigan25', 'H_norev')):
        A, B = get(version, a), get(version, b)
        ks = sorted(set(A) & set(B))
        ee = [100 * (A[k]['end']['train_mse'] / B[k]['end']['train_mse'] - 1) for k in ks]
        es = [100 * (A[k]['end']['train_mse'] / B[k]['start']['train_mse'] - 1) for k in ks]
        ea = [100 * (A[k]['end']['test_mse_aux'] / B[k]['end']['test_mse_aux'] - 1) for k in ks]
        sa = [100 * (A[k]['end']['test_mse_aux'] / B[k]['start']['test_mse_aux'] - 1) for k in ks]
        P(f"  end {a:<10} vs end {b:<10} train {s(ee, '{:+.3f}')}, aux {s(ea, '{:+.3f}')};  vs start {b:<10} train {s(es, '{:+.3f}')}, aux {s(sa, '{:+.3f}')}")
    P('')
    P('6. depth d / F0 certified below a fixed barrier: d at the largest threshold with b_seq <= barrier (0 if none); '
      'medians (range) over the seeds')
    P(f"  {'arm':<11} " + ' '.join(f"{'b_seq <= %.0e' % bar:<31}" for bar in (1e-6, 1e-5, 1e-4)))
    for a in ORDER:
        R = get(version, a)
        cols = []
        for bar in (1e-6, 1e-5, 1e-4):
            cols.append(s([max([c['d'] for c in R[k]['curve'] if c['b_seq'] <= bar], default=0.0) for k in sorted(R)]))
        P(f"  {a:<11} " + ' '.join(f'{c:<31}' for c in cols))
    P('')
    if version == 'lloyd20':
        P('5. fingerprints of the +20 codebooks against the stored +20 train MSE, max |rel| per arm')
        for a in ORDER:
            R = get(version, a)
            v = [abs(r['fingerprint']['rel_diff_after20']) for r in R.values() if 'rel_diff_after20' in r['fingerprint']]
            P(f"  {a:<11} {max(v):.1e} ({len(v)} seeds)" if v else f"  {a:<11} no stored +20 value")
        P('')
txt = '\n'.join(lines) + '\n'
print(txt)
if out:
    with open(out, 'x') as f:
        f.write(txt)
