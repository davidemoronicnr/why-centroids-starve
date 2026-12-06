"""Paired comparison of two arms of one stored run, seed by seed. Written on 23 Nov 2026, night, to compare arms of
block 2 that its analysis compares only through L_rev (e.g. H_cnt_norev against H_norev); a reading of stored
results, no run.

Run:  python at_scale/paired_compare.py RUNS.jsonl ARM_A ARM_B [ARM_A ARM_B ...] [--out OUT]
Prints, for each pair, the relative difference A against B in %, per common seed and as median (range), for train
MSE, test MSE on the paper's rows and on the auxiliary rows (where present). Stores in OUT if given, never over an
existing file.
"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('runs')
ap.add_argument('arms', nargs='+')
ap.add_argument('--out', default=None)
args = ap.parse_args()
assert len(args.arms) % 2 == 0, "arms come in pairs"
if args.out and os.path.exists(args.out):
    raise SystemExit(f"{args.out} exists and is not overwritten: give a new path")
R = {(r['variant'], r['seed']): r for r in map(json.loads, open(args.runs))}
lines = [f"Paired differences, A against B, % (from {args.runs})"]
keys = [('train_mse', 'train'), ('test_mse_paper', 'test'), ('test_mse_aux', 'aux')]
for a, b in zip(args.arms[::2], args.arms[1::2]):
    seeds = sorted(s for (v, s) in R if v == a and (b, s) in R)
    lines.append(f"{a} against {b}, seeds {seeds}")
    for key, name in keys:
        if not all(key in R[(a, s)] and key in R[(b, s)] for s in seeds):
            continue
        d = [100 * (R[(a, s)][key] / R[(b, s)][key] - 1) for s in seeds]
        lines.append(f"  {name:<5} median {np.median(d):+.3f} (range {min(d):+.3f} to {max(d):+.3f}); per seed "
                     + ' '.join(f"{x:+.3f}" for x in d))
print('\n'.join(lines))
if args.out:
    open(args.out, 'x').write('\n'.join(lines) + '\n')
