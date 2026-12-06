"""The central numbers of the DGX steps D1, D2 and D3 side by side: k = 16,384, 65,536 and 262,144. Written on 23 Nov
2026, evening, after D3; a reading of stored results, no run.

For each step: the median over seeds of the final starved fraction of L_norev and H_norev (% of k), and the medians
of the per-seed paired differences, in %: L_rev against lloyd25 (e-means' gain), H_norev against L_rev (train, test on
the paper's rows, auxiliary rows). Also the median time per update of L_rev and H_norev, and GPU memory peaks.

Run:  python at_scale/dgx_across_k.py [OUT]      (prints; stores in OUT if given, never over an existing file)
"""
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else None
if OUT and os.path.exists(OUT):
    raise SystemExit(f"{OUT} exists and is not overwritten: give a new path")
STEPS = [('D1', 'results/2026-11-23_dgx_d1'), ('D2', 'results/2026-11-23_dgx_d2'), ('D3', 'results/2026-11-23_dgx_d3')]
lines = []


def P(s=''):
    print(s); lines.append(s)


def pct(a, b):
    return 100.0 * (a / b - 1.0)


P("DGX steps side by side (A100; medians over seeds; paired differences per seed, then their median and range)")
P(f"{'step':<4} {'n':>11} {'k':>8} {'seeds':>7} {'L_norev starved':>15} {'H_norev starved':>15} "
  f"{'gain L_rev/lloyd':>17} {'H/L train':>17} {'H/L test':>17} {'H/L aux':>17} {'ms/upd L':>9} {'ms/upd H':>9} {'peak GiB':>8}")
for name, folder in STEPS:
    runs = [json.loads(l) for f in sorted(glob.glob(os.path.join(ROOT, folder, 'runs*.jsonl'))) for l in open(f)]
    meta = json.load(open(sorted(glob.glob(os.path.join(ROOT, folder, 'meta*.json')))[0]))
    n, k = meta['n'], meta['k']
    R = {(r['variant'], r['seed']): r for r in runs}
    seeds = sorted({s for (_, s) in R})
    st = lambda a: float(np.median([100 * R[(a, s)]['final']['starved'] / k for s in seeds]))

    def paired(a, b, key):
        d = [pct(R[(a, s)][key], R[(b, s)][key]) for s in seeds]
        return f"{np.median(d):+.3f} ({min(d):+.3f},{max(d):+.3f})"
    gain = [-pct(R[('L_rev', s)]['train_mse'], R[('lloyd25', s)]['train_mse']) for s in seeds]
    mpu = lambda a: 1000 * float(np.median([R[(a, s)]['time_per_update_median_s'] for s in seeds]))
    peak = max(r['gpu_memory_peak_gib'] for r in runs)
    P(f"{name:<4} {n:>11,} {k:>8,} {str(seeds[0]) + '-' + str(seeds[-1]):>7} {st('L_norev'):>14.2f}% {st('H_norev'):>14.3f}% "
      f"{np.median(gain):>8.3f} ({min(gain):.3f},{max(gain):.3f}) {paired('H_norev', 'L_rev', 'train_mse'):>17} "
      f"{paired('H_norev', 'L_rev', 'test_mse_paper'):>17} {paired('H_norev', 'L_rev', 'test_mse_aux'):>17} "
      f"{mpu('L_rev'):>9.1f} {mpu('H_norev'):>9.1f} {peak:>8.2f}")
P()
P("D1 uses the laptop's starts and 'full' measurements; D2 and D3 the A100's own starts and 'light' / 'epochs'.")
if OUT:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(lines) + '\n')
