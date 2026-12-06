"""Analysis of at_scale/s4_synthetic_window.py: starved fraction against the window for each D, W_c(D) by the
interpolation of S1b's A5, and predictions W1, W2 and the kill as registered.

Run:  python at_scale/s4_synthetic_window_analyse.py results/<date>_s4_synthetic_window [OUT]
Prints the analysis; stores it in OUT if given, never over an existing file.
"""
import json
import math
import os
import sys

import numpy as np

folder = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
if OUT is not None and os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten: give a new path")
meta = json.load(open(os.path.join(folder, 'meta.json')))
runs = [json.loads(l) for l in open(os.path.join(folder, 'runs.jsonl'))]
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"Synthetic window law: d = {meta['d']}, C = {meta['C']} components of {meta['m']} rows, k = {meta['k']}, B = {meta['B']}, "
  f"T = {meta['T']}; seeds {meta['seeds']}; {meta['gpu']}; run {meta['started']}; code at git {meta['git_commit']}"
  f"{' + uncommitted changes' if meta['git_dirty'] else ''}")
Ds = sorted({r['D'] for r in runs})
WC, ok1, ok2 = {}, True, True
for D in Ds:
    ws = sorted({r['w'] for r in runs if r['D'] == D})
    meds, lost = [], []
    for w in ws:
        sel = [r for r in runs if r['D'] == D and r['w'] == w]
        meds.append(100 * float(np.median([r['starved_frac'] for r in sel])))
        lost.append(100 * float(np.median([r['lost_frac'] for r in sel])))
    dtrue = next(r['D_true'] for r in runs if r['D'] == D)
    P()
    P(f"D = {D} (participation ratio of the covariance {dtrue:.3f}); median over seeds, % starved of k (% of components that lost "
      f"a centroid)")
    P('  ' + '  '.join(f"w {w}: {m:.2f} ({l:.1f})" for w, m, l in zip(ws, meds, lost)))
    mono = all(meds[i + 1] < meds[i] or meds[i + 1] - meds[i] <= 2 for i in range(len(meds) - 1))
    ok1 &= mono
    wc, where = None, ''
    for i, m in enumerate(meds):
        if m < 1:
            if i == 0:
                wc, where = ws[0], ' (at or below the smallest window)'
            else:
                x0, x1, y0 = math.log(ws[i - 1]), math.log(ws[i]), meds[i - 1]
                wc = math.exp(x0 + (1 - y0) * (x1 - x0) / (m - y0))
            break
    WC[D] = wc
    inside = wc is not None and D <= wc <= 2 * D
    ok2 &= inside
    P(f"  W1 falls as w grows -> {verdict(mono)}; W_c = " + (f"{wc:.2f}{where}" if wc else f"above the grid (largest {ws[-1]})")
      + f"; W2 between {D} and {2 * D} -> {verdict(inside)}")
P()
P(f"-> W1 {verdict(ok1)}; W2 {verdict(ok2)}")
if WC.get(64) and WC.get(4):
    P(f"Kill (W_c(64) < 4 W_c(4)): W_c(64) = {WC[64]:.2f}, W_c(4) = {WC[4]:.2f}, ratio {WC[64] / WC[4]:.2f} -> "
      f"{'TRIGGERED' if WC[64] < 4 * WC[4] else 'not triggered'}")
else:
    P("Kill: W_c(64) or W_c(4) not determined inside the grid; reported as such")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
