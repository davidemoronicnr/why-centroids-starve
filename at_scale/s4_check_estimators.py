"""Check of the U-statistic estimators of at_scale/s4_effective_dimension.py (21 Nov 2026, before S4 was run).

(1) the O(m^2 d) formulas of estimates() against brute force over all distinct ordered quadruples (m = 7, d = 5);
(2) translation invariance; (3) unbiasedness by Monte Carlo (m = 12, d = 6, Gaussian, 20,000 samples, seed 0);
(4) the synthetic spectra hit their target participation ratios.

Run:  python at_scale/s4_check_estimators.py OUT      (OUT must not exist)
"""
import importlib.util
import itertools
import os
import sys

import numpy as np

OUT = sys.argv[1]
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten")
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('s4', os.path.join(HERE, 's4_effective_dimension.py'))
s4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s4)
lines = []


def P(s):
    print(s); lines.append(s)


def traces(x):
    """(tr Sigma^2 estimate, (tr Sigma)^2 estimate) by the formulas of estimates()."""
    m = len(x)
    xc = x - x.mean(0)
    G = xc @ xc.T
    g = np.diag(G).copy(); off = G - np.diag(g)
    s1, s2, r = off.sum(), (off * off).sum(), off.sum(1)
    s3 = (r * r).sum() - s2
    p2, p3, p4 = m * (m - 1), m * (m - 1) * (m - 2), m * (m - 1) * (m - 2) * (m - 3)
    y3 = (s1 * s1 - 4 * s3 - 2 * s2) / p4
    return s2 / p2 - 2 * s3 / p3 + y3, (g.sum() ** 2 - (g * g).sum()) / p2 - 2 * (g * (s1 - 2 * r)).sum() / p3 + y3


rng = np.random.default_rng(0)
x = rng.standard_normal((7, 5)) * [3, 1, 0.5, 0.2, 2] + [1, -2, 0.5, 3, 0]
k2 = np.mean([((x[i] - x[j]) @ (x[k] - x[l])) ** 2 / 4 for i, j, k, l in itertools.permutations(range(7), 4)])
k1 = np.mean([((x[i] - x[j]) @ (x[i] - x[j])) * ((x[k] - x[l]) @ (x[k] - x[l])) / 4
              for i, j, k, l in itertools.permutations(range(7), 4)])
t2, t1 = traces(x)
P(f"(1) tr(Sigma^2): formula {t2:.10f}, brute force {k2:.10f};  (tr Sigma)^2: formula {t1:.10f}, brute force {k1:.10f}; "
  f"estimates()['ustat'] = t1/t2: {bool(np.isclose(s4.estimates(x)['ustat'], t1 / t2))}")
P(f"(2) translation invariant: {bool(np.isclose(s4.estimates(x + 100.0)['ustat'], s4.estimates(x)['ustat']))}")
lam = np.array([5.0, 2.0, 1.0, 1.0, 0.5, 0.1])
acc = np.zeros(2)
for _ in range(20000):
    acc += traces(rng.standard_normal((12, 6)) * np.sqrt(lam) + 7.0)
P(f"(3) Monte Carlo means: tr(Sigma^2) {acc[0] / 20000:.4f} (true {(lam ** 2).sum():.4f}); "
  f"(tr Sigma)^2 {acc[1] / 20000:.4f} (true {lam.sum() ** 2:.4f})")
P(f"(4) participation ratios of the spectra: {[round(float(s4.pr(s4.spectrum(t))), 4) for t in s4.D_TARGETS]} "
  f"for targets {s4.D_TARGETS}")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, 'x').write('\n'.join(lines) + '\n')
