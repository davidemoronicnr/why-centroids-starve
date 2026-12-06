"""Repeatability of the GPU runs: the same arm, seed, starts and code path run twice. Written on 23 Nov 2026, night,
after the DGX code test showed that L_rev's two runs ('full' and 'light') differ while the other arms agree.

Compares stored results only (no run):
  1. the laptop, at the paper's setting (n = 10^6, k = 16,384): block 2 (results/2026-11-22_sh_decompose/) against
     S-H (results/2026-11-22_sh_paper/), the arms both have (L_rev, H_norev, lloyd25), seeds 1-10;
  2. the A100 code test (results/2026-11-23_dgx_codetest/, seed 99, n = 250,000, k = 4,096): 'full' against 'light';
  3. the same A100 runs against the laptop's code tests at the same seed and size
     (results/2026-11-22_shp_s3_codetest_seed99/sh_paper/ and results/2026-11-22_shd_codetest_seed99/).
Relative differences in %, first named against second.

Run:  python at_scale/repeat_compare.py [OUT]      (prints; stores in OUT if given, never over an existing file)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else None
if OUT and os.path.exists(OUT):
    raise SystemExit(f"{OUT} exists and is not overwritten: give a new path")
lines = []


def P(s=''):
    print(s); lines.append(s)


def load(rel):
    return [json.loads(l) for l in open(os.path.join(ROOT, rel))]


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def test(r):
    return r['test_mse_paper'] if 'test_mse_paper' in r else r['test_mse']


def rev(r):
    v = r.get('revivals')
    return v.get('total') if isinstance(v, dict) else v


b2 = {(r['variant'], r['seed']): r for r in load('results/2026-11-22_sh_decompose/runs.jsonl')}
sh = {(r['variant'], r['seed']): r for r in load('results/2026-11-22_sh_paper/runs.jsonl')}
P("1. Laptop, paper's setting: block 2 against S-H (same code path, same starts); train, test on the paper's 5,000 rows")
for a in ('L_rev', 'H_norev', 'lloyd25'):
    ss = [s for s in range(1, 11) if (a, s) in b2 and (a, s) in sh]
    tr = [pct(b2[(a, s)]['train_mse'], sh[(a, s)]['train_mse']) for s in ss]
    te = [pct(test(b2[(a, s)]), test(sh[(a, s)])) for s in ss]
    P(f"  {a:<8} seeds {ss[0]}-{ss[-1]}: per seed train max |d| {max(map(abs, tr)):.4f} %, test max |d| {max(map(abs, te)):.4f} %")
    for s, x, y in zip(ss, tr, te):
        P(f"    seed {s:>2}: train {x:+.4f} %, test {y:+.4f} %, revivals {rev(b2[(a, s)])} against {rev(sh[(a, s)])}")
    for sub in ([s for s in ss if s <= 5], ss):
        mtr = pct(np.median([b2[(a, s)]['train_mse'] for s in sub]), np.median([sh[(a, s)]['train_mse'] for s in sub]))
        mte = pct(np.median([test(b2[(a, s)]) for s in sub]), np.median([test(sh[(a, s)]) for s in sub]))
        P(f"    medians over seeds {sub[0]}-{sub[-1]}: train {mtr:+.4f} %, test {mte:+.4f} %")

dg = {(r['variant'], r['measure']): r for r in load('results/2026-11-23_dgx_codetest/runs.jsonl')}
P()
P("2. A100 code test (seed 99, n = 250,000, k = 4,096): 'light' against 'full' (gpu_driver.run called the same way)")
for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev'):
    f, l = dg[(a, 'full')], dg[(a, 'light')]
    P(f"  {a:<8} train {pct(l['train_mse'], f['train_mse']):+.3e} %, test {pct(l['test_mse_paper'], f['test_mse_paper']):+.3e} %, "
      f"aux {pct(l['test_mse_aux'], f['test_mse_aux']):+.3e} %; revivals {rev(f)} and {rev(l)}; starved {f['final']['starved']} and "
      f"{l['final']['starved']}")

lp = {r['variant']: r for r in load('results/2026-11-22_shp_s3_codetest_seed99/sh_paper/runs.jsonl')}
ld = {r['variant']: r for r in load('results/2026-11-22_shd_codetest_seed99/runs.jsonl')}
P()
P("3. A100 code test against the laptop's code tests at seed 99 (same size; starts not compared)")
for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev'):
    for ms in ('full', 'light'):
        r = dg[(a, ms)]
        s = (f"  {a:<8} {ms:<5} against shp_s3_codetest/sh_paper: train {pct(r['train_mse'], lp[a]['train_mse']):+.4f} %, "
             f"test {pct(r['test_mse_paper'], test(lp[a])):+.3f} %")
        if a in ld:
            s += (f"; against shd_codetest: train {pct(r['train_mse'], ld[a]['train_mse']):+.4f} %, "
                  f"test {pct(r['test_mse_paper'], ld[a]['test_mse_paper']):+.3f} %, aux {pct(r['test_mse_aux'], ld[a]['test_mse_aux']):+.4f} %")
        P(s)
P()
P("Laptop code tests against each other at seed 99 (shd_codetest against shp_s3_codetest/sh_paper):")
for a in ('lloyd25', 'L_rev', 'H_norev'):
    P(f"  {a:<8} train {pct(ld[a]['train_mse'], lp[a]['train_mse']):+.4f} %, test {pct(ld[a]['test_mse_paper'], test(lp[a])):+.4f} %, "
      f"revivals {rev(ld[a])} against {rev(lp[a])}")

if OUT:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(lines) + '\n')
