"""Analysis of at_scale/dgx_scale.py (DGX steps D0-D3 of AT_SCALE_PLAN.md, section 4d), with the predictions as drafted
there. DRAFT of 22-23 Nov 2026, night, written with the script; not used yet.

Run:  python at_scale/dgx_scale_analyse.py d0 results/<date>_dgx_d0 [--out OUT]
      python at_scale/dgx_scale_analyse.py d1 results/<date>_dgx_d1 [--out OUT]
      python at_scale/dgx_scale_analyse.py d2 results/<date>_dgx_d2 --ref results/<date>_dgx_d1 [--out OUT]
      python at_scale/dgx_scale_analyse.py d3 results/<date>_dgx_d3 --ref results/<date>_dgx_d2 [--out OUT]
Reads every runs*.jsonl and meta*.json of the folder (parts included). Laptop references: block 2
(results/2026-11-22_sh_decompose/) and S-H (results/2026-11-22_sh_paper/). Prints the analysis; stores it in OUT if
given, never over an existing file.
"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('step', choices=['d0', 'd1', 'd2', 'd3'])
ap.add_argument('folder')
ap.add_argument('--ref', default=None, help='the A100 folder of the previous step (d2: D1; d3: D2)')
ap.add_argument('--out', default=None)
args = ap.parse_args()
if args.out and os.path.exists(args.out):
    raise SystemExit(f"{args.out} exists and is not overwritten: give a new path")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BLOCK2 = os.path.join(ROOT, 'results', '2026-11-22_sh_decompose', 'runs.jsonl')
SH = os.path.join(ROOT, 'results', '2026-11-22_sh_paper', 'runs.jsonl')
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def load(folder):
    runs = [json.loads(l) for f in sorted(glob.glob(os.path.join(folder, 'runs*.jsonl'))) for l in open(f)]
    metas = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, 'meta*.json')))]
    return runs, metas


def by_key(runs, measure=None):
    return {(r['variant'], r['seed']): r for r in runs if measure is None or r.get('measure') == measure}


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def starved_pct(r, k):
    return 100.0 * r['final']['starved'] / k


def med(v):
    return float(np.median(v)) if len(v) else float('nan')


def table(R, k, arms, seeds):
    P(f"  {'arm':<9} {'n':>2} {'starved %':>9} {'revivals':>8} {'train':>9} {'test':>9} {'aux':>9} {'run s':>7} {'ms/upd':>7}")
    for a in arms:
        rr = [R[(a, s)] for s in seeds if (a, s) in R]
        if not rr:
            continue
        mpu = [1000 * r['time_per_update_median_s'] for r in rr if r.get('time_per_update_median_s')]
        P(f"  {a:<9} {len(rr):>2} {med([starved_pct(r, k) for r in rr]):>9.2f} "
          f"{med([r.get('revivals', {}).get('total', 0) for r in rr]):>8.0f} {med([r['train_mse'] for r in rr]):>9.6f} "
          f"{med([r['test_mse_paper'] for r in rr]):>9.6f} {med([r['test_mse_aux'] for r in rr]):>9.6f} "
          f"{med([r['seconds_run'] for r in rr]):>7.1f} {med(mpu) if mpu else float('nan'):>7.1f}")


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


runs, metas = load(args.folder)
m0 = metas[0]
k, n = m0['k'], m0['n']
P(f"DGX step {args.step}: n = {n:,}, k = {k:,}, T = {m0['T']}; {m0['gpu']} (driver {m0.get('driver')}), host {m0['host']}; "
  f"parts {len(metas)}; code at git {m0['git_commit']}{' + uncommitted changes' if m0['git_dirty'] else ''}; "
  f"torch {m0['versions']['torch']} (CUDA {m0['versions']['torch_cuda']}), triton {m0['versions']['triton']}")
P(f"  data: {m0['data']['rows_in_file']:,} rows in the file; fingerprints {m0['data']['fingerprints_match']}; "
  f"extra training rows from {m0['data']['extra_rows_from']}")
measure = m0['measure'][0]
R = by_key(runs, measure)
seeds = sorted({s for (_, s) in R})
arms = [a for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev', 'L_rev_lib') if any(a == x for (x, _) in R)]
P()
P(f"Medians over seeds {seeds} (measurements '{measure}'); starved = below 5 % of the mean size, % of k, at the end")
table(R, k, arms, seeds)
lap2 = by_key([json.loads(l) for l in open(BLOCK2)])
lapsh = by_key([json.loads(l) for l in open(SH)])

if args.step == 'd0':
    P()
    P("D0: each run against the laptop's run of the same arm and seed (block 2); pass if the train MSE is within 0.1 %")
    ok = True
    for (a, s), r in sorted(R.items()):
        L = lap2.get((a, s))
        if L is None:
            P(f"  {a} seed {s}: no laptop run"); ok = False; continue
        d = pct(r['train_mse'], L['train_mse'])
        ok &= abs(d) <= 0.1
        sp = (L['time_per_update_median_s'] / r['time_per_update_median_s']) if r.get('time_per_update_median_s') else None
        P(f"  {a:<9} seed {s}: train {d:+.3f} %, test {pct(r['test_mse_paper'], L['test_mse_paper']):+.3f} %, "
          f"aux {pct(r['test_mse_aux'], L['test_mse_aux']):+.3f} %; run {r['seconds_run']:.1f} s against {L['seconds_run']:.1f} s "
          f"(x{L['seconds_run'] / r['seconds_run']:.1f})" + (f", per update x{sp:.1f}" if sp else '')
          + f"; starts equal to the laptop's: {r.get('starts_same_as_compared')}; GPU memory peak {r.get('gpu_memory_peak_gib')} GiB")
    fp = all(m0['data']['fingerprints_match'].values())
    tri = any(a == 'L_rev_lib' for (a, _) in R)
    P(f"   train-MSE criterion {'HOLDS' if ok else 'FAILS'}; fingerprints {'match' if fp else 'DO NOT match'}; the library's "
      f"Triton path (arm L_rev_lib) {'ran' if tri else 'FAILS: no L_rev_lib record (see the log of the run)'}")
    P(f"-> D0 {'PASSES' if ok and fp and tri else 'FAILS'}")

if args.step == 'd1':
    P()
    st = med([starved_pct(R[('L_norev', s)], k) for s in seeds if ('L_norev', s) in R])
    r1 = abs(st - 28.66) <= 2
    P(f"R1  L_norev starved at the end {st:.2f} % against 28.66 % +- 2 (S-H, laptop) -> {verdict(r1)}")
    sh = med([starved_pct(R[('H_norev', s)], k) for s in seeds if ('H_norev', s) in R])
    r2 = sh < 0.1
    P(f"R2  H_norev starved at the end {sh:.3f} % (fewer than 0.1 %?) -> {verdict(r2)}")
    r3 = True
    for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev'):
        ref, src = (lap2, 'block 2') if a in ('lloyd25', 'L_rev', 'H_norev') else (lapsh, 'S-H')
        ss = [s for s in seeds if (a, s) in R and (a, s) in ref]
        if not ss:
            P(f"R3  {a}: no common seeds"); r3 = False; continue
        tr = pct(med([R[(a, s)]['train_mse'] for s in ss]), med([ref[(a, s)]['train_mse'] for s in ss]))
        tkey = 'test_mse_paper' if src == 'block 2' else 'test_mse'
        te = pct(med([R[(a, s)]['test_mse_paper'] for s in ss]), med([ref[(a, s)][tkey] for s in ss]))
        o = abs(tr) <= 0.05 and abs(te) <= 0.1
        line = f"R3  {a:<8} against {src} (seeds {ss}): train {tr:+.3f} %, test (paper) {te:+.3f} %"
        if src == 'block 2':
            ta = pct(med([R[(a, s)]['test_mse_aux'] for s in ss]), med([ref[(a, s)]['test_mse_aux'] for s in ss]))
            o &= abs(ta) <= 0.1
            line += f", test (aux) {ta:+.3f} %"
        r3 &= o
        P(line + f" -> {verdict(o)}")
    # R3' and the rule for a failed R3: added on 23 Nov 2026 after the code test, before D0 (dgx_scale.py, under D1)
    r3p = True
    for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev'):
        ref, src = (lap2, 'block 2') if a in ('lloyd25', 'L_rev', 'H_norev') else (lapsh, 'S-H')
        ss = [s for s in seeds if (a, s) in R and (a, s) in ref]
        if not ss:
            P(f"R3' {a}: no common seeds"); r3p = False; continue
        tr = pct(med([R[(a, s)]['train_mse'] for s in ss]), med([ref[(a, s)]['train_mse'] for s in ss]))
        o = abs(tr) <= 0.05
        line = f"R3' {a:<8} against {src}: train {tr:+.3f} %"
        if src == 'block 2':
            ta = pct(med([R[(a, s)]['test_mse_aux'] for s in ss]), med([ref[(a, s)]['test_mse_aux'] for s in ss]))
            o &= abs(ta) <= 0.1
            line += f", test (aux) {ta:+.3f} %"
        if all((a, s) in lap2 and (a, s) in lapsh for s in ss):
            rtr = pct(med([lap2[(a, s)]['train_mse'] for s in ss]), med([lapsh[(a, s)]['train_mse'] for s in ss]))
            rte = pct(med([lap2[(a, s)]['test_mse_paper'] for s in ss]), med([lapsh[(a, s)]['test_mse'] for s in ss]))
            line += f"; laptop repeat (block 2 against S-H, same seeds): train {rtr:+.3f} %, test (paper) {rte:+.3f} %"
        r3p &= o
        P(line + f" -> {verdict(o)}")
    killed = not (r1 and r2 and r3)
    P(f"-> R1 {verdict(r1)}, R2 {verdict(r2)}, R3 {verdict(r3)}, R3' {verdict(r3p)}; kill (machine independence) "
      f"{'TRIGGERED: no D2 until the cause is found' if killed else 'not triggered'}")
    if killed:
        found = r1 and r2 and r3p
        P("   cause counted as found by the rule added after the code test: "
          + ("yes, R3 fails only on the paper's 5,000 test rows; D2 starts" if found else "no; D2 waits for Davide"))

if args.step in ('d2', 'd3'):
    assert args.ref, "--ref: the A100 folder of the previous step"
    runs0, metas0 = load(args.ref)
    k0 = metas0[0]['k']
    R0 = by_key(runs0, metas0[0]['measure'][0])
    s0 = sorted({s for (_, s) in R0})
    P()
    P(f"Against the previous step on the A100 ({args.ref}: k = {k0:,}, seeds {s0})")
    st, st0 = (med([starved_pct(RR[('L_norev', s)], kk) for s in ss if ('L_norev', s) in RR])
               for RR, kk, ss in ((R, k, seeds), (R0, k0, s0)))
    l1 = abs(st - st0) <= 3
    P(f"L1  L_norev starved at the end {st:.2f} % against {st0:.2f} % (within 3 points?) -> {verdict(l1)}")
    sh = med([starved_pct(R[('H_norev', s)], k) for s in seeds if ('H_norev', s) in R])
    l2 = sh < 1
    P(f"L2  H_norev starved at the end {sh:.3f} % (fewer than 1 %?) -> {verdict(l2)}")

    def gain(RR, ss):
        return med([-pct(RR[('L_rev', s)]['train_mse'], RR[('lloyd25', s)]['train_mse']) for s in ss
                    if ('L_rev', s) in RR and ('lloyd25', s) in RR])
    g, g0 = gain(R, seeds), gain(R0, s0)
    l3 = abs(g - g0) <= 0.15
    P(f"L3  L_rev's gain over lloyd25 in train MSE {g:.3f} % against {g0:.3f} % (within 0.15 points?) -> {verdict(l3)}")
    dtr = [pct(R[('H_norev', s)]['train_mse'], R[('L_rev', s)]['train_mse']) for s in seeds if ('H_norev', s) in R and ('L_rev', s) in R]
    dte = [pct(R[('H_norev', s)]['test_mse_aux'], R[('L_rev', s)]['test_mse_aux']) for s in seeds if ('H_norev', s) in R and ('L_rev', s) in R]
    l4 = med(dtr) < 0 and med(dte) < 0
    P(f"L4  H_norev against L_rev: train {med(dtr):+.3f} %, test (aux) {med(dte):+.3f} % (both below 0?) -> {verdict(l4)}")
    kill = st < 10 or (med(dtr) > 0 and med(dte) > 0)
    P(f"-> L1 {verdict(l1)}, L2 {verdict(l2)}, L3 {verdict(l3)}, L4 {verdict(l4)}; kill (the account is local to k near "
      f"{k0:,}) {'TRIGGERED' if kill else 'not triggered'}")

if args.out:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, 'x').write('\n'.join(out) + '\n')
