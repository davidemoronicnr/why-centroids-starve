"""The changed sentences of main.tex c7a26f20 against the files that produced their numbers (5 Dec 2026, 09:19 CET,
written by Claude Code before it was run; run once, output in check_text.txt next to this file).

The work order is the last table of section 4 of the note of 5 Dec; each number is recomputed here from the stored
runs or from the script's own formula, not taken from the note's tables.
(a) The abstract in the form of paper_git/ARXIV_CHECKLIST.md (\\% -> %, -- -> -, $...$ kept): its length (limit 1,920;
    the chat counted 1,915), ASCII, and whether it equals the text written in the checklist.
(b) Section 4.8: "In each of the five configurations of these two sets [Shuttle, KDD Cup 99], cost-based revival also
    ends with more starved clusters than the same code without revival: 14 to 42 % of k against 0.8 to 16 % (medians
    over five seeds). No prediction was registered for this quantity." From results/2026-11-29_cost_revival_tabular/
    runs.jsonl, arms C_cost and C_none, with the formula of at_scale/cost_revival_tabular_analyse.py (the median over
    the seeds of the starved count, over k), and the seeds of meta.json. Also per seed. The Discussion's sentence
    ("lower test error under cost-based revival coexists with a higher fraction of starved clusters than in the
    no-revival control", Shuttle and KDD): the median test errors of the same arms. Covertype is printed too.
(c) "Data and code": in every tier 3 run on the Jetson and the A100 in replication/, Lloyd's training error is the
    only number outside its tolerance, it is lower than the laptop's, by more than 0.002 %, at most by 0.0045 %; on
    the laptop nothing is outside. Recomputed from each result.json with the rule of at_scale/reproduce_central.py
    (base: the laptop's value, the A100's where the laptop has none; outside if |diff| > tolerance).
(d) Section 6, repeatability: the laptop's five executions of seed 1 of NC without revival in two outcomes,
    0.0002 % apart in training error, 0.07 % on the 5,000 test rows, 6 starved clusters; on the Jetson two executions
    with 12 CPUs agree to nine digits, and the one with 8 CPUs differs from them by 0.053 % in training error and by
    81 starved clusters (printed with either run as the base).
(e) Section 5.4: "the path closes 89 % (83 to 92) of the loss gap to the e-means starting codebook"; "after about
    5,000 moves, the path ends 0.42 % below the e-means starting codebook in training error and 0.21 % on the
    auxiliary rows". From results/2026-11-23_landscape_certificate/runs.jsonl, version lloyd20, with the formulas of
    at_scale/landscape_certificate_paired.py (items 3 and 4); the moves are the pairs summed over the rounds.

Run from the working copy:  .venv/bin/python results/2026-12-05_paper_text_c7a26f20/check_text.py
"""
import json
import pathlib
import re

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]

print("== (a) the abstract in the checklist's form")
snap = json.loads((ROOT / 'verify' / 'paper_tables.json').read_text())
form = snap['abstract'].replace('\\%', '%').replace('--', '-')
print(f"  snapshot of {snap['source_sha256'][:12]}: {len(form)} characters (limit 1,920), ASCII {form.isascii()}")
chk = (ROOT / 'paper_git' / 'ARXIV_CHECKLIST.md').read_text(encoding='utf-8').replace('\r', '')
blocks = re.findall(r'```\n(.*?)\n```', chk, re.S)
same = [b for b in blocks if b.startswith('On embedding benchmarks')]
print(f"  the checklist's text of the abstract: {'found' if same else 'NOT FOUND'}; equal to the snapshot's form: "
      f"{bool(same) and same[0] == form}")

print("\n== (b) Section 4.8 and the Discussion: starved clusters and test error, C_cost against C_none")
folder = ROOT / 'results' / '2026-11-29_cost_revival_tabular'
meta = json.loads((folder / 'meta.json').read_text())
seeds = meta['seeds']
runs = [json.loads(line) for line in open(folder / 'runs.jsonl')]
R = {(r['dataset'], r['k'], r['variant'], r['seed']): r for r in runs}
src = (ROOT / 'at_scale' / 'cost_revival_tabular_analyse.py').read_text()
line = [x.strip() for x in src.splitlines() if "starved'] for r in rs]) / K" in x][0]
print(f"  seeds in meta.json: {seeds}; the analysis script's column: {line[:110]}")
cost_pct, none_pct = [], []
for nm, ks in meta['configs'].items():
    for K in ks:
        st = {a: [R[(nm, K, a, s)]['final']['starved'] for s in seeds] for a in ('C_cost', 'C_none')}
        te = {a: float(np.median([R[(nm, K, a, s)]['test_mse_test'] for s in seeds])) for a in ('C_cost', 'C_none')}
        mc, mn = 100 * np.median(st['C_cost']) / K, 100 * np.median(st['C_none']) / K
        per_seed = all(c > n for c, n in zip(st['C_cost'], st['C_none']))
        print(f"  {nm:<9} k {K:>5}: starved % of k, median over {len(seeds)} seeds: C_cost {mc:6.2f}, C_none {mn:6.2f}"
              f" -> more under C_cost: {mc > mn} (every seed: {per_seed}); median test MSE C_cost {te['C_cost']:.5f}, "
              f"C_none {te['C_none']:.5f} -> lower under C_cost: {te['C_cost'] < te['C_none']}")
        if nm != 'covertype':
            cost_pct.append(mc)
            none_pct.append(mn)
print(f"  Shuttle and KDD: C_cost {min(cost_pct):.2f} to {max(cost_pct):.2f} % (printed 14 to 42), C_none "
      f"{min(none_pct):.2f} to {max(none_pct):.2f} % (printed 0.8 to 16)")
pred = [x.strip() for x in (ROOT / 'at_scale' / 'cost_revival_tabular.py').read_text().splitlines()
        if 'No prediction' in x]
print(f"  at_scale/cost_revival_tabular.py, its registered predictions: {pred}")

print("\n== (c) Data and code: the tolerance comparison of every tier 3 run in replication/")
largest = 0.0
for rp in sorted((ROOT / 'replication').glob('*/tier3_reproduce_central/result.json')):
    r = json.loads(rp.read_text())
    tol, ref, res = r['meta']['tolerances'], r['references'], r['results']
    out = []
    for arm in ('lloyd25', 'L_norev', 'H_norev'):
        for m in ('train', 'paper', 'aux', 'starved'):
            v, lap, a = res[arm][m], ref[arm]['laptop'][m], ref[arm]['a100'][m]
            base = lap if lap is not None else a
            d = v - base if m == 'starved' else 100 * (v / base - 1)
            if abs(d) > tol[arm][m]:
                out.append(f"{arm} {m} {d:+.5f}{'' if m == 'starved' else ' %'} (tol {tol[arm][m]})")
    dl = 100 * (res['lloyd25']['train'] / ref['lloyd25']['laptop']['train'] - 1)
    name = rp.parent.parent.name
    if not name.startswith('laptop'):
        largest = max(largest, -dl)
    print(f"  {name:<36} Lloyd train vs laptop {dl:+.5f} %; outside tolerance: {out or 'none'}; "
          f"stored within_tolerance {r['within_tolerance']}")
print(f"  largest shortfall of Lloyd's training error below the laptop's on the Jetson and the A100: {largest:.5f} %")

print("\n== (d) Section 6, repeatability of NC without revival (L_norev), seed 1")
groups = {}
for rp in sorted((ROOT / 'replication').glob('*/tier3_reproduce_central/result.json')):
    rep = json.loads((rp.parent.parent / 'report.json').read_text())
    groups.setdefault(rep['environment'].get('gpu'), []).append(
        (rp.parent.parent.name, rep['environment'].get('cpu_count'), json.loads(rp.read_text())['results']))
lap = [x for g, xs in groups.items() if 'Laptop' in str(g) for x in xs]
outcomes = sorted({(x[2]['L_norev']['train'], x[2]['L_norev']['paper'], x[2]['L_norev']['starved']) for x in lap})
print(f"  laptop: {len(lap)} executions, {len(outcomes)} outcomes:")
for o in outcomes:
    print(f"    train {o[0]:.9f}, test rows {o[1]:.9f}, starved {o[2]}: "
          f"{[x[0][-17:] for x in lap if x[2]['L_norev']['train'] == o[0]]}")
if len(outcomes) == 2:
    (t1, p1, s1), (t2, p2, s2) = outcomes
    print(f"    apart: train {100 * abs(t2 / t1 - 1):.5f} % (either base {100 * abs(t1 / t2 - 1):.5f} %), test rows "
          f"{100 * abs(p2 / p1 - 1):.4f} % (other base {100 * abs(p1 / p2 - 1):.4f} %), starved {abs(s2 - s1)}")
orin = [x for g, xs in groups.items() if g == 'Orin' for x in xs]
twelve = [x for x in orin if x[1] == 12]
eight = [x for x in orin if x[1] == 8]
arms = ('lloyd25', 'L_norev', 'H_norev')
if len(twelve) == 2:
    a, b = twelve[0][2], twelve[1][2]
    rel = max(abs(a[arm][m] / b[arm][m] - 1) for arm in arms for m in ('train', 'paper', 'aux'))
    exact = all(a[arm][m] == b[arm][m] for arm in arms for m in ('train', 'paper', 'aux', 'starved'))
    print(f"  Orin, 12 CPUs ({twelve[0][0][-17:]}, {twelve[1][0][-17:]}): every loss of the three arms equal: {exact}; "
          f"largest relative difference {rel:.1e}")
for e in eight:
    t8, t12 = e[2]['L_norev']['train'], twelve[0][2]['L_norev']['train']
    print(f"  Orin, 8 CPUs ({e[0][-17:]}): L_norev train {t8:.9f} against {t12:.9f}: "
          f"{100 * (t12 / t8 - 1):+.5f} % with the 8-CPU run as base, {100 * (t8 / t12 - 1):+.5f} % with the 12-CPU runs "
          f"as base; starved {e[2]['L_norev']['starved']} against {twelve[0][2]['L_norev']['starved']} "
          f"({e[2]['L_norev']['starved'] - twelve[0][2]['L_norev']['starved']:+d})")

print("\n== (e) Section 5.4: the certificate's paths (version lloyd20)")
cruns = [json.loads(x) for x in open(ROOT / 'results' / '2026-11-23_landscape_certificate' / 'runs.jsonl')]


def get(arm):
    return {r['seed']: r for r in cruns if r['version'] == 'lloyd20' and r['arm'] == arm}


A, B = get('lloyd25'), get('L_rev')
f = [(A[k]['F0'] - A[k]['F_final']) / (A[k]['F0'] - B[k]['F0']) for k in sorted(A) if k in B]
print(f"  lloyd25 towards the start of L_rev, gap closed: median {np.median(f):.3f} ({min(f):.3f} to {max(f):.3f}), "
      f"seeds {sorted(A)}; printed 89 % (83 to 92)")
print(f"  the start of L_rev is e-means' codebook after 20 Lloyd iterations: fingerprint keys "
      f"{sorted(B[1]['fingerprint'])}")
N = get('L_norev')
es = [100 * (N[k]['end']['train_mse'] / B[k]['start']['train_mse'] - 1) for k in sorted(N)]
sa = [100 * (N[k]['end']['test_mse_aux'] / B[k]['start']['test_mse_aux'] - 1) for k in sorted(N)]
moves = [sum(rd['pairs'] for rd in N[k]['rounds']) for k in sorted(N)]
print(f"  end of L_norev against the start of L_rev: train {np.median(es):+.3f} % ({min(es):+.3f} to {max(es):+.3f}), "
      f"aux {np.median(sa):+.3f} % ({min(sa):+.3f} to {max(sa):+.3f}); printed 0.42 % and 0.21 % below")
print(f"  moves of the L_norev paths (pairs summed over rounds), per seed: {moves}; printed 'about 5,000'")
