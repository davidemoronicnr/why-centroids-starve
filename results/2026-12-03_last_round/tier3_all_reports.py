"""Every tier 3 report in replication/ (3 Dec 2026, 14:06 CET, written by Claude Code before it was run; run once,
output in tier3_all_reports.txt next to this file).

Step 4 of the work order: "Data and code" says that C1-C4 held in every GPU run; confirm it for
every tier 3 report, old and new. For each folder with a tier 3 run: its exit, and claims C1-C4 recomputed from
tier3_reproduce_central/result.json with the thresholds of at_scale/reproduce_central.py (a run without a result is
listed with its exit and its error).

Then the repeated runs of seed 1 on each machine, at full precision, each relative to that machine's earliest run:
train, the paper's test rows, the auxiliary rows, starved, for the three arms, with the CPU count each report
records. Prediction (written before the run): runs on one machine with the same CPU count agree far more closely
than the 0.053 % of the two morning runs on the Orin, which had 8 and 12 CPUs online; if the Orin's runs at 12 CPUs
agree exactly, the difference of the paper's sentence goes with the CPU configuration, not with repeats as such.

Run from the working copy:  .venv/bin/python results/2026-12-03_last_round/tier3_all_reports.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
REP = ROOT / 'replication'
K = 16384
ARMS = ('lloyd25', 'L_norev', 'H_norev')
MEASURES = ('train', 'paper', 'aux', 'starved')

runs = []
print("== every tier 3 run, claims C1-C4 recomputed from result.json")
for d in sorted(REP.iterdir()):
    rj = d / 'report.json'
    if not rj.exists():
        continue
    rep = json.loads(rj.read_text())
    if '3' not in rep['tiers']:
        continue
    env = rep['environment']
    for run in rep['tiers']['3'].get('runs', []):
        res_p = d / 'tier3_reproduce_central' / 'result.json'
        if not res_p.exists():
            print(f"  {d.name}: exit {run.get('exit')}, no result (error: {(run.get('stderr_tail') or '').strip()[-80:]!r})")
            continue
        r = json.loads(res_p.read_text())
        r = r['results'] if 'results' in r else r
        lt, nt, ht = (r[a]['train'] for a in ARMS)
        c = {'C1': 100 * r['L_norev']['starved'] / K >= 25, 'C2': 100 * r['H_norev']['starved'] / K < 0.1,
             'C3': 100 * (ht / lt - 1) <= -0.6, 'C4': 100 * (nt / lt - 1) >= 2}
        print(f"  {d.name}: exit {run.get('exit')}; C1 {c['C1']} ({100 * r['L_norev']['starved'] / K:.4f} %), "
              f"C2 {c['C2']} ({r['H_norev']['starved']}), C3 {c['C3']} ({100 * (ht / lt - 1):+.4f} %), "
              f"C4 {c['C4']} ({100 * (nt / lt - 1):+.4f} %)")
        runs.append(dict(name=d.name, gpu=env.get('gpu'), cpus=env.get('cpu_count'), torch=env['packages'].get('torch'),
                         res=r, all=all(c.values())))
print(f"  {len(runs)} runs with a result; all four claims hold in {sum(x['all'] for x in runs)}")

print("\n== repeated runs on each machine, relative to its earliest run")
for gpu in sorted({x['gpu'] for x in runs}):
    group = [x for x in runs if x['gpu'] == gpu]
    base = group[0]
    print(f"\n  {gpu}: {len(group)} runs; earliest {base['name']} ({base['cpus']} CPUs, torch {base['torch']})")
    for x in group:
        cells = []
        for a in ARMS:
            for m in MEASURES:
                v, b = x['res'][a][m], base['res'][a][m]
                cells.append(f"{a} {m} {v:+d}" if m == 'starved' and x is base else
                             f"{a} {m} {v - b:+d}" if m == 'starved' else
                             f"{a} {m} {v:.9f}" if x is base else f"{a} {m} {100 * (v / b - 1):+.5f} %")
        print(f"    {x['name']} ({x['cpus']} CPUs):")
        for a_i in range(3):
            print("      " + "; ".join(cells[4 * a_i:4 * a_i + 4]))
