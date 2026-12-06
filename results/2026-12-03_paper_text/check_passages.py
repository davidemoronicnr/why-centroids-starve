"""The numbers and facts of the new passages of main.tex against
the reports in replication/ (3 Dec 2026, written by Claude Code before it was run; run once, output in
check_passages.txt next to this file).

Passages (paper_git 4d92a21, main.tex SHA-256 143b86c2...): "Data and code", second and third paragraphs; the last
limitation of Section 6; the last sentence of the limitation on repeatability.

Read for every folder of replication/: the tiers run and their status; tier 2's three training errors; tier 3's exit,
claims C1-C4 and the values behind them (from tier3_reproduce_central/result.json where it exists); the machine.
Computed: the difference of the two Jetson runs of NC without revival, relative to each run in turn, and the
convention of at_scale/repeat_compare.py for the 0.013 % of the same limitation.

Run from the working copy:  .venv/bin/python results/2026-12-03_paper_text/check_passages.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
REP = ROOT / 'replication'
K = 16384


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


print("== every report in replication/")
gpu_runs = []
tier2 = {}
for d in sorted(REP.iterdir()):
    r = load(d / 'report.json')
    if r is None:
        print(f"{d.name}: no report.json ({len(list(d.iterdir()))} files)")
        continue
    env = r['environment']
    tiers = r['tiers']
    print(f"{d.name}: machine {env.get('machine')}, cpu {env.get('cpu')!r}, gpu {env.get('gpu')!r}, "
          f"python {env.get('python')}, numpy {env['packages'].get('numpy')}, torch {env['packages'].get('torch')}")
    print("   tiers: " + ", ".join(f"{t} {v['status']}" for t, v in sorted(tiers.items())))
    for t, v in sorted(tiers.items()):
        if v['status'] != 'PASS':
            print(f"   tier {t} reason: {v.get('reason')}")
    if '2' in tiers and tiers['2'].get('result'):
        res = tiers['2']['result']['results']
        vals = tuple(f"{res[a]['train_mse']:.6f}" for a in ('lloyd25', 'L_norev', 'H_norev'))
        tier2[d.name] = vals
        print(f"   tier 2 train (6 decimals): {vals}; claims {list(tiers['2']['result']['claims'].values())}")
    if '3' in tiers:
        for run in tiers['3'].get('runs', []):
            rj = load(d / 'tier3_reproduce_central' / 'result.json')
            line = f"   tier 3 run: exit {run.get('exit')}, claims {run.get('claims')}"
            if rj is not None:
                res = rj['results'] if 'results' in rj else rj
                try:
                    lt, nt, ht = (res[a]['train'] for a in ('lloyd25', 'L_norev', 'H_norev'))
                    ns, hs = res['L_norev']['starved'], res['H_norev']['starved']
                    line += (f"; NC starved {ns} ({100 * ns / K:.4f} %), HK starved {hs}, HK vs Lloyd "
                             f"{100 * (ht / lt - 1):+.4f} %, NC vs Lloyd {100 * (nt / lt - 1):+.4f} %; "
                             f"train Lloyd {lt:.9f}, NC {nt:.9f}, HK {ht:.9f}")
                except (KeyError, TypeError) as e:
                    line += f"; result.json keys {list(res)[:8]} ({e})"
            print(line)
            gpu_runs.append((d.name, run.get('exit'), run.get('claims')))

print("\n== tier 2: the same three training errors to six decimals?")
for k, v in tier2.items():
    print(f"  {k}: {v}")
print("  distinct triples:", sorted(set(tier2.values())))

print("\n== tier 3: every run, claims")
for name, ex, cl in gpu_runs:
    held = None if not cl else all(cl.values())
    print(f"  {name}: exit {ex}, all four claims held: {held}")

print("\n== the two Jetson runs of NC without revival (seed 1)")
a = load(REP / 'jetson-agx-orin_2026-12-03T054332Z' / 'tier3_reproduce_central' / 'result.json')
b = load(REP / 'jetson-agx-orin_2026-12-03T095821Z' / 'tier3_reproduce_central' / 'result.json')
ra = a['results'] if 'results' in a else a
rb = b['results'] if 'results' in b else b
ta, tb = ra['L_norev']['train'], rb['L_norev']['train']
sa, sb = ra['L_norev']['starved'], rb['L_norev']['starved']
print(f"  train: first {ta!r}, second {tb!r}")
print(f"  (first - second) / second = {100 * (ta - tb) / tb:.5f} %;  (first - second) / first = {100 * (ta - tb) / ta:.5f} %;"
      f"  over the mean = {200 * (ta - tb) / (ta + tb):.5f} %")
print(f"  starved: first {sa}, second {sb}, difference {sa - sb}")

print("\n== the convention of at_scale/repeat_compare.py (the 0.013 % of the same limitation)")
src = (ROOT / 'at_scale' / 'repeat_compare.py').read_text().splitlines()
for i, l in enumerate(src, 1):
    if ('/' in l and ('100' in l or 'pct' in l.lower())) or 'def rel' in l or 'def pct' in l:
        print(f"  {i}: {l.strip()}")
