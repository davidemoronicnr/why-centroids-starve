"""Section 6 of main.tex b1e3f9de against replication/ (5 Dec 2026, written by Claude Code before it was run; output in
check_repeatability.txt next to this file).

The sentence: "On the laptop, repeated executions of seed 1 of NC without revival ended in one of two outcomes,
0.0002 % apart in training error, 0.07 % apart on the 5,000 test rows and 6 starved clusters apart." Its row of
paper_git/SOURCES.md (changed on 5 Dec) gives the two outcomes (0.371397414, 0.396793581, 4,630 and 0.371396724,
0.396512906, 4,636), the distances (0.00019 %, 0.0708 %, 6; 0.028 % on the auxiliary rows) and names the sixth
execution, replication/laptop-clean_2026-12-05T100534Z, as in the second outcome.

Every tier 3 result of the laptop in replication/ (label laptop-clean), arm L_norev: grouped by train, test rows,
auxiliary rows and starved count at nine significant digits; the distances between the groups, with either as base.

Run from the working copy:  .venv/bin/python results/2026-12-05_paper_text_b1e3f9de/check_repeatability.py
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
runs = []
for rp in sorted((ROOT / 'replication').glob('laptop-clean_*/tier3_reproduce_central/result.json')):
    r = json.loads(rp.read_text())['results']['L_norev']
    runs.append((rp.parent.parent.name, r['train'], r['paper'], r['aux'], r['starved']))
print(f"laptop executions of seed 1 of NC without revival in replication/: {len(runs)}")
groups = {}
for name, *v in runs:
    key = (f'{v[0]:.9g}', f'{v[1]:.9g}', f'{v[2]:.9g}', v[3])
    groups.setdefault(key, []).append(name)
print(f"outcomes at nine significant digits: {len(groups)}")
for k, names in groups.items():
    print(f"  train {k[0]}, test rows {k[1]}, aux {k[2]}, starved {k[3]}: {len(names)} runs {names}")
if len(groups) == 2:
    (a, _), (b, _) = groups.items()
    for i, m in ((0, 'train'), (1, 'test rows'), (2, 'aux')):
        x, y = float(a[i]), float(b[i])
        print(f"  apart, {m}: {100 * abs(x / y - 1):.5f} % ({100 * abs(y / x - 1):.5f} % with the other base)")
    print(f"  apart, starved: {abs(a[3] - b[3])}")
new = [k for k, names in groups.items() if 'laptop-clean_2026-12-05T100534Z' in names]
print(f"the run of 5 Dec is in the outcome with {len(groups[new[0]])} runs: {new[0]}")
