"""Addendum to check_text.py, part (d) (5 Dec 2026, written by Claude Code after check_text.py was run; run once,
output in check_text_d.txt). check_text.py grouped the laptop's executions by exact float equality and printed five
"outcomes": the values of one group agree to nine digits but not bit for bit. Here the five executions of seed 1 of NC
without revival are grouped by their values rounded to nine significant digits, and the largest relative difference
inside each group and between the groups is printed, for the three losses and the starved count.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
runs = []
for rp in sorted((ROOT / 'replication').glob('laptop-clean_*/tier3_reproduce_central/result.json')):
    runs.append((rp.parent.parent.name, json.loads(rp.read_text())['results']['L_norev']))
key = lambda r: (float(f"{r['train']:.9g}"), float(f"{r['paper']:.9g}"), r['starved'])
groups = {}
for name, r in runs:
    groups.setdefault(key(r), []).append((name, r))
print(f"laptop, NC without revival, seed 1: {len(runs)} executions, {len(groups)} groups at nine significant digits")
for k, g in groups.items():
    within = max((abs(a[1][m] / b[1][m] - 1) for a in g for b in g for m in ('train', 'paper', 'aux')), default=0)
    print(f"  train {k[0]}, test rows {k[1]}, starved {k[2]}: {[n for n, _ in g]}; largest relative difference "
          f"inside the group {within:.1e}")
(g1, g2) = list(groups.values())[:2]
a, b = g1[0][1], g2[0][1]
print(f"  between the groups: train {100 * abs(a['train'] / b['train'] - 1):.5f} %, test rows "
      f"{100 * abs(a['paper'] / b['paper'] - 1):.4f} %, aux {100 * abs(a['aux'] / b['aux'] - 1):.4f} %, starved "
      f"{abs(a['starved'] - b['starved'])}")
