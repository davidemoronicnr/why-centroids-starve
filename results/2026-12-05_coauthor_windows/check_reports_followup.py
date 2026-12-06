"""The two NO of check_reports.txt, looked at (written by Claude Code at 21:19 CET, after check_reports.py had run and
printed them; output in check_reports_followup.txt next to this file). check_reports.py and its output are kept as run.

(a) Check 2 counted the abstract checks with status MATCH: 11 of 12. The twelfth is the phrase quoted from the e-means
    paper, held to the presence check since 5 Dec ("NOT CHECKED" in the report; `verify/recompute.py`). The criterion
    was mine and too narrow; what tier 0 counts as fine is printed here, with the laptop's tier 0 on the same snapshot.
(b) Check 4 asked the three training errors to be equal to the last bit to every other tier 2 run in `replication/`.
    The Orin's three runs are not. Printed here: for every run, its architecture and the relative difference of each
    training error from the new run.

Run from the working copy:  python3 results/2026-12-05_coauthor_windows/check_reports_followup.py
"""
import collections
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
REP = ROOT / 'replication'


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


print("(a) abstract of tier 0, by status")
new0 = load(REP / 'pc-mari_2026-12-05T140259Z' / 'report.json')['tiers']['0']['abstract']
lap0 = load(ROOT / 'results' / '2026-12-05_paper_text_b1e3f9de' / 'tier0_result.json')['abstract']
print(f"  pc-mari: {dict(collections.Counter(a['status'] for a in new0))}")
print(f"  laptop, same snapshot: {dict(collections.Counter(a['status'] for a in lap0))}")
for a in new0:
    if a['status'] != 'MATCH':
        print(f"  {a['status']}: '{a['phrase']}' ({a['source']})")
txt = (REP / 'pc-mari_2026-12-05T140259Z' / 'report.txt').read_text(encoding='utf-8')
print(f"  the report's line: {[l.strip() for l in txt.splitlines() if 'abstract' in l][0]}")

print("\n(b) tier 2, relative difference of each training error from pc-mari_2026-12-05T201000Z")
new = load(REP / 'pc-mari_2026-12-05T201000Z' / 'report.json')['tiers']['2']['result']['results']
for p in sorted(REP.glob('*/report.json')):
    r = load(p)
    t = r['tiers'].get('2')
    if not (t and t.get('result') and t['result'].get('results')) or p.parent.name.startswith('pc-mari'):
        continue
    res = t['result']['results']
    d = {a: res[a]['train_mse'] / new[a]['train_mse'] - 1 for a in new}
    six = all(f"{res[a]['train_mse']:.6f}" == f"{new[a]['train_mse']:.6f}" and res[a]['starved'] == new[a]['starved']
              for a in new)
    print(f"  {p.parent.name:34s} {r['environment']['machine']:8s} "
          + ', '.join(f"{a} {v:+.1e}" for a, v in d.items()) + f"; six decimals and starved equal: {six}")
