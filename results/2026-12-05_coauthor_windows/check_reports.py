"""The second author's runs of 5 Dec 2026 against the kit and the stored reports (written by Claude Code at 21:19 CET,
before it was run; output in check_reports.txt next to this file).

What came back: `pc-mari_2026-12-05T140259Z.zip` in the shared folder's `replication/` (15,946 bytes, SHA-256
13278d4a15689a4203dfeee2a35188d9659897585b8ade379ddc287f1e0b536b), three folders, unpacked unchanged into
`replication/` (file times from the zip; CRLF line ends kept, as in `replication/pc-yourname_2026-12-02T*`).

Fixed before running, with the prediction for each:
1. Every report: label `pc-mari`, Windows 11, one tier per folder, status PASS. Prediction: tiers 0, 1 and 2, all PASS.
2. Tier 0 ran on the snapshot of the text in this kit: `info.snapshot_sha256` equals `source_sha256` of
   `verify/paper_tables.json` (b1e3f9de, in the repository from commit cd1a3c6 on; a7cc384 had 6711f777).
   Prediction: equal; 297 cells, 297 match, abstract 12 of 12.
3. Tier 1 ran the kit's tests: the same names in the same order as the laptop's clean copy of 5 Dec
   (`replication/laptop-clean_2026-12-05T100534Z`); each skipped test names a missing package; the probe's residuals
   equal the stored ones. Prediction: 17 tests, those needing PyTorch skipped (it is not installed), the others PASS,
   the five residuals equal.
4. Tier 2 gives the same numbers as the other tier 2 runs in `replication/`: the three training errors equal as stored
   (float64, to the last bit) and the starved counts equal. Prediction: equal to every other tier 2 run.
5. No private string: the export's FORBIDDEN list (read from `release/make_export.py` without running it), the names of
   the work files, and the forms of a path or account (a drive letter followed by a backslash or slash, `Users`, `home`,
   `@`). Prediction: none found.

Run from the working copy:  python3 results/2026-12-05_coauthor_windows/check_reports.py
"""
import ast
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[2]
REP = ROOT / 'replication'
NEW = sorted(REP.glob('pc-mari_2026-12-05T*'))


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def assigned(name):
    tree = ast.parse((ROOT / 'release' / 'make_export.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


ok = True


def check(cond, text):
    global ok
    ok &= bool(cond)
    print(f"  [{'yes' if cond else 'NO '}] {text}")


print(f"folders: {[p.name for p in NEW]}")
reports = {}
for p in NEW:
    r = load(p / 'report.json')
    reports[p.name] = r
    e = r['environment']
    print(f"{p.name}: files {sorted(f.name for f in p.iterdir())}")
    print(f"  {e['os']}, {e['machine']}, {e['cpu']}, {e['cpu_count']} CPUs, Python {e['python']}, gpu {e['gpu']}, "
          f"packages {e['packages']}")
    print(f"  tiers {list(r['tiers'])}: {[t['status'] for t in r['tiers'].values()]}")
    check(r['label'] == 'pc-mari' and e['os'] == 'Windows 11' and len(r['tiers']) == 1
          and all(t['status'] == 'PASS' for t in r['tiers'].values()), "label pc-mari, Windows 11, one tier, PASS")
tiers = {t: (name, r['tiers'][t]) for name, r in reports.items() for t in r['tiers']}
check(sorted(tiers) == ['0', '1', '2'], f"tiers present: {sorted(tiers)}")

print("\n2. tier 0")
name, t0 = tiers['0']
snap = load(ROOT / 'verify' / 'paper_tables.json')
print(f"  {name}: snapshot {t0['info']}; the kit's: {snap['source']} {snap['source_sha256']}")
check(t0['info']['snapshot_sha256'] == snap['source_sha256'], "the snapshot is the kit's (b1e3f9de)")
n_match = sum(c.get('status') == 'MATCH' for c in t0['cells'])
n_abs = sum(a.get('status') == 'MATCH' for a in t0['abstract'])
print(f"  cells {len(t0['cells'])}, MATCH {n_match}, mismatches {len(t0['mismatches'])}; abstract {n_abs} of "
      f"{len(t0['abstract'])}; derived identical: {[d['identical'] for d in t0['derived']]}")
check(len(t0['cells']) == n_match == 297 and not t0['mismatches'] and n_abs == len(t0['abstract']) == 12
      and all(d['identical'] for d in t0['derived']), "297 of 297 cells, abstract 12 of 12, derived outputs identical")

print("\n3. tier 1")
name, t1 = tiers['1']
ref = load(REP / 'laptop-clean_2026-12-05T100534Z' / 'report.json')['tiers']['1']['tests']
mine = [x['test'] for x in t1['tests']]
check(mine == [x['test'] for x in ref], f"{len(mine)} tests, the same names in the same order as the laptop's of 5 Dec")
for x in t1['tests']:
    if x['status'] != 'PASS':
        print(f"  {x['status']}: {x['test']}: {x['message']}")
skipped = [x for x in t1['tests'] if x['status'] == 'SKIPPED']
check(all(x['status'] in ('PASS', 'SKIPPED') for x in t1['tests'])
      and all('torch' in (x['message'] or '') for x in skipped), f"the others PASS; {len(skipped)} skipped, each for torch")
probe = [x for x in t1['tests'] if x['test'].startswith('probes/test_theory.py')][0]
res = [(r['kind'], r['stored'], r['new']) for r in probe['residuals']]
print(f"  probe residuals (kind, stored, new): {res}; differences {probe['differences']}")
check(all(s == n for _, s, n in res) and not probe['differences'], "the five residuals equal the stored ones")

print("\n4. tier 2")
name, t2 = tiers['2']
new = t2['result']['results']
print(f"  {name}: {t2['configuration']}")
print(f"  {new}")
others = []
for p in sorted(REP.glob('*/report.json')):
    if p.parent in NEW:
        continue
    t = load(p)['tiers'].get('2')
    if t and t.get('result') and t['result'].get('results'):
        others.append((p.parent.name, t['result']['results']))
for o, res2 in others:
    same = all(res2[a]['train_mse'] == new[a]['train_mse'] and res2[a]['starved'] == new[a]['starved'] for a in new)
    check(same, f"equal to {o}")
check(len(others) > 0, f"compared with {len(others)} other tier 2 runs")

print("\n5. private strings")
forbidden = assigned('FORBIDDEN') + list(assigned('WORK_FILES'))
pattern = re.compile(r'[A-Za-z]:(\\\\|\\|/)|\bUsers\b|\bhome\b|@', re.I)
for p in NEW:
    for f in sorted(p.iterdir()):
        t = f.read_text(encoding='utf-8')
        hits = [s for s in forbidden if s.lower() in t.lower()] + [m.group(0) for m in pattern.finditer(t)]
        check(not hits, f"{p.name}/{f.name}: {hits or 'none'}")

print(f"\nall checks: {'yes' if ok else 'NO'}")
