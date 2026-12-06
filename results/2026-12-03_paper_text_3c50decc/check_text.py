"""Step 1 again: the changed passages of main.tex 3c50decc against the tests and
the reports (3 Dec 2026, 13:31 CET, written by Claude Code before it was run; run once, output in check_text.txt; the time
corrected from 13:35 after the commit, 8d783fe at 13:32, showed it wrong).

Checked:
(a) the abstract in the form of paper_git/ARXIV_CHECKLIST.md (\\% -> %, -- -> -, $...$ kept): at most 1,920 characters;
(b) the numbers that \\ref prints in the sentence on tier 1: Section of sec:mechanism, Lemma of lem:di, Section of
    sec:certificate, read from the order of \\section, \\subsection and the lemma counter (shared with proposition);
(c) tests/test_two_implementations.py: what its docstring says of a pass mark, and whether the reports with a GPU
    print both implementations' results;
(d) the Jetson: why the first two attempts stopped (their stderr), the order of tier 1's checks in the first complete
    run (054332Z) and which failed;
(e) every report in replication/ with a failed tier, and whether git tracks it (so that the export carries it);
(f) the two Jetson runs of NC without revival, relative to the earlier run.

Run from the working copy:  .venv/bin/python results/2026-12-03_paper_text_3c50decc/check_text.py
"""
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[2]
REP = ROOT / 'replication'
tex = (ROOT / 'paper_git' / 'main.tex').read_text()

print("== (a) the abstract in the checklist's form")
snap = json.loads((ROOT / 'verify' / 'paper_tables.json').read_text())
form = snap['abstract'].replace('\\%', '%').replace('--', '-')
print(f"  snapshot of {snap['source_sha256'][:12]}: {len(form)} characters (limit 1,920), ASCII {form.isascii()}")

print("\n== (b) section and lemma numbers")
sec = sub = lem = 0
appendix = False
labels = {}
for m in re.finditer(r'\\(section\*?|subsection\*?|appendix|begin\{lemma\}|begin\{proposition\})(\{[^}]*\})?|'
                     r'\\label\{([^}]*)\}', tex):
    kind, lab = m.group(1), m.group(3)
    if lab:
        labels[lab] = (sec, sub, lem)
    elif kind == 'section':
        sec, sub = sec + 1, 0
    elif kind == 'subsection':
        sub += 1
    elif kind in ('begin{lemma}', 'begin{proposition}'):
        lem += 1
    elif kind == 'appendix':
        appendix = True
for lab in ('sec:mechanism', 'lem:di', 'sec:certificate'):
    s, ss, l = labels[lab]
    print(f"  {lab}: section {s}" + (f".{ss}" if lab.startswith('sec:') and ss else '') +
          (f", lemma counter {l}" if lab.startswith('lem:') else ''))

print("\n== (c) tests/test_two_implementations.py")
doc = (ROOT / 'tests' / 'test_two_implementations.py').read_text().split('"""')[1]
for s in re.split(r'(?<=\.)\s+', ' '.join(doc.split())):
    if 'pass mark' in s or 'only requires' in s or 'skipped' in s:
        print(f"  docstring: {s}")
for d in sorted(REP.iterdir()):
    r = json.loads((d / 'report.json').read_text()) if (d / 'report.json').exists() else None
    if not r or '1' not in r['tiers']:
        continue
    for t in r['tiers']['1'].get('tests', []):
        if 'two_implementations' in t['test']:
            out = (t.get('output') or t.get('message') or '').replace('\n', ' | ')
            print(f"  {d.name}: {t['status']}: {out[:260]}")

print("\n== (d) the Jetson's first attempts and first complete run")
for name in ('jetson-agx-orin_2026-12-03T053831Z', 'jetson-agx-orin_2026-12-03T053953Z'):
    r = json.loads((REP / name / 'report.json').read_text())
    for run in r['tiers']['3']['runs']:
        print(f"  {name}: exit {run.get('exit')}, report {bool(run.get('report'))}, "
              f"stderr: {(run.get('stderr_tail') or '').strip()[-200:]!r}")
r = json.loads((REP / 'jetson-agx-orin_2026-12-03T054332Z' / 'report.json').read_text())
tests = r['tiers']['1']['tests']
for i, t in enumerate(tests, 1):
    print(f"  054332Z tier 1, check {i} of {len(tests)}: {t['status']:5} {t['test']}")

print("\n== (e) reports with a failed tier, and whether git tracks them")
tracked = set(subprocess.run(['git', 'ls-files', 'replication'], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split())
for d in sorted(REP.iterdir()):
    rj = d / 'report.json'
    if not rj.exists():
        print(f"  {d.name}: no report (an empty folder: a run stopped before writing); tracked: no files")
        continue
    r = json.loads(rj.read_text())
    failed = [t for t, v in r['tiers'].items() if v['status'] != 'PASS']
    if failed:
        print(f"  {d.name}: tiers failed {failed}; report.txt and report.json tracked: "
              f"{f'replication/{d.name}/report.txt' in tracked and f'replication/{d.name}/report.json' in tracked}")

print("\n== (f) NC without revival on the Jetson, seed 1")
a = json.loads((REP / 'jetson-agx-orin_2026-12-03T054332Z' / 'tier3_reproduce_central' / 'result.json').read_text())
b = json.loads((REP / 'jetson-agx-orin_2026-12-03T095821Z' / 'tier3_reproduce_central' / 'result.json').read_text())
ra, rb = (x['results'] if 'results' in x else x for x in (a, b))
ta, tb = ra['L_norev']['train'], rb['L_norev']['train']
print(f"  earlier run {ta!r}, later run {tb!r}: later relative to earlier {100 * (tb / ta - 1):+.5f} % "
      f"(rounds to {abs(100 * (tb / ta - 1)):.3f} %); starved {ra['L_norev']['starved']} and {rb['L_norev']['starved']}")
m = re.search(r'differ by ([0-9.]+)\\,\\% in training error', tex)
print(f"  main.tex prints: {m.group(1) if m else 'phrase not found'} %")
