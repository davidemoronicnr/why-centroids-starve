"""The four places of main.tex d3bce14c that changed against c7a26f20, each against its source (5 Dec 2026, 09:42 CET,
written by Claude Code before it was run; run once, output in check_places.txt next to this file).

The text is read from paper_git with git --no-optional-locks (commit 50e483f, nothing written there). The places are
section 8 of the note of 5 Dec:
(1) Section 1, l. 119-120: "For the standard algorithm, both versions describe the event, a cluster that stops
    receiving points, without proposing a cause." Source: both PDFs in bibliography/pdf/, as text extracted by
    results/2026-12-05_paper_text_c7a26f20/pdftext.py. Printed: every passage of either version on a cluster that dies,
    stops receiving points, collapses or is absorbed, so that a reader can see which propose a mechanism and of what.
(2) Section 2.2, l. 351-353: "For this variant run without its cap on cluster size, the authors note that an early
    batch can send many points to one cluster, which then absorbs its neighbours." Source: Appendix B.6 of the second
    version (page 30) and, for what the cap is, Appendix B.2 and Algorithm 2.
(3) Section 6, l. 1896-1897: "A third, in the 30 W power mode with 8 cores online, ended 0.05 % higher in training
    error and with 81 more starved clusters." Source: the three tier 3 runs on the Jetson in replication/ (NC without
    revival, L_norev, seed 1), with the CPU count of each report.json.
(4) Data and code, l. 2044: Lloyd's training error on the Jetson and the A100 "lower than the laptop's by more than the
    0.002 % allowed, at most by 0.0045 %". Source: every tier 3 result.json in replication/, with the rule of
    at_scale/reproduce_central.py (base: the laptop's value, the A100's where the laptop has none; outside if
    |diff| > tolerance).
Also: the abstract in the form of paper_git/ARXIV_CHECKLIST.md (\\% -> %, -- -> -), from the snapshot.

Run from the working copy:  .venv/bin/python results/2026-12-05_paper_text_d3bce14c/check_places.py
"""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
COMMIT = '50e483f'

tex = subprocess.run(['git', '--no-optional-locks', '-C', str(ROOT / 'paper_git'), 'show', f'{COMMIT}:main.tex'],
                     capture_output=True, check=True).stdout
print(f"main.tex at paper_git {COMMIT}: SHA-256 {hashlib.sha256(tex).hexdigest()}, {len(tex):,} bytes, "
      f"{tex.count(b'\n'):,} lines")
lines = tex.decode('utf-8').split('\n')


def show(a, b):
    for i in range(a, b + 1):
        print(f"    {i:>4}: {lines[i - 1]}")


snap = json.loads((ROOT / 'verify' / 'paper_tables.json').read_text())
form = snap['abstract'].replace('\\%', '%').replace('--', '-')
print(f"\n== the abstract: snapshot of {snap['source_sha256'][:12]}, {len(form)} characters in the checklist's form "
      f"(limit 1,920), ASCII {form.isascii()}")


def pdf_text(name):
    out = subprocess.run([sys.executable, str(ROOT / 'results' / '2026-12-05_paper_text_c7a26f20' / 'pdftext.py'),
                          str(ROOT / 'bibliography' / 'pdf' / name)], capture_output=True, check=True, text=True).stdout
    streams = re.split(r'\n=== stream \d+\n', out)[1:]
    return [re.sub(r'\s+', ' ', s) for s in streams]


PDFS = {'first version': 'bessa2026emeans.pdf', 'second version': '2611.09501v2.pdf'}
TEXT = {}
for v, name in PDFS.items():
    data = (ROOT / 'bibliography' / 'pdf' / name).read_bytes()
    TEXT[v] = pdf_text(name)
    print(f"  {v}: {name}, SHA-256 {hashlib.sha256(data).hexdigest()[:12]}, {len(TEXT[v])} text streams")

print("\n== (1) Section 1: for the standard algorithm, no cause proposed")
show(119, 120)
PAT = r'stop(?:s|ped)? receiving|sometimes happens|\bdie\b|\bdies\b|\bdied\b|collapse|absorbs?'
for v, streams in TEXT.items():
    print(f"  {v}:")
    for i, s in enumerate(streams):
        for m in re.finditer(PAT, s, re.I):
            print(f"    stream {i:>3} [{m.group(0)}]: ...{s[max(0, m.start() - 170):m.end() + 130]}...")

print("\n== (2) Section 2.2: the balanced variant without its cap")
show(349, 354)
for i, s in enumerate(TEXT['second version']):
    for key in ('Capacity cap. Without the cap', 'a capacity cap keeps', '. capacity cap'):
        j = s.find(key)
        if j >= 0:
            # the number of the page, printed alone at the end of the stream's text in this layout
            tail = s.strip()[-6:]
            print(f"    second version, stream {i} (ends with {tail!r}) [{key}]: ...{s[max(0, j - 120):j + 300]}...")

print("\n== (3) Section 6: the run on the Jetson with 8 CPUs against those with 12")
show(1893, 1898)
runs = []
for rp in sorted((ROOT / 'replication').glob('jetson-*/tier3_reproduce_central/result.json')):
    rep = json.loads((rp.parent.parent / 'report.json').read_text())
    r = json.loads(rp.read_text())['results']['L_norev']
    runs.append((rp.parent.parent.name, rep['environment'].get('cpu_count'), r['train'], r['starved']))
    print(f"    {rp.parent.parent.name}: cpu_count {runs[-1][1]}, L_norev train {r['train']:.9f}, starved {r['starved']}")
eight = [x for x in runs if x[1] == 8]
twelve = [x for x in runs if x[1] == 12]
print(f"    runs with 12 CPUs: {len(twelve)}; with 8: {len(eight)}")
if twelve:
    print(f"    the 12-CPU runs agree to nine significant digits: "
          f"{len({f'{x[2]:.9g}' for x in twelve}) == 1 and len({x[3] for x in twelve}) == 1}")
for e in eight:
    t = twelve[0]
    print(f"    8 CPUs against 12: train {e[2]:.9f} against {t[2]:.9f}: higher {e[2] > t[2]}, "
          f"{100 * (e[2] / t[2] - 1):+.5f} % of the 12-CPU value, {100 * (1 - t[2] / e[2]):+.5f} % of the 8-CPU value "
          f"(printed 0.05 % higher); starved {e[3]} against {t[3]}: {e[3] - t[3]:+d} (printed 81 more)")

print("\n== (4) Data and code: the tolerance line of every tier 3 run in replication/")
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
    name = rp.parent.parent.name
    dl = 100 * (res['lloyd25']['train'] / ref['lloyd25']['laptop']['train'] - 1)
    if not name.startswith('laptop'):
        largest = max(largest, -dl)
    print(f"    {name:<36} Lloyd train vs laptop {dl:+.5f} %; outside tolerance: {out or 'none'}")
print(f"    largest amount by which Lloyd's training error is below the laptop's, Jetson and A100: {largest:.5f} % "
      f"(printed: more than 0.002, at most 0.0045)")
