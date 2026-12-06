"""Write PREDICTIONS.md: the index of registered predictions (29 Nov 2026).

For every results folder with an analysis file, the lines in which the registered analysis states an outcome are
copied verbatim: those containing HOLDS or FAILS, and the decision rules ("DRn ... -> ...", "Decision ..."). Each line
is marked held or failed. The script is named from the folder's meta.json, and the findings section that cites the
folder is found by scanning the headings of the findings files. Checks whose outcome is stored as JSON only are listed
by hand at the end, with their file. Toy probes are marked as such (rule 7: not evidence about real embeddings).

Run:  python verify/predictions_index.py OUT.md    (from the repository root)
"""
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUTCOME = re.compile(r'HOLDS|FAILS|^\s*(DR\d+[a-z]?|Decision|T1|T2|S\d|K\d|E\d)\b.*->|^Decision')

MANUAL = [
    ('at_scale/library_head_check.py', 'results/2026-11-24_library_state/head_check.json',
     'H1-H4: the pinned NumpyEmeans fails on faiss 1.16.0; the torch classes run with cost-based revival by default; '
     'the release resolves to 0.1', 'held (all four)', 'FINDINGS_preprint_checks_2026-11-24.md, section 1.2'),
    ('at_scale/cost_revival_percheck_check.py', 'results/2026-11-29_cost_revival_percheck_check/result.json',
     'the public loop is not bit-identical to train() (closing handover)', 'held (not bit-identical; same 2,121 moves)',
     'FINDINGS_last_data_2026-11-29.md, section 3'),
    ('at_scale/kish_refactor_check.py', 'results/2026-11-29_kish_refactor_check/result.json',
     'the refactored gpu_driver gives the stored H_norev within 0.0013 %', 'FAILED (paper rows -0.0016 %, aux +0.0013 %); '
     'old and new drivers are bit-identical in deterministic mode (results/2026-11-29_kish_refactor_diagnosis)',
     'FINDINGS_release_kit_2026-11-29.md'),
    ('at_scale/landscape_certificate_fixed_point.py', 'results/2026-11-24_lcert_fixed_point/summary.txt',
     "Hartigan 25's +20 codebooks are fixed points (strict local minima)", 'held',
     'FINDINGS_landscape_certificate_2026-11-23.md, section 4.4'),
    ('at_scale/cost_revival_tabular_waiver.py', 'results/2026-11-29_cost_revival_tabular/reading_clause2_waived.txt',
     'T2 of block 2, read with the cross-path check of the gate waived by Davide after the run (the registered '
     'decision is "not readable")', 'FAILED on Covertype 256, 1,024, 4,096; held on Shuttle and KDD: "Also hurts"',
     'FINDINGS_last_data_2026-11-29.md, section 4.1'),
    ('at_scale/two_implementations.py', 'results/2026-11-29_two_implementations/result.json',
     'no pass mark (the number is the result)', 'train MSE -0.0086 %, starved 0 and 0', 'FINDINGS_release_kit_2026-11-29.md'),
]


def findings_index():
    """{folder name: [(findings file, heading)]} from the headings of FINDINGS_*.md."""
    idx = {}
    for f in sorted(ROOT.glob('FINDINGS_*.md')):
        head = '(top)'
        for line in f.read_text().splitlines():
            if line.startswith('#'):
                head = line.lstrip('#').strip()
            for m in re.finditer(r'results/(\d{4}-\d\d-\d\d_[A-Za-z0-9_.-]+)', line):
                key = m.group(1).rstrip('/.')
                lst = idx.setdefault(key, [])
                if (f.name, head) not in lst:
                    lst.append((f.name, head))
    return idx


def script_of(folder):
    for m in sorted(folder.glob('meta*.json')):
        try:
            s = json.loads(m.read_text()).get('script')
            if s:
                return s
        except (ValueError, OSError):
            pass
    return None


def main(out):
    idx = findings_index()
    lines = ['# Registered predictions and their outcomes', '',
             '*Generated on 29 Nov 2026 by `verify/predictions_index.py` from the stored analysis files. Every line in '
             'quotes is copied verbatim from the analysis that read the registered prediction; the prediction itself '
             'is in the docstring of the script named, written before the run (rule 1). Failed predictions are kept.*',
             '', '| folder | script | outcome line (verbatim) | held / failed | findings |', '|---|---|---|---|---|']
    n_held = n_failed = 0
    files = sorted(ROOT.glob('results/*/analysis*.txt')) + sorted(ROOT.glob('probes/*_analysis.txt'))
    for f in files:
        rows = [l.strip() for l in f.read_text().splitlines() if OUTCOME.search(l)]
        if not rows:
            continue
        folder = f.parent
        name = folder.name if folder.name != 'probes' else f.name
        script = script_of(folder) if folder.name != 'probes' else f"probes/{f.name.replace('_analysis.txt', '.py')} (toy)"
        fnd = '; '.join(f"{a}, {b}" for a, b in idx.get(folder.name, [])[:2]) or '-'
        for r in rows:
            if 'applies: False' in r:
                status = 'not applicable'
            else:
                failed = 'FAILS' in r or 'FAIL' in r.split('->')[-1]
                n_failed += failed
                n_held += not failed
                status = '**failed**' if failed else 'held'
            r = r.replace('|', '/')
            lines.append(f"| `{name}` | {script or '-'} | \"{r}\" | {status} | {fnd} |")
    lines += ['', '## Checks whose outcome is stored as JSON', '',
              '| script | stored outcome | prediction | outcome | findings |', '|---|---|---|---|---|']
    for s, f, p, o, fnd in MANUAL:
        lines.append(f"| {s} | `{f}` | {p} | {o} | {fnd} |")
    lines += ['', f"Outcome lines: {n_held} held, {n_failed} failed (a decision line that names an outcome without "
                  "HOLDS or FAILS counts as held; a line with several predictions counts as failed if one of them "
                  "failed; \"applies: False\" marks a prediction that did not apply and is not counted)."]
    pathlib.Path(out).write_text('\n'.join(lines) + '\n')
    print(f"{out}: {n_held} held, {n_failed} failed, {len(MANUAL)} JSON checks")


if __name__ == '__main__':
    main(sys.argv[1])
