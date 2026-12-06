"""The comparison of probes/test_theory.py's output with its stored copy (verify/probe_compare.py; 3 Dec 2026).

Pass:
- the stored output passes against itself, with its 18 lines and 5 residuals (3 F(saddle), 2 Lloyd(minimum));
- the outputs stored in results/2026-12-03_jetson/ pass: the Jetson AGX Orin, the laptop as is, and the laptop with
  NumPy's wide kernels and OpenBLAS's wide core disabled;
- copies of the stored output with one thing altered fail, each at the altered line: a bar in its third decimal, a
  count, a boolean, a value of the Monte Carlo table, its percentage, a residual above its bound, a residual that is
  not a number, a missing line;
- copies with only the masked time changed, or a residual changed within its bound, pass.
The altered copies keep the comparison from becoming empty: if a later change made it ignore a token, a test here fails.
"""
from _helpers import ROOT

import sys
sys.path.insert(0, str(ROOT / 'verify'))
import probe_compare as pc                                                    # noqa: E402

STORED = (ROOT / 'probes' / 'test_theory.txt').read_text()
OTHER_MACHINES = ['test_theory_orin.txt', 'test_theory_laptop.txt', 'test_theory_laptop_narrow.txt']

# (what, line from 1, old, new); each old must occur exactly once on its line
MUST_FAIL = [
    ('a bar changed in its third decimal', 2, '8.185', '8.186'),
    ('a count of dichotomies changed', 6, '9920 dichotomies', '9921 dichotomies'),
    ('a count of macroscopic bars changed', 1, '1 macroscopic bars', '2 macroscopic bars'),
    ('a boolean changed', 1, 'True', 'False'),
    ('a value of the Monte Carlo table changed', 9, '0.989', '0.990'),
    ('the percentage of the Monte Carlo table changed', 18, '2.8%', '2.9%'),
    ('an F(saddle) residual above its bound', 5, '1.7e-09', '2.0e-07'),
    ('a Lloyd(minimum) residual above its bound', 6, '6.0e-16', '2.0e-13'),
    ('a residual that is not a number', 1, '4.3e-11', 'nan'),
]
MUST_PASS = [
    ('the wall-clock time changed', 6, '0.2s;', '7.9s;'),
    ('an F(saddle) residual changed within its bound', 5, '1.7e-09', '9.9e-08'),
    ('a Lloyd(minimum) residual changed within its bound', 5, '1.3e-15', '9.9e-14'),
]


def _alter(line, old, new):
    lines = STORED.split('\n')
    assert lines[line - 1].count(old) == 1, f"line {line} must hold {old!r} once"
    lines[line - 1] = lines[line - 1].replace(old, new)
    return '\n'.join(lines)


def test_stored_output_against_itself():
    parsed = pc.parse(STORED)
    kinds = [k for _, res in parsed for k, _ in res]
    assert len(parsed) == 18, len(parsed)
    assert kinds.count('F(saddle)') == 3 and kinds.count('Lloyd(minimum)') == 2, kinds
    ok, diffs, residuals = pc.compare(STORED, STORED)
    assert ok and len(residuals) == 5, diffs
    print(f"stored output against itself: 18 lines, 5 residuals within their bounds "
          f"({', '.join(r['stored'] for r in residuals)})")


def test_outputs_of_other_machines_pass():
    seen = []
    for name in OTHER_MACHINES:
        new = (ROOT / 'results' / '2026-12-03_jetson' / name).read_text()
        ok, diffs, residuals = pc.compare(STORED, new)
        assert ok, (name, pc.describe(diffs))
        seen.append(f"{name} ({', '.join(r['new'] for r in residuals)})")
    print("pass: " + '; '.join(seen))


def test_altered_copies():
    for what, line, old, new in MUST_FAIL:
        ok, diffs, _ = pc.compare(STORED, _alter(line, old, new))
        assert not ok, f"{what}: the comparison passed"
        assert [d['line'] for d in diffs] == [line], (what, diffs)
    lines = STORED.rstrip('\n').split('\n')
    ok, diffs, _ = pc.compare(STORED, '\n'.join(lines[:-1]) + '\n')
    assert not ok and diffs[0]['what'] == 'number of lines', diffs
    for what, line, old, new in MUST_PASS:
        ok, diffs, _ = pc.compare(STORED, _alter(line, old, new))
        assert ok, (what, diffs)
    print(f"{len(MUST_FAIL) + 1} altered copies fail at the altered line (a missing line included); "
          f"{len(MUST_PASS)} copies with the time or a residual changed within its bound pass")
