"""Compare the output of probes/test_theory.py with the stored probes/test_theory.txt by content, not character by
character.

Written on 3 Dec 2026. Standard library only; used by verify.py (tier 1) and by
tests/test_probe_compare.py.

Why. Until 3 Dec, verify.py compared the two texts character by character, with the one wall-clock time masked. On a
Jetson AGX Orin (ARM64, NumPy 2.2.6) two residuals at rounding level came out with another second digit (1.7e-09 as
1.8e-09, 1.3e-15 as 1.1e-15), and tier 1 failed. In the chat sandbox the same happened on an x86-64 machine when
NumPy's wide vector kernels and OpenBLAS's wide core were disabled.

The rule.
- The number of lines must be the same.
- Every line must be identical character by character, apart from two kinds of token:
  - the wall-clock time of line 3 ("0.2s;"), masked on both sides as before;
  - the five residuals, each read as a number and checked against an upper bound instead of the stored digits.
  So the booleans, the counts (bars, dichotomies, edges, trials), the values printed with three decimals (bars, grid
  step, Monte Carlo table) and the percentages must all be equal.
- The stored residuals must be within their bounds too. If they are not, the bound is wrong, not the machine.

The bounds (derived from probes/emeans_theory.py and measured on the probe's own data on 3 Dec 2026, scripts and
outputs in results/2026-12-03_jetson/):
- |F(saddle) - death| / death <= 1e-7. A bar's death level is the maximum of the concave function g of
  _golden_max, found by golden-section search. Measured: the residual does not depend on the number of golden steps
  (36 to 80 steps give the same digits). Rounding sets it: near the flat maximum, f1 > f2 is decided by the last
  bits of g. When those comparisons are perturbed by a relative 1e-16 to 4e-16, the worst residual over 20 draws is
  3.9e-9. At 1e-15 it is 6.4e-9, and at 1e-14 it is 2.5e-8: it grows as the square root of the perturbation. 1e-7
  allows a relative error of g of about 1.6e-13, far more than a reordering of its few terms can make. It is still
  about five orders below the effect of a wrong saddle, which is of the order of the bars' persistence (2 % of the
  optimum or more for the bars counted). Stored values: 4.3e-11, 1.7e-9, 6.2e-10; the largest seen is 1.8e-9 (the
  Orin, 3 Dec 2026).
- |Lloyd(minimum) - birth| / birth <= 1e-13. Lloyd ends on the exact means of the minimum's partition, so this
  residual is rounding alone. The birth comes from the formula q - |s|^2 / c, whose worst-case relative error is
  n * eps * kappa with kappa = sum |x|^2 / (n * birth). For the bars printed (n <= 40, kappa <= 4.3) that is at most
  1.4e-14, and 1e-13 is seven times this. Stored values: 1.3e-15, 6.0e-16.
The residuals are checks of the library, not results: neither the paper nor the findings print them.
"""
import re

BOUNDS = {'F(saddle)': 1e-7, 'Lloyd(minimum)': 1e-13}
_RESIDUAL = re.compile(r'(max \|(F\(saddle\)) ?- ?death\| ?/ ?death = |max \|(Lloyd\(minimum\))-birth\|/birth = )'
                       r'(\d\.\de[-+]\d{2,3})')
_TIME = re.compile(r'\b\d+\.\d+s;')


def parse(text):
    """Lines of an output of probes/test_theory.py: (masked line, [(kind, printed residual), ...]) for each line."""
    lines = text.replace('\r\n', '\n').rstrip('\n').split('\n')
    out = []
    for line in lines:
        res = []

        def keep(m):
            kind = m.group(2) or m.group(3)
            res.append((kind, m.group(4)))
            return m.group(1) + f'<{kind} residual>'
        out.append((_TIME.sub('<time>s;', _RESIDUAL.sub(keep, line)), res))
    return out


def compare(stored, new):
    """Compare a new output with the stored one. Returns (ok, differences, residuals).

    differences: one dict per difference (line number from 1, what differs, the stored and the new text or value);
    residuals: every residual of the new output with its stored value and its bound."""
    a, b = parse(stored), parse(new)
    diffs, residuals = [], []
    for i, (ma, ra) in enumerate(a, 1):
        for kind, v in ra:
            if not float(v) <= BOUNDS[kind]:
                diffs.append(dict(line=i, what=f'stored {kind} residual above its bound', stored=v, new=None,
                                  bound=BOUNDS[kind]))
    if len(a) != len(b):
        diffs.append(dict(line=None, what='number of lines', stored=len(a), new=len(b)))
    for i, ((ma, ra), (mb, rb)) in enumerate(zip(a, b), 1):
        if ma != mb:
            diffs.append(dict(line=i, what='text (booleans, counts, values with three decimals or labels)',
                              stored=ma, new=mb))
            continue
        for (kind, va), (_, vb) in zip(ra, rb):
            within = float(vb) <= BOUNDS[kind]
            residuals.append(dict(line=i, kind=kind, stored=va, new=vb, bound=BOUNDS[kind], within=within))
            if not within:
                diffs.append(dict(line=i, what=f'{kind} residual above its bound', stored=va, new=vb,
                                  bound=BOUNDS[kind]))
    return not diffs, diffs, residuals


def describe(diffs):
    """The differences as lines of text for a report."""
    out = []
    for d in diffs:
        where = f"line {d['line']}" if d['line'] else 'whole output'
        if 'bound' in d:
            out.append(f"{where}: {d['what']}: stored {d['stored']}, new {d['new']}, bound {d['bound']:.0e}")
        else:
            out.append(f"{where}: {d['what']}:\n      stored: {d['stored']}\n      new:    {d['new']}")
    return out
