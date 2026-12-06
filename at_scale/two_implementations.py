"""Stores one run of tests/test_two_implementations.compare() (brief of 29 Nov, block 4, item 2). Written on 29 Nov
2026 before its run; the setting is in that test's docstring. No pass mark: the numbers are the result.

Output: results/2026-11-29_two_implementations/result.json.   Run:  python at_scale/two_implementations.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import test_two_implementations as t                                          # noqa: E402

out = os.path.join(ROOT, 'results', '2026-11-29_two_implementations')
if os.path.exists(out):
    sys.exit(f"{out} exists (rule 4)")
r = t.compare()
os.makedirs(out)
with open(os.path.join(out, 'result.json'), 'x') as f:
    json.dump(r, f, indent=1)
print(json.dumps(r, indent=1))
