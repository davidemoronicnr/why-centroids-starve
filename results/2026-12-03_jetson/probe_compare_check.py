"""Step 2 of the work order of 3 Dec, fix 5: the comparison of verify/probe_compare.py on (a) the laptop's output,
(b) the Jetson AGX Orin's, (c) the laptop's with narrow kernels, and (d) altered copies of the stored output (the same
alterations as tests/test_probe_compare.py, which keeps them as a test). Written and run once on 3 Dec 2026; output in
probe_compare_check.txt."""
import pathlib
import sys
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'verify')); sys.path.insert(0, str(ROOT / 'tests'))
import probe_compare as pc                                                    # noqa: E402
import test_probe_compare as t                                                # noqa: E402

stored = (ROOT / 'probes' / 'test_theory.txt').read_text()
print(f"bounds: {pc.BOUNDS}")
for tag, name in (('(a) laptop, as is', 'test_theory_laptop.txt'), ('(b) Jetson AGX Orin', 'test_theory_orin.txt'),
                  ('(c) laptop, narrow kernels', 'test_theory_laptop_narrow.txt')):
    new = (HERE / name).read_text()
    ok, diffs, res = pc.compare(stored, new)
    print(f"{tag}: {'PASS' if ok else 'FAIL'}; character-by-character with the time masked: "
          f"{'same' if pc.parse(stored) and new.replace(chr(13), '') == stored else 'differs'}; residuals "
          + ', '.join(f"line {r['line']} {r['kind']} {r['stored']} -> {r['new']}" for r in res))
    for line in pc.describe(diffs):
        print('   ', line)
print("(d) altered copies of the stored output:")
for what, line, old, new in t.MUST_FAIL:
    ok, diffs, _ = pc.compare(stored, t._alter(line, old, new))
    print(f"    {what} (line {line}, {old} -> {new}): {'PASS (wrong)' if ok else 'FAIL'}; "
          + '; '.join(pc.describe(diffs)).replace('\n', ' '))
lines = stored.rstrip('\n').split('\n')
ok, diffs, _ = pc.compare(stored, '\n'.join(lines[:-1]) + '\n')
print(f"    the last line missing: {'PASS (wrong)' if ok else 'FAIL'}; {pc.describe(diffs)[0]}")
for what, line, old, new in t.MUST_PASS:
    ok, diffs, _ = pc.compare(stored, t._alter(line, old, new))
    print(f"    control, {what} (line {line}, {old} -> {new}): {'PASS' if ok else 'FAIL (wrong)'}")
