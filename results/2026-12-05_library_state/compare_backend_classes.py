"""contrib/e_means/torch_backend.py at b14b3d69 against v1.16.1, method by method within each class (5 Dec 2026, 09:49
CET; written by Claude Code after compare_functions.py, whose comparison by name covers only the first of the methods
that the three backend classes share; output in compare_backend_classes.txt). For each changed method of the
standard path the unified diff is printed. Text comparison only, not a run.

Run from the working copy:  .venv/bin/python results/2026-12-05_library_state/compare_backend_classes.py
"""
import difflib
import re
import subprocess

CLONE = '.venv/src/faiss_main'
OLD, NEW = 'b14b3d69', 'v1.16.1'


def show(commit):
    return subprocess.run(['git', '-C', CLONE, 'show', f'{commit}:contrib/e_means/torch_backend.py'],
                          capture_output=True, text=True, check=True).stdout.split('\n')


def blocks(lines, indent, kw):
    """Blocks opened by `kw name` at this indent, each to the next non-blank line indented no deeper."""
    out = {}
    for i, l in enumerate(lines):
        m = re.match(r' {%d}%s (\w+)' % (indent, kw), l)
        if m:
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > indent):
                j += 1
            out[m.group(1)] = lines[i:j]
    return out


a, b = blocks(show(OLD), 0, 'class'), blocks(show(NEW), 0, 'class')
for cls in a:
    ma, mb = blocks(a[cls], 4, 'def'), blocks(b.get(cls, []), 4, 'def')
    changed = [n for n in ma if n in mb and ma[n] != mb[n]]
    print(f"== class {cls}: methods at {OLD} {len(ma)}, identical at {NEW} {sum(ma[n] == mb.get(n) for n in ma)}, "
          f"changed {changed or 'none'}, absent {[n for n in ma if n not in mb] or 'none'}, "
          f"new {[n for n in mb if n not in ma] or 'none'}")
    for n in changed:
        print(f"  --- {cls}.{n}")
        for line in difflib.unified_diff(ma[n], mb[n], lineterm='', n=0):
            if not line.startswith(('---', '+++', '@@')):
                print('   ', line)
print(f"classes only at {NEW}: {[c for c in b if c not in a] or 'none'}")
