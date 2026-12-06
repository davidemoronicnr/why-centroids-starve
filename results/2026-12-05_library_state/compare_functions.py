"""The standard e-means classes at commit b14b3d69 (evaluated in Section 4.7) against release v1.16.1 (5 Dec 2026, 09:48
CET; written by Claude Code after a first comparison in the scratchpad, to store it; output in compare_functions.txt).

For contrib/e_means/{e_means_torch.py, torch_backend.py, base.py}: the module constants (lines `_NAME = ...`) at both
commits, and every function (top level or method) of b14b3d69, said identical, CHANGED or ABSENT at v1.16.1, with the
functions that hold the revival rule, the start, the assignment and the update marked. Text comparison only: identical
source is not a run, and the training loop around these functions was refactored (shared epoch execution, CUDA graphs).

Run from the working copy:  .venv/bin/python results/2026-12-05_library_state/compare_functions.py
"""
import re
import subprocess

CLONE = '.venv/src/faiss_main'
OLD, NEW = 'b14b3d69', 'v1.16.1'
KEY = {'_removal_candidates_device': 'revival: candidates (R <= 0 or below 0.3 of the median)',
       '_removal_pairs': 'revival: pairs and the net-gain condition (pays, cumprod)',
       '_choose_splits': 'revival: donors (positive mass, by |U|)',
       '_apply_splits': 'revival: the split',
       '_handover_finish': 'closing hand-over',
       '_initial_centroid_values': 'start: initial values and counts',
       '_assign': 'assignment', '_accumulate': 'batch statistics', 'accumulate': 'batch statistics',
       '_finish_step': 'update and the check every five updates', '_scheduled_alpha': 'schedule',
       '_resolve_removal_revival': 'default revival', '_resolve_unused_threshold': 'default threshold'}


def show(commit, path):
    return subprocess.run(['git', '-C', CLONE, 'show', f'{commit}:contrib/e_means/{path}'], capture_output=True,
                          text=True, check=True).stdout


def functions(src):
    """Each def to the first later non-blank line indented no deeper (the first definition of a name is kept)."""
    out = {}
    lines = src.split('\n')
    starts = [(i, len(l) - len(l.lstrip()), re.match(r'\s*def (\w+)\(', l).group(1))
              for i, l in enumerate(lines) if re.match(r'\s*def \w+\(', l)]
    for i, ind, name in starts:
        j = i + 1
        while j < len(lines) and (not lines[j].strip() or len(lines[j]) - len(lines[j].lstrip()) > ind):
            j += 1
        out.setdefault(name, '\n'.join(lines[i:j]).rstrip())
    return out


for path in ('base.py', 'e_means_torch.py', 'torch_backend.py'):
    a, b = show(OLD, path), show(NEW, path)
    print(f"== contrib/e_means/{path}: {OLD} {len(a.splitlines())} lines, {NEW} {len(b.splitlines())} lines")
    ca = re.findall(r'^(_[A-Z][A-Z0-9_]* *=.*)$', a, re.M)
    cb = re.findall(r'^(_[A-Z][A-Z0-9_]* *=.*)$', b, re.M)
    print(f"  module constants: {len(ca)} at {OLD}, {len(cb)} at {NEW}; same set of lines: {set(ca) == set(cb)}")
    for c in sorted(set(ca) ^ set(cb)):
        print(f"    only at {OLD if c in ca else NEW}: {c[:110]}")
    fa, fb = functions(a), functions(b)
    same = [n for n in fa if fb.get(n) == fa[n]]
    changed = [n for n in fa if n in fb and fb[n] != fa[n]]
    absent = [n for n in fa if n not in fb]
    print(f"  functions of {OLD}: {len(fa)}; identical at {NEW}: {len(same)}; changed: {len(changed)}; absent: "
          f"{len(absent)}; new at {NEW}: {len([n for n in fb if n not in fa])}")
    for n in fa:
        if n in KEY:
            st = 'identical' if n in same else ('CHANGED' if n in changed else 'ABSENT')
            print(f"    {n:<28} {st:<9} ({KEY[n]})")
    print(f"    changed: {', '.join(changed) or 'none'}")
    print(f"    absent: {', '.join(absent) or 'none'}")
