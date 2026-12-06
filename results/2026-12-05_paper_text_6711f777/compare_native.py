"""Addendum to compare_all_classes.py: the native functions that NumpyEmeans calls, b14b3d69 against v1.16.1 (5 Dec 2026,
written by Claude Code after compare_all_classes.py, whose part (2) looked only at changed files that name e-means;
output in compare_native.txt next to this file).

NumpyEmeans reaches three native functions through `faiss.`: accumulate_cluster_sums, accumulate_removal_stats and
update_removal_axes (part (2) of compare_all_classes.txt; the same names at both commits). A file that defines or wraps
one of them differs between the two commits only if it is among the files of faiss/ that the diff lists. Each listed
file is read at both commits and searched for the three names. If none of them holds a name, the native code that
NumpyEmeans calls is unchanged. Text comparison only, no run.

Run from the working copy:  .venv/bin/python results/2026-12-05_paper_text_6711f777/compare_native.py
"""
import subprocess

CLONE = '.venv/src/faiss_main'
OLD, NEW = 'b14b3d69', 'v1.16.1'
NAMES = ('accumulate_cluster_sums', 'accumulate_removal_stats', 'update_removal_axes')


def git(*a):
    return subprocess.run(['git', '-C', CLONE, *a], capture_output=True, text=True)


files = [l for l in git('diff', '--name-only', OLD, NEW, '--', 'faiss/').stdout.splitlines() if l]
print(f"files of faiss/ that differ between {OLD} and {NEW}: {len(files)}")
hits = []
for p in files:
    for c in (OLD, NEW):
        r = git('show', f'{c}:{p}')
        text = r.stdout if r.returncode == 0 else ''
        found = [n for n in NAMES if n in text]
        if found:
            hits.append((p, c, found))
for p, c, found in hits:
    print(f"  {p} at {c}: {found}")
print(f"changed files holding one of {list(NAMES)}: {len({h[0] for h in hits})}"
      f"{' -> the native code that NumpyEmeans calls is unchanged' if not hits else ''}")
