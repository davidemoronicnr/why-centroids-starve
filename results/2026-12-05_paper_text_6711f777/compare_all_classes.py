"""The revival of every standard (not balanced) e-means class at commit b14b3d69 against release v1.16.1 (5 Dec 2026,
written by Claude Code before it was run; output in compare_all_classes.txt next to this file).

Why: the footnote of Section 2.2 of main.tex 6711f777 says "By a comparison of the code, the revival of its standard
e-means classes is that of commit b14b3d69". The comparison of the morning (results/2026-12-05_library_state/
compare_ast.txt) covered the torch class Emeans with base.py and torch_backend.py only. The standard classes of
v1.16.1 (__init__.__all__ without the balanced ones) are Emeans, NumpyEmeans, QuantizedEmeans, DistributedEmeans,
DistributedNumpyEmeans, EmeansShardedCentroids and EmeansShardedCentroidsIVF.

What is compared, as text (no run):
(1) every .py file of contrib/e_means present at both commits, function by function with Python's ast (decorators to
    last line, qualified by class), in the files that hold a standard class or what they import; changed functions
    whose source names revival (removal, reviv, split, unused, donor, candidate, pays, handover, usage) are printed
    with their diff, the others listed by name;
(2) the native code that NumpyEmeans calls: the names it reaches through `faiss.` in e_means.py at both commits, and
    the C++ and SWIG files of faiss/ that changed between the two commits and name e-means.
The prediction (from the morning's reading): the functions that select, pair, split and hand over are identical in
every standard class; the changes are hooks for the balanced variant. If a revival function of a standard class
changed in what it computes, the footnote does not hold as worded.

Run from the working copy:  .venv/bin/python results/2026-12-05_paper_text_6711f777/compare_all_classes.py
"""
import ast
import difflib
import re
import subprocess

CLONE = '.venv/src/faiss_main'
OLD, NEW = 'b14b3d69', 'v1.16.1'
FILES = ('base.py', 'e_means.py', 'e_means_torch.py', 'e_means_quantized.py', 'e_means_distributed.py',
         'sharded_centroids.py', 'sharded_centroids_ivf.py', 'torch_backend.py', 'triton_assignment.py',
         'e_means_grouping.py', 'quantizer.py')
REVIVAL = re.compile(r'removal|reviv|split|unused|donor|candidate|pays|handover|_usage\b', re.I)


def git(*a):
    return subprocess.run(['git', '-C', CLONE, *a], capture_output=True, text=True, check=True).stdout


def functions(src):
    lines, out = src.split('\n'), {}

    def walk(node, prefix):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = prefix + ch.name
                if not isinstance(ch, ast.ClassDef):
                    start = min([ch.lineno] + [d.lineno for d in ch.decorator_list])
                    out.setdefault(name, lines[start - 1:ch.end_lineno])
                walk(ch, name + '.')
    walk(ast.parse(src), '')
    return out


print(f"== (1) contrib/e_means, {OLD} against {NEW}")
for f in FILES:
    a, b = git('show', f'{OLD}:contrib/e_means/{f}'), git('show', f'{NEW}:contrib/e_means/{f}')
    fa, fb = functions(a), functions(b)
    changed = [n for n in fa if n in fb and fb[n] != fa[n]]
    absent = [n for n in fa if n not in fb]
    rev_same = [n for n in fa if fb.get(n) == fa[n] and REVIVAL.search('\n'.join(fa[n]))]
    rev_changed = [n for n in changed if REVIVAL.search('\n'.join(fa[n] + fb[n]))]
    print(f"-- {f}: identical file: {a == b}; functions {len(fa)}, changed {len(changed)}, absent {len(absent)}, new "
          f"{len([n for n in fb if n not in fa])}; naming revival: {len(rev_same)} identical, {len(rev_changed)} changed")
    if absent:
        print(f"   absent at {NEW}: {', '.join(absent)}")
    other = [n for n in changed if n not in rev_changed]
    if other:
        print(f"   changed, not naming revival: {', '.join(other)}")
    for n in rev_changed:
        print(f"   --- diff of {n}")
        for line in difflib.unified_diff(fa[n], fb[n], lineterm='', n=0):
            if not line.startswith(('---', '+++')):
                print('     ', line)

print(f"\n== (2) native code reached by NumpyEmeans")
for c in (OLD, NEW):
    src = git('show', f'{c}:contrib/e_means/e_means.py')
    print(f"   {c}: faiss.* names in e_means.py: {sorted(set(re.findall(r'faiss\.(\w+)', src)))}")
stat = git('diff', '--stat=200', OLD, NEW, '--', 'faiss/')
changed_files = [l.split('|')[0].strip() for l in stat.splitlines() if '|' in l]
print(f"   files of faiss/ changed between {OLD} and {NEW}: {len(changed_files)}")
for p in changed_files:
    try:
        text = git('show', f'{NEW}:{p}')
    except subprocess.CalledProcessError:
        text = ''
    if re.search(r'(?i)e_?means|emeans', text + p):
        print(f"   names e-means: {p}")
        d = git('diff', OLD, NEW, '--', p)
        hunks = [l for l in d.splitlines() if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))]
        print(f"     {len(hunks)} changed lines; naming revival: "
              f"{[l[:120] for l in hunks if REVIVAL.search(l)][:12] or 'none'}")
