"""The standard e-means classes at commit b14b3d69 (evaluated in Section 4.7) against release v1.16.1, function by
function with Python's ast (5 Dec 2026, 09:50 CET; written by Claude Code after compare_functions.py and
compare_backend_classes.py, whose line-based parsers end a function at a multi-line signature's closing "):", which
stands at the def's own indent, so that such functions were compared by their signature only; their outputs are kept
and superseded by this one, compare_ast.txt).

For contrib/e_means/{base.py, e_means_torch.py, torch_backend.py}: the module constants, and every function and method
(qualified by its class, nested ones by their parent), from its decorators to its last line, said identical, CHANGED
or ABSENT at v1.16.1. The diff is printed for every changed function that the standard class runs in the paper's
setting (named in PRINT); the others are listed by name. Text comparison only: identical source is not a run.

Run from the working copy:  .venv/bin/python results/2026-12-05_library_state/compare_ast.py
"""
import ast
import difflib
import re
import subprocess

CLONE = '.venv/src/faiss_main'
OLD, NEW = 'b14b3d69', 'v1.16.1'
ROLE = {'Emeans._removal_candidates_device': 'revival: candidates',
        'Emeans._removal_pairs': 'revival: pairs, net-gain condition',
        'Emeans._choose_splits': 'revival: donors',
        'Emeans._apply_splits': 'revival: the split',
        'Emeans._removal_check': 'revival: the check',
        'Emeans._handover_finish': 'closing hand-over',
        'Emeans._initial_centroid_values': 'start: values and counts',
        'Emeans._assign': 'assignment',
        'Emeans._accumulate': 'batch statistics', 'Emeans._accumulate_core': 'batch statistics',
        'Emeans._finish_step': 'step', '_EmeansBase._finish_step': 'step: check every five updates',
        '_EmeansBase.update': 'update', '_scheduled_alpha': 'schedule',
        '_EmeansBase._resolve_removal_revival': 'default revival', '_resolve_unused_threshold': 'default threshold',
        '_half_mean_offsets': 'split placement', '_separate_splits': 'split placement',
        'TorchBackend.update': 'EMA update', 'TritonBackend.update': 'EMA update',
        'TorchBackend.split': 'split', 'TritonBackend.split': 'split',
        'TorchBackend.accumulate': 'batch sums', 'TritonBackend.accumulate': 'batch sums',
        'TorchBackend.accumulate_removal': 'removal cost', 'TritonBackend.accumulate_removal': 'removal cost',
        'TorchBackend.assign': 'assignment', 'TritonBackend.assign': 'assignment'}
PRINT = set(ROLE)


def show(commit, path):
    return subprocess.run(['git', '-C', CLONE, 'show', f'{commit}:contrib/e_means/{path}'], capture_output=True,
                          text=True, check=True).stdout


def functions(src):
    lines = src.split('\n')
    out = {}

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


for path in ('base.py', 'e_means_torch.py', 'torch_backend.py'):
    a, b = show(OLD, path), show(NEW, path)
    ca = set(re.findall(r'^(_[A-Z][A-Z0-9_]* *=.*)$', a, re.M))
    cb = set(re.findall(r'^(_[A-Z][A-Z0-9_]* *=.*)$', b, re.M))
    fa, fb = functions(a), functions(b)
    same = [n for n in fa if fb.get(n) == fa[n]]
    changed = [n for n in fa if n in fb and fb[n] != fa[n]]
    absent = [n for n in fa if n not in fb]
    print(f"== contrib/e_means/{path}: module constants identical: {ca == cb} ({len(ca)}); functions of {OLD}: "
          f"{len(fa)}, identical {len(same)}, changed {len(changed)}, absent {len(absent)}; new at {NEW}: "
          f"{len([n for n in fb if n not in fa])}")
    for n in fa:
        if n in ROLE:
            print(f"    {n:<40} {'identical' if n in same else ('CHANGED' if n in changed else 'ABSENT'):<9} {ROLE[n]}")
    print(f"  changed, not printed: {', '.join(n for n in changed if n not in PRINT) or 'none'}")
    print(f"  absent: {', '.join(absent) or 'none'}")
    for n in changed:
        if n in PRINT:
            print(f"  --- diff of {n}")
            for line in difflib.unified_diff(fa[n], fb[n], lineterm='', n=0):
                if not line.startswith(('---', '+++')):
                    print('   ', line)
