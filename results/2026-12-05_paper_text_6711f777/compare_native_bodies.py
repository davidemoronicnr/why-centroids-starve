"""Second addendum: the three native functions of NumpyEmeans, definition by definition, b14b3d69 against v1.16.1 (5 Dec
2026, written by Claude Code after compare_native.py found that faiss/utils/distances.cpp and distances.h, which hold
them, changed; output in compare_native_bodies.txt next to this file).

Each definition (.cpp) and declaration (.h) of accumulate_cluster_sums, accumulate_removal_stats and
update_removal_axes is cut out at both commits: from the line that opens it (the name followed by "(" at the start of
a declarator) to the matching closing brace (.cpp) or the closing ");" (.h), with the comment block just above it in
the header. Identical text at both commits means that the changes of these two files lie elsewhere (the diff's hunks
name exhaustive search: BLAS tiles, knn). The SWIG wrapper is generated from the header. Text comparison only.

Run from the working copy:  .venv/bin/python results/2026-12-05_paper_text_6711f777/compare_native_bodies.py
"""
import re
import subprocess

CLONE = '.venv/src/faiss_main'
OLD, NEW = 'b14b3d69', 'v1.16.1'
NAMES = ('accumulate_cluster_sums', 'accumulate_removal_stats', 'update_removal_axes')


def show(c, p):
    return subprocess.run(['git', '-C', CLONE, 'show', f'{c}:{p}'], capture_output=True, text=True, check=True).stdout


def cut(src, name, header):
    out = []
    for m in re.finditer(r'(?m)^[^\n;{}]*\b%s\s*\(' % name, src):
        start = m.start()
        if header:
            end = src.index(');', m.end()) + 2
            above = src.rfind('\n\n', 0, start)          # the comment block above the declaration
            out.append(src[above + 2 if above >= 0 else start:end])
            continue
        brace = src.find('{', m.end())
        semi = src.find(';', m.end())
        if brace < 0 or (0 <= semi < brace):              # a call or a declaration, not the definition
            continue
        depth, i = 0, brace
        while True:
            if src[i] == '{':
                depth += 1
            elif src[i] == '}':
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out.append(src[start:i + 1])
    return out


for path, header in (('faiss/utils/distances.cpp', False), ('faiss/utils/distances.h', True)):
    a, b = show(OLD, path), show(NEW, path)
    print(f"== {path}")
    for n in NAMES:
        da, db = cut(a, n, header), cut(b, n, header)
        print(f"  {n}: {len(da)} {'declaration' if header else 'definition'}(s) at {OLD}, {len(db)} at {NEW}; "
              f"identical: {da == db}; lines {sum(x.count(chr(10)) + 1 for x in da)}")
