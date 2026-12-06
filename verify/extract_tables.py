"""Extract the tables of the paper's LaTeX source into verify/paper_tables.json (29 Nov 2026).

The expected values of tier 0 come from here, not from the stored outputs. For each table environment with a
\\label{tab:...}: the label, the caption, and every body row (between \\midrule and \\bottomrule) as a list of cells,
each cell kept as its raw LaTeX and as the list of numbers it prints. The abstract's text (comment
lines dropped) is stored too. The SHA-256 of the source file is stored with
the snapshot, and verify.py reports whether it matches the file it was extracted from.

Run:  python verify/extract_tables.py PATH/TO/main.tex [OUT.json]
"""
import hashlib
import json
import pathlib
import re
import sys

NUM = re.compile(r'[-+]?\d+(?:\.\d+)?')


def numbers(cell):
    """The numbers a cell prints, in order, as strings (sign kept; thousands separators removed)."""
    s = cell.replace('{,}', '').replace('$', '').replace('\\,', ' ').replace('\u2212', '-')
    s = re.sub(r'\^\\?(dagger|ast|ddagger)', ' ', s)
    s = re.sub(r'\\citep?\{[^}]*\}', ' ', s)
    s = re.sub(r'\\[A-Za-z]+\{?\}?', ' ', s)
    s = re.sub(r'(\d)--(\d)', r'\1 \2', s)                 # ranges "3.10--3.20" and "23--31"
    return NUM.findall(s)


def extract(tex):
    out = []
    for m in re.finditer(r'\\begin\{table\}(.*?)\\end\{table\}', tex, re.S):
        body = m.group(1)
        lab = re.search(r'\\label\{(tab:[^}]*)\}', body)
        if not lab:
            continue
        cap = re.search(r'\\caption\{(.*?)\}\s*\\label', body, re.S)
        tab = re.search(r'\\midrule(.*?)\\bottomrule', body, re.S).group(1)
        rows = []
        for raw in tab.split('\\\\'):
            raw = raw.replace('\\addlinespace', '').strip()
            if not raw:
                continue
            cells = [c.strip() for c in raw.split('&')]
            rows.append([dict(tex=c, numbers=numbers(c)) for c in cells])
        out.append(dict(label=lab.group(1), caption=re.sub(r'\s+', ' ', cap.group(1)) if cap else '', rows=rows))
    return out


def main(src, out='verify/paper_tables.json'):
    raw = pathlib.Path(src).read_bytes()
    tables = extract(raw.decode('utf-8'))
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', raw.decode('utf-8'), re.S).group(1)
    abstract = re.sub(r'\s+', ' ', '\n'.join(l for l in abstract.splitlines() if not l.lstrip().startswith('%'))).strip()
    snap = dict(source=pathlib.Path(src).name, source_sha256=hashlib.sha256(raw).hexdigest(), abstract=abstract,
                tables=tables)
    pathlib.Path(out).write_text(json.dumps(snap, indent=1, ensure_ascii=False))
    print(f"{len(tables)} tables from {src} (SHA-256 {snap['source_sha256'][:12]}...) -> {out}")
    for t in tables:
        print(f"  {t['label']}: {len(t['rows'])} rows, {sum(len(c['numbers']) for r in t['rows'] for c in r)} numbers")


if __name__ == '__main__':
    main(*sys.argv[1:])
