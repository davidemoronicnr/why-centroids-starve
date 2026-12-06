"""Crude text of a PDF with the standard library: inflate every Flate stream, keep the strings of Tj/TJ operators.

Written by Claude Code on 5 Dec 2026, about 09:13 CET, to read the two versions of the e-means paper
(bibliography/pdf/2611.09501v2.pdf and bessa2026emeans.pdf), because no PDF reader is installed here. Its output, the
papers' text, is not stored; the passages relied on are quoted in v2_statements.md with their pages.

Run:  python3 pdftext.py FILE.pdf > OUT.txt
"""
import re, sys, zlib
data = open(sys.argv[1], 'rb').read()
out = []
for m in re.finditer(rb'stream\r?\n', data):
    start = m.end()
    end = data.find(b'endstream', start)
    try:
        s = zlib.decompress(data[start:end])
    except Exception:
        continue
    if b'TJ' not in s and b'Tj' not in s:
        continue
    page = []
    for tm in re.finditer(rb'\[(.*?)\]\s*TJ|\((.*?)(?<!\\)\)\s*Tj|(T\*|Td|TD|Tm|ET)', s, re.S):
        if tm.group(3):
            page.append('\n' if tm.group(3) in (b'T*', b'Td', b'TD', b'Tm') else '')
            continue
        if tm.group(1) is not None:
            parts = re.findall(rb'\((.*?)(?<!\\)\)|(-?\d+\.?\d*)', tm.group(1), re.S)
            for txt, num in parts:
                if num and float(num) < -200:
                    page.append(' ')
                elif txt:
                    page.append(txt.decode('latin-1'))
        else:
            page.append(tm.group(2).decode('latin-1'))
    t = ''.join(page)
    t = t.replace('\\(', '(').replace('\\)', ')').replace('\\\\', '\\')
    t = re.sub(r'\\(\d{3})', lambda q: {12: 'fi', 13: 'fl', 14: 'ffi', 15: 'ffl', 11: 'ff'}.get(int(q.group(1), 8), chr(int(q.group(1), 8))), t)
    out.append(t)
for i, t in enumerate(out):
    print(f'\n=== stream {i}\n{t}')
