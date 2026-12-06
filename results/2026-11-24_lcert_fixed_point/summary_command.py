import json, sys
import numpy as np
F = 'results/2026-11-24_lcert_fixed_point'
R = [json.loads(l) for l in open(f'{F}/runs.jsonl')]
L = ['Summary of runs.jsonl (24 Nov 2026; written by the one-off command quoted in the findings, section 4.4): per arm, min-max over seeds 1-5',
     f"{'arm':<11} {'rows changed':<14} {'(F(M32)-F)/F':<24} {'min gap at M32':<22} {'rows gap<1e-6':<14} {'max|M-C|':<20} empty"]
for a in ['L_norev', 'lloyd25', 'L_rev', 'H_norev', 'Hartigan25', 'pisces', 'hmeans']:
    S = [r for r in R if r['arm'] == a]
    g = lambda k: (min(r[k] for r in S), max(r[k] for r in S))
    L.append(f"{a:<11} {'%d-%d' % g('rows_nearest_changed'):<14} {'%.1e to %.1e' % g('rel_F_M32_minus_F'):<24} {'%.2e to %.2e' % g('min_gap_M32'):<22} "
             f"{'%d-%d' % g('rows_gap_lt_1e6_M32'):<14} {'%.1e to %.1e' % g('max_abs_M_minus_C'):<20} {'%d-%d' % g('empty_clusters')}")
L.append(f"max |M - M32| over all codebooks: {max(r['max_abs_M_minus_M32'] for r in R):.2e}")
txt = '\n'.join(L) + '\n'
print(txt)
open(f'{F}/summary.txt', 'x').write(txt)
