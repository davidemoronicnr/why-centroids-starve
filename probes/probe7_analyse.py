"""Analysis of probe 7: escape from one local trap as the number of clusters grows."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'probe7_results.json')))
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)
R = D['R']
P(f"{len(D['bases'])} base traps (1-D, k=3, n0=600), {R} runs per cell, {D['M']} updates")
P("largest displacement of the trap centroids when the chain is relaxed with Lloyd (chain layout): "
  f"{max(s['trap_shift'] for b in D['bases'] for s in b['series'] if s['layout']=='chain'):.3f}")
for layout, iid, title in (('far', 0, "FAR copies, B = G*B0, shuffled epochs"), ('far', 1, "FAR copies, B = G*B0, independent batches"),
                           ('chain', 0, "CHAIN (copies 4 apart), B = G*B0, shuffled epochs"), ('fixedB', 0, "FAR copies, B = B0 fixed, shuffled epochs")):
    P(f"\n{title}")
    P("   G    k     escape fraction (pooled)   mean r_old   mean x      per base: " + ' '.join(f"b{i}" for i in range(len(D['bases']))))
    for G in (1, 2, 4, 8, 16):
        cells = [[s for s in b['series'] if s['layout'] == layout and s['iid'] == iid and s['G'] == G] for b in D['bases']]
        if not all(cells):
            continue
        cells = [c[0] for c in cells]
        esc = np.array([c['escapes'] for c in cells])
        se = np.sqrt(esc.sum() / (R * len(cells)) * (1 - esc.sum() / (R * len(cells))) / (R * len(cells)))
        P(f"   {G:<4} {3*G:<5} {esc.sum()/(R*len(cells)):.3f} +- {se:.3f}              {np.mean([c['r_old'] for c in cells]):8.3f}   {np.mean([c['x'] for c in cells]):6.2f}      " + ' '.join(f"{e/R:.2f}" for e in esc))
# chi-square for homogeneity across G (far, epochs)
from scipy.stats import chi2_contingency
for layout, iid in (('far', 0), ('far', 1), ('chain', 0)):
    pv = []
    for b in D['bases']:
        e = np.array([s['escapes'] for s in b['series'] if s['layout'] == layout and s['iid'] == iid])
        tab = np.stack([e, R - e])
        if (tab.sum(1) == 0).any():
            continue
        pv.append(chi2_contingency(tab)[1])
    P(f"\nhomogeneity across G, layout {layout}, {'independent' if iid else 'epochs'}: per-base chi-square p-values: " + ' '.join(f"{p:.2f}" for p in pv))
open(os.path.join(HERE, 'probe7_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
