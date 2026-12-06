"""Analysis of probe 8: stuck rates per method on the blog-like layouts."""
import os, sys, json
import numpy as np
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)
res = {}
for tag in ('main', 'full'):
    f = os.path.join(HERE, f'probe8_results_{tag}.json')
    if not os.path.exists(f):
        continue
    for r in json.load(open(f)):
        res.setdefault(r['layout'], dict(D=r['D'], k=r['k'], n=r['n'], R=r['R'], methods={}))['methods'].update(r['methods'])
blog = dict(two_sizes=(26, 3.5), grid9=(43, 4), square5=(15.5, 0), line5=(46, 0))
order = ('lloyd', 'em_T25', 'em_T5', 'em_T25_norev', 'em_T25_iid_norev', 'em_T25_cold_norev', 'em_T25_full_norev')
for name, r in res.items():
    best = min(min(m['loss_polished']) for m in r['methods'].values())
    allL = np.concatenate([m['loss_polished'] for m in r['methods'].values()]); allO = np.concatenate([m['occ'] for m in r['methods'].values()])
    bo = tuple(int(v) for v in allO[allL.argmin()])
    P(f"\n{name}: k={r['k']}, spacing D={r['D']}, n={r['n']}, {r['R']} starts; best loss {best:.4f}, its centroids-per-blob {bo};  blog: Lloyd {blog[name][0]}%, e-means {blog[name][1]}%")
    P("   method                 alpha0   worse>1%   basin>1%   occupancy   median loss/best (stuck runs)   most frequent stuck occupancy")
    for meth in order:
        if meth not in r['methods']:
            continue
        m = r['methods'][meth]
        Lf, Lp, occ = np.array(m['loss_final']), np.array(m['loss_polished']), np.array(m['occ'])
        w = Lf > 1.01 * best; b = Lp > 1.01 * best
        oc = np.array([tuple(int(v) for v in o) != bo for o in occ])
        if name == 'grid9':        # the extra centroid may sit on any of the four heavy corners
            heavy = [0, 2, 6, 8]
            oc = np.array([not (sorted(o)[-1] == 2 and sum(o) == 10 and min(o) == 1 and int(np.argmax(o)) in heavy) for o in occ])
        top = Counter(map(tuple, occ[b])).most_common(1)
        tops = f"{tuple(int(v) for v in top[0][0])} x{top[0][1]}" if top else '-'
        a0 = '-' if m['alpha0'] is None else f"{m['alpha0']:.2f}"
        P(f"   {meth:<22} {a0:<8} {100*w.mean():5.1f}%     {100*b.mean():5.1f}%     {100*oc.mean():5.1f}%      {np.median(Lp[b])/best if b.any() else float('nan'):6.3f}                         {tops}")
open(os.path.join(HERE, 'probe8_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
