r"""Probe 5: delete-insert bound on the persistence of a local minimum.
For a configuration C and a centroid j:  F(C with c_j moved anywhere) <= F(C without c_j),
so moving c_j never lifts the loss above  F(C \ c_j).  If some re-insertion of the freed
centroid gives a loss below F(C), then  persistence(C) <= F(C \ c_j) - F(C).
Check against the exact 1-D merge tree, and see how tight the bound is."""
import sys, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
sys.path.insert(0, HERE)
from kmeans_landscape import merge_tree
from probe2_escape import make, full_loss, lloyd

rng = np.random.default_rng(11)
K, n = 3, 600
rows = []
viol = 0
for ds in range(120):
    x = make(n, rng)
    mt = merge_tree(x, K)
    for b in mt['bars']:
        if not np.isfinite(b['death']) or min(b['counts']) == 0 or b['pers'] < 1e-3 * b['birth']:
            continue
        C = np.array(b['centroids']); F0 = b['birth']
        best = np.inf; bestj = -1; ins_gain = 0.0
        for j in range(K):
            Cm = np.delete(C, j)
            Fdel = full_loss(x, Cm)
            # best re-insertion of one centroid (others fixed): scan data points as candidate sites
            d2 = np.min((x[:, None] - Cm[None, :]) ** 2, axis=1)
            cand = x[::3]
            Fins = np.minimum(d2[None, :], (x[None, :] - cand[:, None]) ** 2).mean(1).min()
            if Fins < F0 * (1 - 1e-9) and Fdel - F0 < best:
                best = Fdel - F0; bestj = j; ins_gain = Fdel - Fins
        if np.isfinite(best):
            if b['pers'] > best * (1 + 1e-6) + 1e-12:
                viol += 1
            rows.append(dict(pers=b['pers'], bound=best, F=F0, frac_light=min(b['counts']) / n,
                             del_is_lightest=int(np.argmin(b['counts']) == bestj)))
        else:
            rows.append(dict(pers=b['pers'], bound=float('nan'), F=F0, frac_light=min(b['counts']) / n, del_is_lightest=-1))
r = np.array([w['pers'] / w['bound'] for w in rows if np.isfinite(w['bound'])])
print(f"macroscopic spurious minima: {len(rows)}; with a profitable delete-insert move: {len(r)}; violations of the bound: {viol}")
print(f"persistence / bound: median {np.median(r):.3f}, quartiles {np.percentile(r,25):.3f}-{np.percentile(r,75):.3f}, share within 10% of the bound: {np.mean(r>0.9):.2f}, share below half: {np.mean(r<0.5):.2f}")
lt = np.array([w['del_is_lightest'] for w in rows if np.isfinite(w['bound'])])
print(f"the cheapest profitable deletion is the lightest cluster in {lt.mean():.0%} of the cases")
pf = np.array([w['pers'] / w['F'] for w in rows if np.isfinite(w['bound'])]); bf = np.array([w['bound'] / w['F'] for w in rows if np.isfinite(w['bound'])])
print(f"Spearman correlation between persistence and the bound: {__import__('scipy.stats').stats.spearmanr(pf, bf)[0]:.3f}")
json.dump(rows, open(os.path.join(HERE, 'probe5_results.json'), 'w'))
