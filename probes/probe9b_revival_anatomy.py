"""Probe 9b - anatomy of revival on data set A of probe 9 (Zipf mixture, R^32, k = 1024):
which clusters does revival delete, and what would deleting them cost, with and without mini-batch noise?

For every revived cluster, at the moment of the revival and on the FULL data:
  mass        number of points currently assigned to it / mean cluster size
  cost        exact increase of the loss if the centroid were removed (points go to their second-nearest centroid)
  duplicate   another centroid is nearest to the same mixture component
For every donor: mass / mean, and the exact loss decrease of an ideal two-way split is NOT computed (only its mass).
Variants: em (mini-batches, tau = 0.1), em_tau0.3 (mini-batches), em_full_tau0.3 (no noise), seed 0.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'at_scale')); sys.path.insert(0, os.path.join(HERE, '..', 'at_scale'))
import emeans_np as em

N, K, D_ = 100_000, 1024, 32
rng = np.random.default_rng([2026112112, 0])
G = 2000; w = 1.0 / np.arange(1, G + 1) ** 0.7; w /= w.sum(); cen = rng.normal(0, 1.0, (G, D_))
comp = rng.choice(G, N, p=w)
X = (cen[comp] + 0.35 * rng.normal(0, 1, (N, D_))).astype(np.float32)        # identical to data set A of probe 9
C0 = X[np.random.default_rng([7, 0]).choice(N, K, replace=False)]
cen32 = cen.astype(np.float32)


def two_nearest(X, C, chunk=8192):
    c2 = np.einsum('kd,kd->k', C, C)
    l1 = np.empty(len(X), np.int64); d1 = np.empty(len(X), np.float32); d2 = np.empty(len(X), np.float32)
    for s in range(0, len(X), chunk):
        xs = X[s:s + chunk]
        D = c2[None, :] - 2.0 * (xs @ C.T) + np.einsum('nd,nd->n', xs, xs)[:, None]
        idx = np.argpartition(D, 1, axis=1)[:, :2]
        a = np.take_along_axis(D, idx, 1)
        o = a.argsort(1)
        l1[s:s + chunk] = np.take_along_axis(idx, o, 1)[:, 0]
        srt = np.take_along_axis(a, o, 1)
        d1[s:s + chunk] = srt[:, 0]; d2[s:s + chunk] = srt[:, 1]
    return l1, d1, d2


def run(name, **kw):
    rec = []
    def hook(t, dead, donors, C, Nw):
        l1, d1, d2 = two_nearest(X, C)
        mass = np.bincount(l1, minlength=K) / (N / K)
        cost = np.bincount(l1, weights=(d2 - d1).astype(np.float64), minlength=K) / N
        cc = em.assign(C, cen32)[0]                                   # mixture component nearest to every centroid
        occ = np.bincount(cc, minlength=G)
        for j, dn in zip(dead, donors):
            rec.append(dict(t=int(t), mass=float(mass[j]), cost=float(cost[j]), duplicate=bool(occ[cc[j]] > 1), share_window=float(Nw[j] / Nw.mean()),
                            donor_mass=float(mass[dn]), donor_duplicate=bool(occ[cc[dn]] > 1)))
    t0 = time.time()
    C = em.emeans(X, K, 5, seed=0, C0=C0, revive_hook=hook, **kw)
    l1, d1, d2 = two_nearest(X, C)
    cc = em.assign(C, cen32)[0]; occ = np.bincount(cc, minlength=G)
    out = dict(variant=name, train=float(d1.mean(dtype=np.float64)), revivals=rec, components_covered=int((occ > 0).sum()),
               duplicates_final=int((occ[cc] > 1).sum()), seconds=time.time() - t0)
    return out

if __name__ == '__main__':
    res = []
    # reference: Lloyd
    Cl, _ = em.lloyd(X, C0, 25); cc = em.assign(Cl, cen32)[0]; occ = np.bincount(cc, minlength=G)
    res.append(dict(variant='lloyd25', train=em.loss(X, Cl), revivals=[], components_covered=int((occ > 0).sum()), duplicates_final=int((occ[cc] > 1).sum())))
    cc0 = em.assign(C0, cen32)[0]; occ0 = np.bincount(cc0, minlength=G)
    print(f"start: components with a centroid {int((occ0 > 0).sum())}, centroids sharing a component {int((occ0[cc0] > 1).sum())}")
    for name, kw in (('em', {}), ('em_norev', dict(revive=False)), ('em_tau0.3', dict(tau=0.3)), ('em_full_tau0.3', dict(sampling='full', tau=0.3))):
        r = run(name, **kw); res.append(r)
    lines = []
    for r in res:
        v = r['revivals']
        s = f"{r['variant']:<16} train {r['train']:.4f}  components with a centroid {r['components_covered']}  centroids sharing a component {r['duplicates_final']}  revivals {len(v)}"
        if v:
            m = np.array([x['mass'] for x in v]); c = np.array([x['cost'] for x in v]); d = np.array([x['duplicate'] for x in v]); dm = np.array([x['donor_mass'] for x in v])
            dd = np.array([x['donor_duplicate'] for x in v]); tt = np.array([x['t'] for x in v])
            s += (f"\n     deleted clusters: duplicates {100*d.mean():.0f}%; true mass / mean: median {np.median(m):.2f} (quartiles {np.percentile(m,25):.2f}-{np.percentile(m,75):.2f}); "
                  f"cost of deletion (loss units, x1e-3): median {1e3*np.median(c):.2f}, sum {c.sum():.3f}"
                  f"\n     donors: mass / mean median {np.median(dm):.2f}; donors that share a component {100*dd.mean():.0f}%; revivals in the first third of the updates {100*np.mean(tt < 20):.0f}%")
        print(s); lines.append(s)
    open(os.path.join(HERE, 'probe9b_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
    json.dump(res, open(os.path.join(HERE, 'probe9b_results.json'), 'w'))
