"""Probe 8 - blog-like 2-D layouts: who gets stuck, and is it the noise?

Fixed before running (21 Nov 2026).  The blog (e-means.github.io) describes four layouts only in words
(200 starts, mini-batches of 256, Lloyd stuck on 26 / 43 / 15.5 / 46 % of starts, e-means on 3.5 / 4 / 0 / 0 %).
Layout numbers are my choice (toy2d.py); the spacing was set on Lloyd alone so that Lloyd's stuck rate is
of the same order as the blog's.  n = 6000 points, R = 200 starts (k distinct random data points), the same
starts for every method.
  methods
    lloyd                  Lloyd to convergence
    em_T25                 EMA update, B = 256, 25 epochs, alpha0 from the published law, cosine to 0.1 alpha0,
                           revival every 5 batches, shuffled epochs, then one exact assignment + means
    em_T25_norev           the same without revival
    em_T25_iid_norev       the same, independent batches, no revival
    em_T25_cold_norev      constant alpha = 0.1 alpha0 (large window from the start), no revival
    em_T5                  5 epochs, with revival
    em_T25_full_norev      the same schedule on the FULL data at every update (no noise), no revival
  reported  'worse'   : loss after the final assignment step > 1.01 x best loss seen for the data set
            'basin'   : the same after Lloyd to convergence from the final centroids
            'occ'     : centroids-per-blob vector differs from that of the best run (after Lloyd)
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et, toy2d

SEED = 2026112108
N = 6000; R = 200; B = 256
LAYOUTS = (('two_sizes', 6.0), ('grid9', 6.0), ('square5', 6.5), ('line5', 7.0))
METHODS = ('lloyd', 'em_T25', 'em_T25_norev', 'em_T25_iid_norev', 'em_T25_cold_norev', 'em_T5', 'em_T25_full_norev')


def one_step(X, C):
    d2 = ((X[None, :, None, :] - C[:, None, :, :]) ** 2).sum(-1)
    a = d2.argmin(-1); k = C.shape[1]
    oh = (a[..., None] == np.arange(k)).astype(float)
    cnt = oh.sum(1); sm = np.einsum('rnk,nd->rkd', oh, X)
    Cn = np.where(cnt[..., None] > 0, sm / np.maximum(cnt, 1)[..., None], C)
    return Cn, et.loss_runs(X, Cn)


def run(name, D, methods):
    li = [l[0] for l in LAYOUTS].index(name)
    rng = np.random.default_rng([SEED, li])
    X, comp, k = toy2d.sample(name, N, rng, D)
    C0 = X[np.stack([rng.choice(N, k, replace=False) for _ in range(R)])]
    centres = toy2d.layout(name, D)[0]
    out = dict(layout=name, D=D, k=k, n=N, R=R, B=B, methods={})
    for mi, meth in enumerate(METHODS):
        if meth not in methods:
            continue
        t0 = time.time()
        r2 = np.random.default_rng([SEED, li, mi])
        if meth == 'lloyd':
            Cp, Lp = et.lloyd_runs(X, C0); Lf = Lp.copy(); a0 = None
        else:
            T = 5 if meth == 'em_T5' else 25
            a0 = et.law_alpha(k, B, N, T)
            M = T * (N // B)
            alphas = np.full(M, 0.1 * a0) if 'cold' in meth else et.cosine(a0, M)
            C = et.ema_runs(X, C0, np.full((R, k), 1e-10), alphas, B, R, r2, revive=('norev' not in meth),
                            full_batch=('full' in meth), replace=('iid' in meth))
            parts = [one_step(X, C[s:s + 50]) for s in range(0, R, 50)]
            Cf = np.concatenate([p[0] for p in parts]); Lf = np.concatenate([p[1] for p in parts])
            Cp, Lp = et.lloyd_runs(X, Cf)
        occ = toy2d.occupancy(Cp, centres)
        out['methods'][meth] = dict(alpha0=a0, loss_final=Lf.tolist(), loss_polished=Lp.tolist(), occ=occ.tolist(), seconds=time.time() - t0)
        print(name, meth, f'{time.time()-t0:.0f}s', flush=True)
    return out


if __name__ == '__main__':
    methods = sys.argv[1].split(',')
    tag = sys.argv[2]
    res = [run(name, D, methods) for name, D in LAYOUTS]
    json.dump(res, open(os.path.join(HERE, f'probe8_results_{tag}.json'), 'w'))
