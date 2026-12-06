"""Probe 8c - closing the loop on a 2-D toy: measure the trap's exponent and prefactor at constant
window, then predict what the e-means-like schedule does to it.

Fixed before running (21 Nov 2026, after probe 8b part 1):
  traps     line5 at D = 6.0, 6.5, 7.0 (the data sets of probe 8b); the most frequent stuck solution of Lloyd
  measure   EMA update from the trap (N_j = B p_j), constant alpha, M = 300 updates, R = 200 runs
            alpha = 0.3 with B in {16,24,32,48,64,96,128,192}   (independent batches)
            alpha = 0.8 with B in {48,64,96,128,192,256,384,512} (independent batches and shuffled epochs)
            event: first update at which the centroids-per-blob vector is (1,1,1,1,1)
  fit       log rate = log(kappa alpha) - (Lambda_fit / 2) W_eff       (Poisson regression, burn-in 3/alpha)
  predict   healed fraction under the schedule of probe 8b (alpha0 = 0.81, B = 256, 575 updates, cosine):
            1 - exp( - sum_t kappa alpha_t exp(-(W_t / 2 rho_t) Lambda_fit) )
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et, toy2d
import probe8b_reheat as p8b

SEED = 2026112110
R = 200; M = 300
GRID = ((0.3, (16, 24, 32, 48, 64, 96, 128, 192), (1,)), (0.8, (48, 64, 96, 128, 192, 256, 384, 512), (1, 0)))


def first_passage_occ(X, C0, N0, alpha, B, M, R, rng, replace, centres, target):
    n, d = X.shape; k = len(C0)
    N = np.tile(N0, (R, 1)); S = N[..., None] * C0[None]; last = np.tile(C0, (R, 1, 1))
    fp = np.full(R, M + 1); ar = np.arange(k); per_epoch = max(n // B, 1); t = 0
    while t < M:
        if not replace:
            perm = np.argsort(rng.random((R, n)), axis=1)[:, :per_epoch * B].reshape(R, per_epoch, B)
        for b in range(per_epoch):
            if t >= M:
                break
            C = np.where((N > 1e-12)[..., None], S / np.maximum(N, 1e-300)[..., None], last); last = C
            xb = X[rng.integers(0, n, (R, B))] if replace else X[perm[:, b, :]]
            a = ((xb[:, :, None, :] - C[:, None, :, :]) ** 2).sum(-1).argmin(-1)
            oh = (a[..., None] == ar).astype(float)
            N = (1 - alpha) * N + alpha * oh.sum(1)
            S = (1 - alpha) * S + alpha * np.einsum('rbk,rbd->rkd', oh, xb)
            t += 1
            Cn = np.where((N > 1e-12)[..., None], S / np.maximum(N, 1e-300)[..., None], last)
            hit = (toy2d.occupancy(Cn, centres) == target).all(1) & (fp > M)
            fp[hit] = t
    return fp


def main():
    t0 = time.time(); out = []
    for D in (6.0, 6.5, 7.0):
        di = p8b.DS.index(D)
        rng = np.random.default_rng([p8b.SEED, 0, di])
        X, comp, k = toy2d.sample('line5', p8b.N, rng, D)
        centres = toy2d.layout('line5', D)[0]
        C0 = X[np.stack([rng.choice(p8b.N, k, replace=False) for _ in range(p8b.R)])]
        Cl, Ll = et.lloyd_runs(X, C0)
        occ = toy2d.occupancy(Cl, centres); target = np.ones(k, int)
        stuck = ~(occ == target).all(1)
        vals, cnt = np.unique(np.round(Ll[stuck], 6), return_counts=True)
        j = int(np.nonzero(stuck & (np.round(Ll, 6) == vals[cnt.argmax()]))[0][0])
        trap = Cl[j]; p = p8b.fractions(X, trap[None])[0]
        rec = dict(D=D, trap=trap.tolist(), trap_loss=float(Ll[j]), best=float(Ll.min()), trap_count=int(cnt.max()), stuck=int(stuck.sum()),
                   occ=[int(v) for v in occ[j]], p=p.tolist(), cells=[])
        for ai, (alpha, Bs, modes) in enumerate(GRID):
            for bi, B in enumerate(Bs):
                for mode in modes:
                    r2 = np.random.default_rng([SEED, di, ai, bi, mode])
                    fp = first_passage_occ(X, trap, B * p, alpha, B, M, R, r2, bool(mode), centres, target)
                    tb = int(np.ceil(3 / alpha))
                    rec['cells'].append(dict(alpha=alpha, B=B, iid=mode, events=int(np.sum((fp > tb) & (fp <= M))),
                                             risk=int(np.sum(np.clip(np.minimum(fp, M) - tb, 0, None))), early=int(np.sum(fp <= tb))))
        out.append(rec)
        print(D, rec['occ'], 'trap loss/best', round(rec['trap_loss'] / rec['best'], 3), [(c['alpha'], c['B'], c['iid'], c['events']) for c in rec['cells']], f'{time.time()-t0:.0f}s', flush=True)
    json.dump(out, open(os.path.join(HERE, 'probe8c_results.json'), 'w'))


if __name__ == '__main__':
    main()
