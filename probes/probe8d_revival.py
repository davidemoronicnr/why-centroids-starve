"""Probe 8d - what revival does: a threshold on the share of the window, i.e. a balance rule.

Fixed before running (21 Nov 2026).  Layout: a big blob (sd 2) and a small one (sd 0.5) 12 apart,
k = 8, n = 6000; the small blob holds a fraction w of the points, w in {0.01, 0.02, 0.03, 0.05, 0.08, 0.12}.
  starts   'trap'    two centroids on the small blob, six on the big one (Lloyd fixed points), 100 starts
           'optimum' one centroid on the small blob, seven on the big one, 100 starts
  runs     EMA update from the start (N_j = B p_j), B = 256, 25 epochs, alpha0 from the published law,
           cosine to 0.1 alpha0, shuffled epochs; with and without revival
  outcome  centroids on the small blob after a final exact assignment step and after Lloyd; loss
Predictions written before the run (the revival rule is N_j < 0.1 * mean_j N_j, checked every 5 batches):
  (a) from the trap, revival heals when each of the two centroids holds less than 10% of the mean share:
      w/2 < 0.1/8, i.e. w < 0.025; without revival nothing heals at any w (the blob is 12 away);
  (b) from the optimum, when the small blob itself is below the threshold (w < 0.0125) revival removes
      its only centroid and the loss goes UP.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et
import probe8b_reheat as p8b
from probe8_toys import one_step

SEED = 2026112111
N = 6000; R = 100; B = 256; T = 25; K = 8
WS = (0.01, 0.02, 0.03, 0.05, 0.08, 0.12)
CENTRES = np.array([[0.0, 0.0], [12.0, 0.0]])


def small_count(C):
    return (((C[:, :, None, :] - CENTRES[None, None]) ** 2).sum(-1).argmin(-1) == 1).sum(1)


def main():
    t0 = time.time(); out = []
    for wi, w in enumerate(WS):
        rng = np.random.default_rng([SEED, wi])
        comp = (rng.random(N) < w).astype(int)
        X = CENTRES[comp] + rng.normal(0, 1, (N, 2)) * np.where(comp == 1, 0.5, 2.0)[:, None]
        big, small = np.nonzero(comp == 0)[0], np.nonzero(comp == 1)[0]
        a0 = et.law_alpha(K, B, N, T); M = T * (N // B); alphas = et.cosine(a0, M)
        rec = dict(w=w, n_small=int(len(small)), alpha0=a0, runs={})
        ref = None
        for si, (start, ns) in enumerate((('trap', 2), ('optimum', 1))):
            C0 = np.stack([np.concatenate([X[rng.choice(big, K - ns, replace=False)], X[rng.choice(small, ns, replace=False)]]) for _ in range(R)])
            Cs, Ls = et.lloyd_runs(X, C0)
            keep = small_count(Cs) == ns
            Cs, Ls = Cs[keep], Ls[keep]
            if start == 'optimum':
                ref = float(Ls.min())
            for ri, rev in enumerate((True, False)):
                r2 = np.random.default_rng([SEED, wi, si, ri])
                C = et.ema_runs(X, Cs, B * p8b.fractions(X, Cs), alphas, B, len(Cs), r2, revive=rev)
                Cf, Lf = one_step(X, C)
                Cp, Lp = et.lloyd_runs(X, Cf)
                rec['runs'][f'{start}_{"rev" if rev else "norev"}'] = dict(n=int(len(Cs)), start_loss=float(np.median(Ls)),
                    small_final=np.bincount(small_count(Cf), minlength=4).tolist(), small_polished=np.bincount(small_count(Cp), minlength=4).tolist(),
                    loss_final=float(np.median(Lf)), loss_polished=float(np.median(Lp)), loss_final_mean=float(np.mean(Lf)))
        rec['best'] = ref
        out.append(rec)
        print(w, {k_: (v['small_final'], round(v['loss_final'] / ref, 3)) for k_, v in rec['runs'].items()}, f'{time.time()-t0:.0f}s', flush=True)
    json.dump(out, open(os.path.join(HERE, 'probe8d_results.json'), 'w'))


if __name__ == '__main__':
    main()
