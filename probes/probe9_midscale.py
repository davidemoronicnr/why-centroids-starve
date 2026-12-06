"""Probe 9 - a first decomposition away from toys: what carries the gain of the e-means update?

Fixed before running (21 Nov 2026, after the smoke test of at_scale/emeans_np.py on data set A showed
that the noise-free variant fires almost no revival):
  data      A: Zipf mixture of 2000 Gaussians in R^32 (weights ~ rank^-0.7, sd 0.35, centres N(0,1)), n = 100,000
            B: one isotropic Gaussian in R^32, n = 100,000
            k = 1024 (n/k = 98), test set of 20,000 points, 3 seeds (same random-point start for every variant)
  variants  lloyd25, lloyd100
            em                 e-means update, T = 5, B and alpha0 from the published laws, shuffled epochs, revival (tau = 0.1)
            em_norev           without revival
            em_iid             independent batches
            em_tau0.03, em_tau0.3   revival threshold changed
            em_full            every update on the full data (no noise), revival tau = 0.1
            em_full_norev      no noise, no revival
            em_full_tau0.3     no noise, revival threshold 0.3
  reported  train and test loss relative to lloyd25, number of revivals, imbalance (cv of cluster sizes),
            train loss after 20 further Lloyd iterations (is it a better basin?)
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, 'at_scale')); sys.path.insert(0, os.path.join(HERE, '..', 'at_scale'))
import emeans_np as em

N, K, D_, NT = 100_000, 1024, 32, 20_000
VARIANTS = dict(em={}, em_norev=dict(revive=False), em_iid=dict(sampling='iid'), **{'em_tau0.03': dict(tau=0.03), 'em_tau0.3': dict(tau=0.3)},
                em_full=dict(sampling='full'), em_full_norev=dict(sampling='full', revive=False), **{'em_full_tau0.3': dict(sampling='full', tau=0.3)})


def data(which, rng):
    if which == 'A':
        G = 2000; w = 1.0 / np.arange(1, G + 1) ** 0.7; w /= w.sum(); cen = rng.normal(0, 1.0, (G, D_))
        f = lambda m: (cen[rng.choice(G, m, p=w)] + 0.35 * rng.normal(0, 1, (m, D_))).astype(np.float32)
    else:
        f = lambda m: rng.normal(0, 1, (m, D_)).astype(np.float32)
    return f(N), f(NT)


def cv(X, C):
    cnt = np.bincount(em.assign(X, C)[0], minlength=len(C)).astype(float)
    return float(cnt.std() / cnt.mean()), int((cnt == 0).sum())


def main(which, names):
    t0 = time.time()
    rng = np.random.default_rng([2026112112, 'AB'.index(which)])
    X, Xte = data(which, rng)
    out = dict(data=which, n=N, k=K, d=D_, law=em.law(N, K, 5), runs=[])
    for seed in range(3):
        C0 = X[np.random.default_rng([7, seed]).choice(N, K, replace=False)]
        for name in names:
            t1 = time.time(); lg = []
            if name.startswith('lloyd'):
                C, _ = em.lloyd(X, C0, int(name[5:]))
            else:
                C = em.emeans(X, K, 5, seed=seed, C0=C0, log=lg, **VARIANTS[name])
            sec = time.time() - t1
            Cp, _ = em.lloyd(X, C, 20)
            c, empty = cv(X, C)
            out['runs'].append(dict(seed=seed, variant=name, train=em.loss(X, C), test=em.loss(Xte, C), polished=em.loss(X, Cp),
                                    revived=int(sum(l['revived'] for l in lg)), cv=c, empty=empty, seconds=sec))
            print(which, seed, name, f"train {out['runs'][-1]['train']:.4f} revived {out['runs'][-1]['revived']} {time.time()-t0:.0f}s", flush=True)
    json.dump(out, open(os.path.join(HERE, f'probe9_results_{which}_{names[0]}.json'), 'w'))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2].split(','))
