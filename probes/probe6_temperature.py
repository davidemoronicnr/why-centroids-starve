"""Probe 6 - which 'temperature' governs the escape from a spurious minimum?

Fixed before running (21 Nov 2026):
  data      1-D mixtures, n = 600, four families: k=3 equal sd, k=3 unequal sd, k=2 equal sd, k=2 unequal sd
  minima    all spurious minima with persistence >= 1e-3 * birth and no empty cluster (exact merge tree)
  dynamics  EMA update started AT the minimum (N_j = B p_j), constant alpha, M = 300 updates,
            alpha in {0.05,0.1,0.2,0.4,0.8} x B in {20,60,180} x sampling in {epochs, independent}, R = 40 runs
            plus M = 1200 at alpha = 0.2, B = 60 (both samplings)
  event     'down': Lloyd from the final centroids ends below the birth of the minimum
            'left': Lloyd from the final centroids ends at a different fixed point
  predictors (computed from data and tree only; nothing fitted to the dynamics)
            pers, birth, sum of cluster variances (yesterday's thermal loss),
            Lambda_frozen (whitened barrier at the saddle, statistics of the minimum),
            Lambda_segment (geometric action along the segment to the saddle),
            Lambda_exit (k=2 only: quasi-potential on a grid, exact exit action)
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et

SEED = 20261121
N = 600
ALPHAS = (0.05, 0.1, 0.2, 0.4, 0.8)
BS = (20, 60, 180)
M = 300
R = 40
FAMILIES = (('k3_equal', 3, 60), ('k3_unequal', 3, 60), ('k2_equal', 2, 40), ('k2_unequal', 2, 40))


def make(fam, k, rng):
    G = int(rng.integers(k + 1, k + 4)) if k == 3 else int(rng.integers(3, 5))
    gaps = rng.uniform(2.5, 7.0, G - 1)
    means = np.concatenate([[0], np.cumsum(gaps)])
    w = rng.dirichlet(np.full(G, 1.5)); w = np.maximum(w, 0.05); w /= w.sum()
    sd = rng.uniform(0.5, 1.5, G) if fam.endswith('unequal') else np.ones(G)
    comp = rng.choice(G, N, p=w)
    return np.sort(means[comp] + rng.normal(0, 1.0, N) * sd[comp])


def main():
    t0 = time.time()
    out = []
    for fi, (fam, k, nds) in enumerate(FAMILIES):
        for ds in range(nds):
            rng = np.random.default_rng([SEED, fi, ds])
            x = make(fam, k, rng); X = x[:, None]
            T = et.merge_tree_1d(x, k)
            for mi, bar in enumerate(T['bars']):
                if not np.isfinite(bar['death']) or bar['pers'] < 1e-3 * bar['birth'] or np.min(bar['counts']) < 1:
                    continue
                if bar['saddle'] is None or not np.all(np.isfinite(bar['saddle'])):
                    continue
                p = bar['counts'] / N; mu = bar['centroids']; var = bar['var']
                rec = dict(fam=fam, k=k, ds=ds, mi=mi, birth=bar['birth'], death=bar['death'], pers=bar['pers'],
                           p=p.tolist(), mu=mu.tolist(), var=var.tolist(), saddle=np.asarray(bar['saddle']).tolist(),
                           lam_frozen=et.lam_frozen(p, mu[:, None], var[:, None, None], np.asarray(bar['saddle'])[:, None]),
                           lam_segment=et.lam_segment(X, mu[:, None], np.asarray(bar['saddle'])[:, None]))
                if k == 2:
                    q = et.quasi_potential_k2_1d(x, mu, bar['birth'])
                    rec['lam_exit'] = q['lam_exit']; rec['exit'] = q['exit']
                cells = []
                settings = [(a, B, M) for a in ALPHAS for B in BS] + [(0.2, 60, 1200)]
                for si, (a, B, m) in enumerate(settings):
                    for mode in (0, 1):                      # 0 epochs (without replacement), 1 independent batches
                        r2 = np.random.default_rng([SEED, fi, ds, mi, si, mode])
                        C = et.ema_runs(X, mu[:, None], B * p, np.full(m, a), B, R, r2, replace=bool(mode))
                        Cf, L = et.lloyd_runs(X, C)
                        down = int(np.sum(L < bar['birth'] * (1 - 1e-7)))
                        left = int(np.sum(np.abs(L - bar['birth']) > 1e-9 * bar['birth']))
                        cells.append(dict(alpha=a, B=B, M=m, iid=mode, R=R, down=down, left=left))
                rec['cells'] = cells
                out.append(rec)
        print(fam, 'done: minima so far', len(out), f'{time.time()-t0:.0f}s', flush=True)
    json.dump(dict(seed=SEED, n=N, M=M, R=R, minima=out), open(os.path.join(HERE, 'probe6_results.json'), 'w'))
    print('minima', len(out), 'cells', sum(len(r['cells']) for r in out), f'{time.time()-t0:.0f}s')


if __name__ == '__main__':
    main()
