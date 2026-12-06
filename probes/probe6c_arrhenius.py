"""Probe 6c - Arrhenius test of the window picture where the exit action is computable exactly.

Fixed before running (21 Nov 2026, after probe 6 showed that 'ends below the birth at the end
of the run' is not a first-passage event and that the coarse grid was too coarse):
  data      1-D mixtures, n = 2000, k = 2 (3 or 4 blobs; family A: equal sd, family B: sd in [0.5,1.5])
  minima    the first 12 spurious minima per family with exit action Lambda_exit in [0.003, 0.1]
            (Lambda_exit = quasi-potential on a 400 x 400 grid of a box around minimum and saddle)
  dynamics  EMA update from the minimum, constant alpha in {0.1, 0.3};
            B chosen so that x = (W/2) Lambda_exit = 2, 3, 4, 5, 6, 7.5 with W = (2-alpha)B/alpha (10 <= B <= 1000);
            sampling: independent batches and shuffled epochs; R = 200 runs, M = 400 updates
  event     first update after which Lloyd from the current centroids ends below the birth (checked every update)
  analysis  rate = exits after a burn-in of 3/alpha updates / time at risk; Poisson regression
            log rate = c - (Lambda_fit/2) W   per (minimum, alpha, sampling); compare Lambda_fit with
            Lambda_exit, Lambda_segment, Lambda_frozen, persistence/birth.
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et

SEED = 2026112103
N = 2000; R = 200; M = 400
ALPHAS = (0.1, 0.3)
XT = (2.0, 3.0, 4.0, 5.0, 6.0, 7.5)
PER_FAMILY = 12


def make(fam, rng):
    G = int(rng.integers(3, 5))
    gaps = rng.uniform(2.5, 7.0, G - 1)
    means = np.concatenate([[0], np.cumsum(gaps)])
    w = rng.dirichlet(np.full(G, 1.5)); w = np.maximum(w, 0.05); w /= w.sum()
    sd = rng.uniform(0.5, 1.5, G) if fam == 'B' else np.ones(G)
    comp = rng.choice(G, N, p=w)
    return np.sort(means[comp] + rng.normal(0, 1.0, N) * sd[comp])


def main(which):
    t0 = time.time()
    fi = 'AB'.index(which)
    out = []; ds = 0; scanned = 0
    while len(out) < PER_FAMILY and ds < 400:
        rng = np.random.default_rng([SEED, fi, ds]); x = make(which, rng); ds += 1
        T = et.merge_tree_1d(x, 2)
        for mi, bar in enumerate(T['bars']):
            if len(out) >= PER_FAMILY:
                break
            if not np.isfinite(bar['death']) or bar['pers'] < 1e-5 * bar['birth'] or np.min(bar['counts']) < 20:
                continue
            if bar['saddle'] is None or not np.all(np.isfinite(bar['saddle'])):
                continue
            scanned += 1
            mu = bar['centroids']; p = bar['counts'] / N; var = bar['var']; sad = np.asarray(bar['saddle'])
            q = et.quasi_potential_box(x, mu, bar['birth'], sad, G=400)
            lam = q['lam_exit']
            if not (0.003 <= lam <= 0.1) or q['touches_border']:
                continue
            rec = dict(fam=which, ds=ds - 1, mi=mi, birth=bar['birth'], death=bar['death'], pers=bar['pers'],
                       p=p.tolist(), mu=mu.tolist(), var=var.tolist(), saddle=sad.tolist(), exit=q['exit'],
                       lam_exit=lam, lam_frozen=et.lam_frozen(p, mu[:, None], var[:, None, None], sad[:, None]),
                       lam_segment=et.lam_segment(x[:, None], mu[:, None], sad[:, None]), cells=[])
            for ai, a in enumerate(ALPHAS):
                for xi, xt in enumerate(XT):
                    B = int(round(2 * xt * a / ((2 - a) * lam)))
                    if B < 10 or B > 1000:
                        continue
                    for mode in (1, 0):                       # 1 independent batches, 0 shuffled epochs
                        r2 = np.random.default_rng([SEED, fi, ds - 1, mi, ai, xi, mode])
                        fp = et.first_passage_1d(x, mu, p, a, B, M, R, r2, bar['birth'], replace=bool(mode))
                        t_burn = int(np.ceil(3 / a))
                        ev = int(np.sum((fp > t_burn) & (fp <= M)))
                        risk = int(np.sum(np.clip(np.minimum(fp, M) - t_burn, 0, None)))
                        rec['cells'].append(dict(alpha=a, B=B, iid=mode, events=ev, risk=risk, early=int(np.sum(fp <= t_burn)),
                                                 exits=int(np.sum(fp <= M))))
            out.append(rec)
            print(which, len(out), f'ds {ds-1} lam_exit {lam:.4f} seg {rec["lam_segment"]:.4f} frozen {rec["lam_frozen"]:.4f} cells {len(rec["cells"])} {time.time()-t0:.0f}s', flush=True)
    json.dump(dict(seed=SEED, n=N, R=R, M=M, family=which, datasets_scanned=ds, minima_scanned=scanned, minima=out),
              open(os.path.join(HERE, f'probe6c_results_{which}.json'), 'w'))
    print('done', which, len(out), f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
