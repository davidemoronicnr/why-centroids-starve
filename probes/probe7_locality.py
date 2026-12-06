"""Probe 7 - locality: does the escape from a local trap depend on k ?

Fixed before running (21 Nov 2026):
  base      the 1-D, k=3 data sets of probe 6 (n0 = 600); the first 10 spurious minima for which probe 6
            (epoch sampling, B0 in {20, 60}) measured an escape fraction in [0.2, 0.8]; for each the setting
            (alpha, B0) closest to 0.5.  Fresh runs re-measure G = 1.
  replicas  G in {1, 2, 4, 8, 16} copies of the base data on a line, k = 3G, n = 600 G;
            copy 1 starts in the trap, the other copies in the optimal configuration of the base
            'far'    copies 100 apart (no interaction)             B = G B0   (epochs and independent batches)
            'chain'  copies 4 apart (neighbouring copies interact) B = G B0   (epochs)
            'fixedB' far copies, B = B0 for every G                (epochs)
  dynamics  EMA update, constant alpha, M = 300 updates, R = 100 runs, N_j = B p_j at the start
  event     after Lloyd, the loss of the points of copy 1 is below (start value - half the gap to the
            next lower minimum of the base landscape)
  predictions recorded for every G:
            r_old = persistence / thermal loss (20 Nov): global quantities
            x     = (W / 2 rho) * Lambda_segment, W = (2-alpha) B / alpha, Lambda in global normalisation
"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et
import probe6_temperature as p6

SEED = 2026112107
GS = (1, 2, 4, 8, 16)
R = 100; M = 300
NB = 10


def pick_bases():
    D = json.load(open(os.path.join(HERE, 'probe6_results.json')))
    out = []
    for m in D['minima']:
        if m['k'] != 3:
            continue
        best = None
        for c in m['cells']:
            if c['M'] != 300 or c['iid'] != 0 or c['B'] not in (20, 60):
                continue
            f = c['down'] / c['R']
            if 0.2 <= f <= 0.8 and (best is None or abs(f - 0.5) < abs(best[0] - 0.5)):
                best = (f, c['alpha'], c['B'])
        if best is not None:
            out.append((m, best))
        if len(out) >= NB:
            break
    return out


def local_loss(x1, C):
    return ((x1[None, :, None] - C[:, None, :]) ** 2).min(-1).mean(1)


def main():
    t0 = time.time()
    res = []
    for bi, (m, (f6, alpha, B0)) in enumerate(pick_bases()):
        fi = [f[0] for f in p6.FAMILIES].index(m['fam'])
        x = p6.make(m['fam'], 3, np.random.default_rng([p6.SEED, fi, m['ds']]))
        n0 = len(x)
        T = et.merge_tree_1d(x, 3)
        opt = T['bars'][0]['centroids']; trap = np.array(m['mu'])
        births = np.array([b['birth'] for b in T['bars']])
        lower = births[births < m['birth'] * (1 - 1e-9)]
        gap = m['birth'] - lower.max()
        rec = dict(fam=m['fam'], ds=m['ds'], mi=m['mi'], alpha=alpha, B0=B0, probe6_fraction=f6, birth=m['birth'],
                   pers=m['pers'], gap=gap, lam_segment=m['lam_segment'], series=[])
        span = x.max() - x.min()
        for layout, sep, scaleB, modes in (('far', 100.0, True, (0, 1)), ('chain', 4.0, True, (0,)), ('fixedB', 100.0, False, (0,))):
            for G in GS:
                if layout == 'fixedB' and G == 16:
                    continue
                shift = span + sep
                xs = np.concatenate([x - x.min() + g * shift for g in range(G)])
                C0 = np.concatenate([(trap if g == 0 else opt) - x.min() + g * shift for g in range(G)])
                P1, P2 = et._prefix(xs)
                Cst, Lst = et.lloyd_1d(xs, P1, P2, C0[None, :])            # exact fixed point of the whole chain
                Cst = Cst[0]
                x1 = xs[:n0]
                L1 = float(local_loss(x1, Cst[None, :])[0])
                # statistics of the start configuration
                idx = np.searchsorted(xs, (Cst[:-1] + Cst[1:]) / 2)
                l = np.concatenate([[0], idx]); r = np.concatenate([idx, [len(xs)]])
                cnt = (r - l).astype(float); p = cnt / len(xs)
                var = np.array([xs[a:b].var() if b > a else 0.0 for a, b in zip(l, r)])
                B = B0 * G if scaleB else B0
                n = len(xs)
                W = (2 - alpha) * B / alpha
                Eth = alpha / (2 - alpha) * (1 - B / n) * var.sum() / B
                for iid in modes:
                    rng = np.random.default_rng([SEED, bi, GS.index(G), iid, ('far', 'chain', 'fixedB').index(layout)])
                    C = et.ema_runs_1d(xs, Cst, B * p, np.full(M, alpha), B, R, rng, replace=bool(iid))
                    Cf, _ = et.lloyd_1d(xs, P1, P2, C)
                    Lf = local_loss(x1, Cf)
                    esc = int(np.sum(Lf < L1 - 0.5 * gap))
                    rho = 1.0 if iid else et.rho_epoch(alpha, max(n // B, 1), B / n)
                    rec['series'].append(dict(layout=layout, G=G, k=3 * G, n=n, B=B, iid=iid, R=R, escapes=esc,
                                              start_local_loss=L1, trap_shift=float(np.max(np.abs(Cst[:3] - C0[:3]))),
                                              r_old=(m['pers'] / G) / Eth, x=W / (2 * rho) * m['lam_segment'] / G, rho=rho))
        res.append(rec)
        print(bi, m['fam'], m['ds'], f'alpha {alpha} B0 {B0} probe6 {f6:.2f}', f'{time.time()-t0:.0f}s', flush=True)
    json.dump(dict(seed=SEED, R=R, M=M, bases=res), open(os.path.join(HERE, 'probe7_results.json'), 'w'))


if __name__ == '__main__':
    main()
