"""Probe 8b, part 1 - reheating Lloyd's stuck solutions on two layouts while the spacing D varies.

Fixed before running (21 Nov 2026):
  layouts   line5 and square5 (k = 5), n = 6000, spacing D in {4.5, 5, 5.5, 6, 6.5, 7, 8}
  step 1    Lloyd from 200 random starts; a run is stuck when its centroids-per-blob vector is not (1,1,1,1,1)
  step 2    every stuck solution is the start of an EMA run (N_j = B p_j): B = 256, 25 epochs, alpha0 from the
            published law, cosine to 0.1 alpha0, NO revival; shuffled epochs and independent batches
            -> fraction healed (centroids-per-blob (1,1,1,1,1) after a final Lloyd)
  step 3    for up to 8 stuck solutions per data set: action along the straight segment to the matched optimum
            up to the first point from which Lloyd ends at least 10% of the way down to the best loss
            (an upper bound of the exit action; micro-minima next to the trap do not count)
  also      the same EMA schedule from the 200 random starts (as in probe 8), for reference
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et, toy2d

SEED = 2026112109
N = 6000; R = 200; B = 256; T = 25
DS = (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 8.0)


def fractions(X, C):
    a = ((X[None, :, None, :] - C[:, None, :, :]) ** 2).sum(-1).argmin(-1)
    return (a[..., None] == np.arange(C.shape[1])).mean(1)


def exit_action_segment(X, C0, C1, L0, best, nscan=50):
    """Action along the straight segment C0 -> C1 up to the first point from which Lloyd ends at
    least 10% of the way down from the trap to the best loss (a macroscopic exit: micro-minima
    next to the trap do not count)."""
    thr = L0 - 0.1 * (L0 - best)
    ss = np.linspace(0, 1, nscan + 1)[1:]
    Cs = C0[None] + ss[:, None, None] * (C1 - C0)[None]
    _, L = et.lloyd_runs(X, Cs)
    ok = L < thr
    if not ok.any():
        return float('inf'), float('nan')
    i = int(np.argmax(ok)); lo, hi = (ss[i - 1] if i > 0 else 0.0), ss[i]
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        _, Lm = et.lloyd_runs(X, (C0 + mid * (C1 - C0))[None])
        if Lm[0] < thr:
            hi = mid
        else:
            lo = mid
    return et.lam_segment(X, C0, C0 + hi * (C1 - C0), nseg=max(40, int(400 * hi))), float(hi)


def heal(X, C0, alphas, rng, replace, centres, target):
    Rr = len(C0)
    N0 = B * fractions(X, C0)
    C = et.ema_runs(X, C0, N0, alphas, B, Rr, rng, revive=False, replace=replace)
    Cp, Lp = et.lloyd_runs(X, C)
    occ = toy2d.occupancy(Cp, centres)
    return int(np.sum((occ == target).all(1)))


def main(name):
    t0 = time.time()
    li = ('line5', 'square5').index(name)
    out = []
    for di, D in enumerate(DS):
        rng = np.random.default_rng([SEED, li, di])
        X, comp, k = toy2d.sample(name, N, rng, D)
        centres = toy2d.layout(name, D)[0]
        C0 = X[np.stack([rng.choice(N, k, replace=False) for _ in range(R)])]
        Cl, Ll = et.lloyd_runs(X, C0)
        occ = toy2d.occupancy(Cl, centres); target = np.ones(k, int)
        stuck = ~(occ == target).all(1)
        best = Ll.min(); Copt = Cl[Ll.argmin()]
        a0 = et.law_alpha(k, B, N, T); M = T * (N // B); alphas = et.cosine(a0, M)
        rec = dict(layout=name, D=D, k=k, lloyd_stuck=int(stuck.sum()), best=float(best), alpha0=a0, M=M)
        # EMA from the random starts (no revival), epochs
        r2 = np.random.default_rng([SEED, li, di, 1])
        C = et.ema_runs(X, C0, np.full((R, k), 1e-10), alphas, B, R, r2, revive=False)
        Cp, Lp = et.lloyd_runs(X, C)
        rec['ema_stuck'] = int(np.sum(~(toy2d.occupancy(Cp, centres) == target).all(1)))
        if stuck.sum() > 0:
            Cs = Cl[stuck]
            rec['healed_epochs'] = heal(X, Cs, alphas, np.random.default_rng([SEED, li, di, 2]), False, centres, target)
            rec['healed_iid'] = heal(X, Cs, alphas, np.random.default_rng([SEED, li, di, 3]), True, centres, target)
            lam = []; ratio = []; frac = []
            for j in range(min(8, len(Cs))):
                d2 = ((Cs[j][:, None, :] - Copt[None, :, :]) ** 2).sum(-1)
                rr, cc = linear_sum_assignment(d2)
                tgt = np.empty_like(Copt); tgt[rr] = Copt[cc]
                L0 = float(et.loss_runs(X, Cs[j][None])[0])
                la, s = exit_action_segment(X, Cs[j], tgt, L0, best)
                lam.append(la); ratio.append(L0 / best); frac.append(s)
            rec['lam_segment'] = lam; rec['trap_loss_over_best'] = ratio; rec['exit_fraction_of_segment'] = frac
        out.append(rec)
        print(name, D, {k_: (v if not isinstance(v, list) else np.round(v, 4).tolist()) for k_, v in rec.items() if k_ not in ('layout',)}, f'{time.time()-t0:.0f}s', flush=True)
    json.dump(out, open(os.path.join(HERE, f'probe8b_results_{name}.json'), 'w'))


if __name__ == '__main__':
    main(sys.argv[1])
