"""Probe 11 - does Hartigan's weighting of the assignment cost remove the starvation of probe 10?

Fixed before running (22 Nov 2026), from Davide's specification of the toy version of S-H (AT_SCALE_PLAN.md, entry
of 22 Nov) and section 1.5 of bibliography/RELATED_WORK.md. Not a result about real embeddings (rule 7).

Setup: exactly the one-blob setup of probes/probe10_starvation.py, restricted to d = 8, 32, 128. One isotropic
Gaussian blob of n0 = 2,000 points in R^d, k = 2 centroids started at two random points of the blob; the EMA update
with constant alpha in {0.5, 0.2} and batch B in {8, 16, 64} (4 to 32 points per centroid per batch), shuffled
epochs, 100 updates, no revival, initial masses 1e-10; R = 300 runs per cell. Same seeds as probe 10: data and starts
from default_rng([SEED, di]) with di the index of d in probe 10's list (2, 8, 32, 128), so di = 1, 2, 3; the shuffles
of cell (d, alpha, B) from default_rng([SEED, di, ai, bi]). The three rules see the same shuffles.

The EMA dynamics are those of emeans_theory.ema_runs (copied below, without the branches probe 10 did not use), with
the assignment rule as the only change:
  L       nearest centroid, argmin_j |x - c_j|^2: must reproduce probe 10 cell by cell (checked against
          probes/probe10_results.json)
  H-eff   argmin_j w_j |x - c_j|^2 with w_j = m_j / (m_j + 1), m_j the effective number of points behind c_j:
          Q_j <- (1 - alpha)^2 Q_j + alpha^2 n_j is tracked next to N_j <- (1 - alpha) N_j + alpha n_j, and
          m_j = N_j^2 / Q_j (Kish's effective size of the weighted mean; at stationarity ((2 - alpha)/alpha) N_j,
          the window W p_j), with the floor m_j >= 1. Q_j starts at N_j^2, so that a starting centroid, which is one
          point, has m_j = 1.
  H-cnt   the same with the decayed count N_j in place of m_j: w_j = N_j / (N_j + 1), with the same floor N_j >= 1
          (my reading of "the same with N_j in place of m_j": the floor is part of the rule).
Why: a centroid that is the mean of m points of a cluster is, in expectation, farther from a fresh point of the
cluster by tr(Sigma)/m in squared distance; m/(m + 1) |x - c|^2 has expectation tr(Sigma) whatever m (Hartigan's
factor). Under L the better-averaged centroid wins more points, averages more, and wins more: the starvation of
section 7.1 of EXPLAINING_EMEANS.md. Under H-eff that drift is removed at first order; H-cnt over-corrects by the
factor (2 - alpha)/alpha and favours the lighter centroid. [derived]
Numerical guard, as in ema_runs: a mass that falls below 1e-12 is reset to 1e-10 with the centroid unchanged; Q_j is
then rescaled so that m_j is unchanged.

Outcomes, as in probe 10: the share of the blob held by the lighter centroid at the end, by exact nearest-centroid
assignment of the 2,000 points to the final centroids, for every rule; "starved" = that share below 0.05. Per cell and
rule: the percentage of starved runs, and the distribution of the final shares (quantiles 5, 25, 50, 75, 95 %, and a
histogram in ten bins of width 0.05 on [0, 0.5]).

Predictions (Davide's, 22 Nov), and how they are evaluated:
  P1  H-eff starves in at most a fifth as many runs as L, in every cell where L starves in at least half of the runs
      (probe 10: d = 32 with (alpha, B) = (0.5, 8), (0.5, 16), (0.2, 8); d = 128 with (0.5, 8), (0.5, 16), (0.5, 64),
      (0.2, 8), (0.2, 16)).
  P2  H-cnt does not starve (it over-corrects by the factor (2 - alpha)/alpha). Evaluated as: at most 1 % of the
      runs (3 of 300) starved in every cell; the literal "none" is reported too.
  Kill  H-eff starves in at least half as many runs as L in a cell where L starves in 80 % or more (d = 32:
      (0.5, 8), (0.5, 16); d = 128: (0.5, 8), (0.5, 16), (0.2, 8), (0.2, 16)): then the bias is not the driver.
      Evaluated cell by cell; the verdict is "killed" if it happens in any of these cells.
  Check  L equals probe 10's stored median share and starved fraction in every cell.

Outputs (never written over): results/2026-11-22_probe11_hartigan/probe11_results.json (per cell and rule: the
summaries and the 300 final shares), probe11_analysis.txt (the printed analysis), environment.txt.

Run:  python probes/probe11_hartigan.py
"""
import json
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUTDIR = os.path.join(ROOT, 'results', '2026-11-22_probe11_hartigan')

SEED = 2026112113                       # probe 10's seed
N0, R, M = 2000, 300, 100
DIMS_P10 = (2, 8, 32, 128)              # probe 10's list: di is the index in it
DIMS = (8, 32, 128)
ALPHAS = (0.5, 0.2)
BATCHES = (8, 16, 64)
RULES = ('L', 'H-eff', 'H-cnt')


def min_share(X, C):
    """probe 10's outcome: the share of the lighter centroid under nearest-centroid assignment."""
    out = np.empty(len(C))
    for s in range(0, len(C), 50):
        a = ((X[None, :, None, :] - C[s:s + 50, None, :, :]) ** 2).sum(-1).argmin(-1)
        f = a.mean(1); out[s:s + 50] = np.minimum(f, 1 - f)
    return out


def ema_runs_rule(X, C0, N0_, alphas, B, R_, rng, rule):
    """emeans_theory.ema_runs (no revival, shuffled epochs) with the assignment rule as a parameter."""
    X = np.asarray(X, float); n, d = X.shape
    C0 = np.broadcast_to(np.asarray(C0, float), (R_,) + np.shape(C0)[-2:]).copy()
    k = C0.shape[1]
    N = np.broadcast_to(np.asarray(N0_, float), (R_, k)).copy()
    Q = N * N                                       # Kish: a starting centroid is one point (m = 1)
    S = N[..., None] * C0
    last = C0.copy()
    Mn = len(alphas); t = 0
    per_epoch = max(n // B, 1)
    ar = np.arange(k)
    while t < Mn:
        perm = np.argsort(rng.random((R_, n)), axis=1)[:, :per_epoch * B].reshape(R_, per_epoch, B)
        for b in range(per_epoch):
            if t >= Mn:
                break
            ok = N > 1e-12
            C = np.where(ok[..., None], S / np.maximum(N, 1e-300)[..., None], last); last = C
            xb = X[perm[:, b, :]]
            d2 = ((xb[:, :, None, :] - C[:, None, :, :]) ** 2).sum(-1)
            if rule == 'L':
                a = d2.argmin(-1)
            else:
                m = np.maximum(N * N / Q, 1.0) if rule == 'H-eff' else np.maximum(N, 1.0)
                a = (d2 * (m / (m + 1.0))[:, None, :]).argmin(-1)
            oh = (a[..., None] == ar).astype(float)
            nb = oh.sum(1)
            sb = np.einsum('rbk,rbd->rkd', oh, xb)
            al = alphas[t]
            N = (1 - al) * N + al * nb
            S = (1 - al) * S + al * sb
            Q = (1 - al) ** 2 * Q + al ** 2 * nb
            dead0 = N <= 1e-12
            if dead0.any():
                m_keep = N[dead0] ** 2 / Q[dead0]
                N[dead0] = 1e-10; S[dead0] = 1e-10 * C[dead0]
                Q[dead0] = 1e-20 / m_keep
            t += 1
    ok = N > 1e-12
    return np.where(ok[..., None], S / np.maximum(N, 1e-300)[..., None], last)


def main():
    if os.path.exists(OUTDIR):
        sys.exit(f"{OUTDIR} exists and is not overwritten")
    os.makedirs(OUTDIR)
    p10 = {(r['d'], r['alpha'], r['B']): r for r in json.load(open(os.path.join(HERE, 'probe10_results.json')))}
    lines, res = [], []

    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)

    t0 = time.time()
    P("Probe 11: one Gaussian blob, n0 = 2000, two centroids started on two of its points; 300 runs, 100 updates, no revival")
    P("starved = the lighter centroid ends with less than 5 % of the blob (nearest-centroid assignment at the end)")
    P(f"{'d':>4} {'alpha':>6} {'B':>3} | {'L: starved, median':>19} {'probe 10':>15} | {'H-eff: starved, median':>23} | "
      f"{'H-cnt: starved, median':>23}")
    for d in DIMS:
        di = DIMS_P10.index(d)
        rng = np.random.default_rng([SEED, di])
        X = rng.normal(0, 1, (N0, d))
        C0 = X[np.stack([rng.choice(N0, 2, replace=False) for _ in range(R)])]
        for ai, alpha in enumerate(ALPHAS):
            for bi, B in enumerate(BATCHES):
                cell = {}
                for rule in RULES:
                    C = ema_runs_rule(X, C0, np.full((R, 2), 1e-10), np.full(M, alpha), B, R,
                                      np.random.default_rng([SEED, di, ai, bi]), rule)
                    s = min_share(X, C)
                    hist = np.histogram(s, bins=np.linspace(0, 0.5, 11))[0]
                    cell[rule] = dict(starved=float(np.mean(s < 0.05)), median=float(np.median(s)),
                                      quantiles={q: float(np.quantile(s, q / 100)) for q in (5, 25, 50, 75, 95)},
                                      hist=hist.tolist(), shares=[round(float(v), 6) for v in s])
                ref = p10[(d, alpha, B)]
                same = (cell['L']['median'] == ref['median']) and (cell['L']['starved'] == ref['starved'])
                res.append(dict(d=d, alpha=alpha, B=B, points_per_centroid_per_batch=B / 2, rules=cell,
                                probe10=dict(median=ref['median'], starved=ref['starved']), L_reproduces_probe10=same))
                L, He, Hc = cell['L'], cell['H-eff'], cell['H-cnt']
                P(f"{d:>4} {alpha:>6} {B:>3} | {100 * L['starved']:6.1f}%, {L['median']:.3f}      "
                  f"{100 * ref['starved']:5.1f}%, {ref['median']:.3f}{'' if same else ' DIFF'} | "
                  f"{100 * He['starved']:10.1f}%, {He['median']:.3f} | {100 * Hc['starved']:10.1f}%, {Hc['median']:.3f}")
    P()
    P("Distribution of the final share of the lighter centroid: quantiles 5 / 25 / 50 / 75 / 95 %")
    for r in res:
        P(f"  d = {r['d']:>3}, alpha = {r['alpha']}, B = {r['B']:>2}: " + '   '.join(
            f"{rule} " + ' '.join(f"{r['rules'][rule]['quantiles'][q]:.3f}" for q in (5, 25, 50, 75, 95)) for rule in RULES))
    P()
    P("Histogram of the final share (ten bins of width 0.05 from 0 to 0.5; counts of 300 runs)")
    for r in res:
        P(f"  d = {r['d']:>3}, alpha = {r['alpha']}, B = {r['B']:>2}: " + '   '.join(
            f"{rule} [{' '.join(f'{c:>3}' for c in r['rules'][rule]['hist'])}]" for rule in RULES))
    P()
    check = all(r['L_reproduces_probe10'] for r in res)
    P(f"Check: L reproduces probe 10 (median share and starved fraction) in every cell: {check}")
    p1 = [r for r in res if r['rules']['L']['starved'] >= 0.5]
    ok1 = all(r['rules']['H-eff']['starved'] <= r['rules']['L']['starved'] / 5 for r in p1)
    P(f"P1  H-eff at most a fifth of L where L starves in at least half of the runs ({len(p1)} cells): "
      + '; '.join(f"d={r['d']} a={r['alpha']} B={r['B']}: {100 * r['rules']['H-eff']['starved']:.1f}% vs "
                  f"{100 * r['rules']['L']['starved']:.1f}%" for r in p1) + f" -> {'HOLDS' if ok1 else 'FAILS'}")
    worst = max(r['rules']['H-cnt']['starved'] for r in res)
    P(f"P2  H-cnt starves in at most 1 % of the runs in every cell: largest {100 * worst:.1f}% -> "
      f"{'HOLDS' if worst <= 0.01 else 'FAILS'} (literally none in every cell: {worst == 0})")
    kc = [r for r in res if r['rules']['L']['starved'] >= 0.8]
    killed = [r for r in kc if r['rules']['H-eff']['starved'] >= r['rules']['L']['starved'] / 2]
    P(f"Kill  H-eff at least half of L where L starves in 80 % or more ({len(kc)} cells): "
      + (f"in {len(killed)} cells: " + '; '.join(f"d={r['d']} a={r['alpha']} B={r['B']}" for r in killed)
         if killed else "in none") + f" -> {'KILLED' if killed else 'not killed'}")
    P(f"({time.time() - t0:.0f} s)")
    json.dump(dict(seed=SEED, n0=N0, R=R, M=M, cells=res), open(os.path.join(OUTDIR, 'probe11_results.json'), 'x'))
    open(os.path.join(OUTDIR, 'probe11_analysis.txt'), 'x').write('\n'.join(lines) + '\n')
    open(os.path.join(OUTDIR, 'environment.txt'), 'x').write(
        f"python {platform.python_version()}, numpy {np.__version__}; faiss not used; run on {platform.node()} "
        f"({time.strftime('%Y-%m-%d %H:%M')})\n")


if __name__ == '__main__':
    main()
