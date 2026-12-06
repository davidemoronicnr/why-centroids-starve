"""Analysis of probe 8c: exponent and prefactor of a 2-D trap, and prediction of the schedule outcome."""
import os, sys, json
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)
D8c = json.load(open(os.path.join(HERE, 'probe8c_results.json')))
part1 = {r['D']: r for r in json.load(open(os.path.join(HERE, 'probe8b_results_line5.json')))}
n = 6000; B0 = 256; T = 25

def fit(cells, use_rho=True, common=True):
    """rate = kappa * alpha * exp(-(W/(2 rho)) * Lam); returns (log kappa, Lam, se of Lam)."""
    ev = np.array([c['events'] for c in cells], float); risk = np.array([c['risk'] for c in cells], float)
    al = np.array([c['alpha'] for c in cells]); Bv = np.array([c['B'] for c in cells])
    rho = np.array([1.0 if (c['iid'] or not use_rho) else et.rho_epoch(c['alpha'], max(n // c['B'], 1), c['B'] / n) for c in cells])
    w = (2 - al) * Bv / al / (2 * rho)
    ok = risk > 0
    def f(t):
        mu = risk[ok] * al[ok] * np.exp(np.clip(t[0] - t[1] * w[ok], -60, 20))
        return float(np.sum(mu - ev[ok] * np.log(np.maximum(mu, 1e-300))))
    best = None
    for c0 in (-3, -1, 1):
        for s0 in (0.005, 0.02, 0.08):
            r = minimize(f, [c0, s0], method='Nelder-Mead', options=dict(xatol=1e-9, fatol=1e-11, maxiter=6000))
            if best is None or r.fun < best.fun:
                best = r
    c, s = best.x
    mu = risk[ok] * al[ok] * np.exp(c - s * w[ok])
    I = np.array([[mu.sum(), -(mu * w[ok]).sum()], [-(mu * w[ok]).sum(), (mu * w[ok] ** 2).sum()]])
    return c, s, float(np.sqrt(np.linalg.inv(I)[1, 1]))

def predict(kappa, lam, a0, iid, extra=1.0):
    M = T * (n // B0); al = et.cosine(a0, M)
    tot = 0.0
    for a in al:
        rho = 1.0 if iid else et.rho_epoch(a, n // B0, B0 / n)
        tot += kappa * a * np.exp(-(2 - a) * B0 / a / (2 * rho) * lam * extra)
    return 1 - np.exp(-tot)

P("line5 layout (five blobs on a line, lighter middle blob, k = 5, n = 6000): the most frequent stuck solution of Lloyd")
P("constant-window measurements: rate = kappa * alpha * exp(-(W/2) * Lambda)   [W = (2-alpha) B / alpha]")
for r in D8c:
    D = r['D']
    P(f"\nD = {D}: trap {r['occ']} (loss {r['trap_loss']/r['best']:.2f} x best), {r['trap_count']} of the {r['stuck']} stuck Lloyd runs end exactly there")
    P("   alpha  sampling   B (exits out of 200 runs within 300 updates)")
    for a in (0.3, 0.8):
        for iid in (1, 0):
            cs = [c for c in r['cells'] if c['alpha'] == a and c['iid'] == iid]
            if cs:
                P(f"   {a:<6} {'indep.' if iid else 'epochs':<9} " + '  '.join(f"{c['B']}: {c['events'] + c['early']}" for c in cs))
    ci = [c for c in r['cells'] if c['iid'] == 1]
    c_all, lam_all, se_all = fit(ci)
    c3, lam3, se3 = fit([c for c in ci if c['alpha'] == 0.3]); c8, lam8, se8 = fit([c for c in ci if c['alpha'] == 0.8])
    ce = [c for c in r['cells'] if c['iid'] == 0]
    ce_, lam_e, se_e = fit(ce, use_rho=True); cn_, lam_n, se_n = fit(ce, use_rho=False)
    P(f"   independent batches, both alpha:  Lambda = {lam_all:.4f} +- {se_all:.4f}, kappa = {np.exp(c_all):.3f}")
    P(f"      alpha = 0.3 alone: Lambda = {lam3:.4f} +- {se3:.4f}, kappa = {np.exp(c3):.3f};   alpha = 0.8 alone: Lambda = {lam8:.4f} +- {se8:.4f}, kappa = {np.exp(c8):.3f}")
    P(f"   shuffled epochs (alpha = 0.8): Lambda = {lam_e:.4f} +- {se_e:.4f} with the window W/rho ({lam_e/lam8:.2f} x the independent value); {lam_n:.4f} with the nominal window ({lam_n/lam8:.2f} x)")
    seg = np.array(part1[D]['lam_segment']); seg = seg[np.isfinite(seg)]
    P(f"   upper bound from the straight segment (probe 8b, up to 8 stuck solutions): median {np.median(seg):.4f}, range {seg.min():.4f}-{seg.max():.4f}")
    a0 = part1[D]['alpha0']
    W0 = (2 - a0) * B0 / a0
    obs_i = part1[D]['healed_iid'] / part1[D]['lloyd_stuck']; obs_e = part1[D]['healed_epochs'] / part1[D]['lloyd_stuck']
    pi = predict(np.exp(c_all), lam_all, a0, True)
    pe = predict(np.exp(c_all), lam_all, a0, False); pe2 = predict(np.exp(c_all), lam_all, a0, False, extra=lam_e / lam8)
    P(f"   schedule of probe 8b (alpha0 = {a0:.2f}, B = 256, cosine, 575 updates; peak window {W0:.0f} points, exponent at the peak (W0/2) Lambda = {W0/2*lam_all:.2f})")
    P(f"      healed, independent batches: predicted {100*pi:.0f}%   observed {100*obs_i:.0f}% ({part1[D]['healed_iid']}/{part1[D]['lloyd_stuck']})")
    P(f"      healed, shuffled epochs:     predicted {100*pe:.0f}% with W/rho, {100*pe2:.0f}% with the measured epoch factor;   observed {100*obs_e:.0f}% ({part1[D]['healed_epochs']}/{part1[D]['lloyd_stuck']})")
open(os.path.join(HERE, 'probe8c_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
