"""Analysis of probe 6: which predictor collapses the escape data?"""
import os, sys, json
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et

D = json.load(open(os.path.join(HERE, 'probe6_results.json')))
n = D['n']
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)

rows = []
for i, m in enumerate(D['minima']):
    for c in m['cells']:
        a, B, M, iid = c['alpha'], c['B'], c['M'], c['iid']
        Pn = max(n // B, 1)
        W = (2 - a) * B / a
        ra = 1.0 if iid else et.rho_epoch(a, Pn, B / n)
        rm = 1.0 if iid else et.rho_epoch(a, Pn, B / n, q='max')
        Eth = a / (2 - a) * (1 - B / n) * sum(m['var']) / B
        rows.append(dict(i=i, fam=m['fam'], k=m['k'], alpha=a, B=B, M=M, iid=iid, R=c['R'], down=c['down'], left=c['left'],
                         W=W, rho=ra, rhomax=rm, r_old=m['pers'] / Eth,
                         F=m['pers'] / m['birth'], fr=m['lam_frozen'], seg=m['lam_segment'], ex=m.get('lam_exit', np.nan)))
keys = rows[0].keys()
T = {k: np.array([r[k] for r in rows]) for k in keys}
main = T['M'] == 300
P(f"minima: {len(D['minima'])}  " + ', '.join(f"{f}: {sum(1 for m in D['minima'] if m['fam']==f)}" for f in ('k3_equal','k3_unequal','k2_equal','k2_unequal')))
P(f"cells (M=300): {int(main.sum())}, runs: {int(T['R'][main].sum())}; overall escape fraction (down): {T['down'][main].sum()/T['R'][main].sum():.3f}; left the basin: {T['left'][main].sum()/T['R'][main].sum():.3f}")
pers = np.array([m['pers'] / m['birth'] for m in D['minima']])
P(f"persistence / birth: min {pers.min():.4f}, median {np.median(pers):.3f}, max {pers.max():.3f}")
lf = np.array([m['lam_frozen'] for m in D['minima']]); ls = np.array([m['lam_segment'] for m in D['minima']])
P(f"Lambda_frozen / (pers/birth): median {np.median(lf/pers):.2f} (quartiles {np.percentile(lf/pers,25):.2f}-{np.percentile(lf/pers,75):.2f}); "
  f"Lambda_segment / (pers/birth): median {np.median(ls/pers):.2f} (quartiles {np.percentile(ls/pers,25):.2f}-{np.percentile(ls/pers,75):.2f})")
k2 = [m for m in D['minima'] if m['k'] == 2]
if k2:
    P("k=2 minima: Lambda_exit (grid quasi-potential) / Lambda_segment / Lambda_frozen / pers/birth")
    for m in k2:
        P(f"   {m['fam']:<11} ds {m['ds']:<3} exit {m['lam_exit']:.4f}  segment {m['lam_segment']:.4f}  frozen {m['lam_frozen']:.4f}  pers/birth {m['pers']/m['birth']:.4f}")

def nll_binom(p, y, R):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (R - y) * np.log(1 - p)).sum()

def fit_cloglog(x, la, y, R, offset=True):
    # P = 1 - exp(-exp(a + log(alpha M) - b x))  (offset) or with a free coefficient c on log(alpha M)
    def f(t):
        eta = t[0] + (1.0 if offset else t[2]) * la - t[1] * x
        return nll_binom(1 - np.exp(-np.exp(np.clip(eta, -50, 5))), y, R)
    best = None
    for a0 in (-2, 0, 2):
        for b0 in (0.3, 1.0, 3.0):
            r = minimize(f, [a0, b0] + ([] if offset else [1.0]), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
    return best

def fit_logistic(x, y, R):
    lx = np.log(np.maximum(x, 1e-12))
    def f(t):
        return nll_binom(1 / (1 + np.exp(-t[1] * (t[0] - lx))), y, R)
    best = None
    for a0 in (-3, -1, 0, 1, 3):
        r = minimize(f, [a0, 1.5], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-9, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return best

def report(sel, title, with_exit=False):
    y, R = T['down'][sel], T['R'][sel]
    tot = R.sum()
    p0 = y.sum() / tot
    P(f"\n{title}: {int(sel.sum())} cells, {int(tot)} runs, escape fraction {p0:.3f}")
    P(f"   constant model: NLL/run {nll_binom(np.full(len(y), p0), y, R)/tot:.4f}")
    la = np.log(T['alpha'][sel] * T['M'][sel])
    P("   predictor                                   logistic(log x): NLL/run  half-escape at   | cloglog a+log(alpha M)-b x: NLL/run   b")
    cands = [('r_old = persistence / thermal loss (20 Nov)', T['r_old'][sel]),
             ('(W/2) pers/birth', T['W'][sel] / 2 * T['F'][sel]),
             ('(W/2rho) pers/birth', T['W'][sel] / (2 * T['rho'][sel]) * T['F'][sel]),
             ('(W/2) Lambda_frozen', T['W'][sel] / 2 * T['fr'][sel]),
             ('(W/2rho) Lambda_frozen', T['W'][sel] / (2 * T['rho'][sel]) * T['fr'][sel]),
             ('(W/2) Lambda_segment', T['W'][sel] / 2 * T['seg'][sel]),
             ('(W/2rho) Lambda_segment', T['W'][sel] / (2 * T['rho'][sel]) * T['seg'][sel]),
             ('(W/2rho_max) Lambda_segment', T['W'][sel] / (2 * T['rhomax'][sel]) * T['seg'][sel])]
    if with_exit:
        cands += [('(W/2) Lambda_exit', T['W'][sel] / 2 * T['ex'][sel]),
                  ('(W/2rho) Lambda_exit', T['W'][sel] / (2 * T['rho'][sel]) * T['ex'][sel]),
                  ('(W/2rho_max) Lambda_exit', T['W'][sel] / (2 * T['rhomax'][sel]) * T['ex'][sel])]
    res = {}
    for name, x in cands:
        fl = fit_logistic(x, y, R); fc = fit_cloglog(x, la, y, R)
        P(f"   {name:<44} {fl.fun/tot:.4f}                    {np.exp(fl.x[0]):7.3f}         | {fc.fun/tot:.4f}                              {fc.x[1]:.3f}")
        res[name] = (fl.fun / tot, np.exp(fl.x[0]), fc.fun / tot, fc.x[1])
    return res

res_all = report(main, "ALL minima, M = 300, both samplings")
res_ep = report(main & (T['iid'] == 0), "epoch sampling only (as e-means does)")
res_iid = report(main & (T['iid'] == 1), "independent batches only")
res_k2 = report(main & (T['k'] == 2), "k = 2 minima only (exact exit action available)", with_exit=True)

# per-setting half-escape thresholds for the old and the new predictor (spread across settings)
P("\nhalf-escape threshold per setting (logistic in log x, slope shared within the setting)")
P("   alpha  B    sampling   rho    r_old    (W/2rho) Lambda_segment")
thr = {'r_old': [], 'new': []}
for a in sorted(set(T['alpha'])):
    for B in sorted(set(T['B'])):
        for iid in (0, 1):
            s = main & (T['alpha'] == a) & (T['B'] == B) & (T['iid'] == iid)
            y, R = T['down'][s], T['R'][s]
            frac = y.sum() / R.sum()
            if frac < 0.03 or frac > 0.97:
                P(f"   {a:<6} {B:<4} {'indep.' if iid else 'epochs':<9} {T['rho'][s][0]:.2f}   (escape fraction {frac:.3f}: no transition inside the data)")
                continue
            f1 = fit_logistic(T['r_old'][s], y, R); f2 = fit_logistic(T['W'][s] / (2 * T['rho'][s]) * T['seg'][s], y, R)
            thr['r_old'].append(np.exp(f1.x[0])); thr['new'].append(np.exp(f2.x[0]))
            P(f"   {a:<6} {B:<4} {'indep.' if iid else 'epochs':<9} {T['rho'][s][0]:.2f}   {np.exp(f1.x[0]):7.3f}  {np.exp(f2.x[0]):7.3f}")
for k_, v in thr.items():
    v = np.array(v)
    P(f"   spread of thresholds across {len(v)} settings, {k_}: max/min = {v.max()/v.min():.1f}x, geometric sd factor = {np.exp(np.std(np.log(v))):.2f}")

# epochs against independent batches at the same (alpha, B): raw escape fractions
P("\nescape fraction by sampling scheme (same minima, same alpha and B)")
P("   alpha  B     rho(avg)  epochs   independent")
for a in sorted(set(T['alpha'])):
    for B in sorted(set(T['B'])):
        s0 = main & (T['alpha'] == a) & (T['B'] == B) & (T['iid'] == 0); s1 = main & (T['alpha'] == a) & (T['B'] == B) & (T['iid'] == 1)
        P(f"   {a:<6} {B:<5} {T['rho'][s0][0]:.3f}     {T['down'][s0].sum()/T['R'][s0].sum():.3f}    {T['down'][s1].sum()/T['R'][s1].sum():.3f}")

# per-minimum rank correlation: is the escape fraction ordered by W or by W/rho ?
cw, cr = [], []
for i in range(len(D['minima'])):
    s = main & (T['i'] == i)
    y = T['down'][s] / T['R'][s]
    if y.min() == y.max():
        continue
    cw.append(spearmanr(T['W'][s], y)[0]); cr.append(spearmanr(T['W'][s] / T['rho'][s], y)[0])
P(f"\nper-minimum Spearman correlation between escape fraction and the window over the 30 settings ({len(cw)} minima with some variation):")
P(f"   nominal window W: median {np.median(cw):.3f};  effective window W/rho: median {np.median(cr):.3f};  W/rho better in {int(np.sum(np.array(cr) < np.array(cw)))}/{len(cw)} minima")

# time dependence: M = 300 against M = 1200 at alpha = 0.2, B = 60
for iid in (0, 1):
    s3 = (T['M'] == 300) & (T['alpha'] == 0.2) & (T['B'] == 60) & (T['iid'] == iid)
    s12 = (T['M'] == 1200) & (T['iid'] == iid)
    P(f"\nalpha=0.2, B=60, {'independent' if iid else 'epochs'}: escape fraction M=300: {T['down'][s3].sum()/T['R'][s3].sum():.3f}, M=1200: {T['down'][s12].sum()/T['R'][s12].sum():.3f}")
open(os.path.join(HERE, 'probe6_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
