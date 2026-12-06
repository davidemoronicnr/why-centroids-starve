"""Analysis of probe 6c: Arrhenius slopes against the computed exit action."""
import os, sys, json
import numpy as np
from scipy.optimize import minimize, minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et

lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)

mins = []
for fam in 'AB':
    D = json.load(open(os.path.join(HERE, f'probe6c_results_{fam}.json')))
    n = D['n']
    P(f"family {fam}: {len(D['minima'])} minima kept out of {D['minima_scanned']} spurious minima scanned in {D['datasets_scanned']} data sets")
    mins += D['minima']
P(f"minima: {len(mins)}; Lambda_exit from {min(m['lam_exit'] for m in mins):.4f} to {max(m['lam_exit'] for m in mins):.4f}")
r_seg = np.array([m['lam_segment'] / m['lam_exit'] for m in mins]); r_fr = np.array([m['lam_frozen'] / m['lam_exit'] for m in mins])
r_pb = np.array([(m['pers'] / m['birth']) / m['lam_exit'] for m in mins])
def q(v): return f"median {np.median(v):.2f}, quartiles {np.percentile(v,25):.2f}-{np.percentile(v,75):.2f}, range {v.min():.2f}-{v.max():.2f}"
P("cheap proxies relative to the exact exit action Lambda_exit:")
P("   Lambda_segment / Lambda_exit:", q(r_seg))
P("   Lambda_frozen  / Lambda_exit:", q(r_fr))
P("   (pers/birth)   / Lambda_exit:", q(r_pb))

def poisson_fit(ev, risk, w):
    ev, risk, w = map(np.asarray, (ev, risk, w))
    def f(t):
        mu = risk * np.exp(np.clip(t[0] - t[1] * w, -60, 20))
        return float(np.sum(mu - ev * np.log(np.maximum(mu, 1e-300))))
    best = None
    for c0 in (-2, -4, 0):
        for s0 in (1e-3, 1e-2, 1e-1):
            r = minimize(f, [c0, s0], method='Nelder-Mead', options=dict(xatol=1e-8, fatol=1e-10, maxiter=5000))
            if best is None or r.fun < best.fun:
                best = r
    # standard error of the slope from the observed information
    c, s = best.x
    mu = risk * np.exp(c - s * w)
    I = np.array([[mu.sum(), -(mu * w).sum()], [-(mu * w).sum(), (mu * w * w).sum()]])
    try:
        se = float(np.sqrt(np.linalg.inv(I)[1, 1]))
    except np.linalg.LinAlgError:
        se = float('nan')
    return c, s, se

rows = []
for mi, m in enumerate(mins):
    for a in (0.1, 0.3):
        for iid in (1, 0):
            cs = [c for c in m['cells'] if c['alpha'] == a and c['iid'] == iid and c['risk'] > 0]
            if len(cs) < 3 or sum(1 for c in cs if c['events'] > 0) < 2 or sum(c['events'] for c in cs) < 15:
                continue
            B = np.array([c['B'] for c in cs]); W = (2 - a) * B / a
            rho = np.array([1.0 if iid else et.rho_epoch(a, max(n // b, 1), b / n) for b in B])
            ev = [c['events'] for c in cs]; risk = [c['risk'] for c in cs]
            c0, s0, se0 = poisson_fit(ev, risk, W / 2)
            c1, s1, se1 = poisson_fit(ev, risk, W / (2 * rho))
            rows.append(dict(mi=mi, fam=m['fam'], alpha=a, iid=iid, lam_exit=m['lam_exit'], lam_seg=m['lam_segment'], lam_fr=m['lam_frozen'],
                             pb=m['pers'] / m['birth'], fit_nominal=s0, fit_eff=s1, se_eff=se1, c_eff=c1, events=int(np.sum(ev)),
                             pmin=min(m['p']), Bmin=int(B.min()), Bmax=int(B.max()), rho_min=float(rho.min()), rho_max=float(rho.max())))
P(f"\nArrhenius fits log rate = c - (Lambda_fit/2) W: {len(rows)} groups (minimum x alpha x sampling) with at least 15 exits")
def summ(sel, key, ref):
    v = np.array([r[key] / r[ref] for r in rows if sel(r)])
    return f"n={len(v):<3} median {np.median(v):.2f}, quartiles {np.percentile(v,25):.2f}-{np.percentile(v,75):.2f}, range {v.min():.2f}-{v.max():.2f}"
P("Lambda_fit / Lambda_exit")
P("   independent batches, alpha=0.1:", summ(lambda r: r['iid'] == 1 and r['alpha'] == 0.1, 'fit_eff', 'lam_exit'))
P("   independent batches, alpha=0.3:", summ(lambda r: r['iid'] == 1 and r['alpha'] == 0.3, 'fit_eff', 'lam_exit'))
P("   shuffled epochs, window W/rho, alpha=0.1:", summ(lambda r: r['iid'] == 0 and r['alpha'] == 0.1, 'fit_eff', 'lam_exit'))
P("   shuffled epochs, window W/rho, alpha=0.3:", summ(lambda r: r['iid'] == 0 and r['alpha'] == 0.3, 'fit_eff', 'lam_exit'))
P("   shuffled epochs, nominal window W (no correction), alpha=0.1:", summ(lambda r: r['iid'] == 0 and r['alpha'] == 0.1, 'fit_nominal', 'lam_exit'))
P("   shuffled epochs, nominal window W (no correction), alpha=0.3:", summ(lambda r: r['iid'] == 0 and r['alpha'] == 0.3, 'fit_nominal', 'lam_exit'))
P("other references (independent batches, both alpha)")
for key, name in (('lam_exit', 'Lambda_exit'), ('lam_seg', 'Lambda_segment'), ('lam_fr', 'Lambda_frozen'), ('pb', 'persistence/birth')):
    v = np.array([r['fit_eff'] / r[key] for r in rows if r['iid'] == 1])
    P(f"   Lambda_fit / {name:<18} median {np.median(v):.2f}, quartiles {np.percentile(v,25):.2f}-{np.percentile(v,75):.2f}; scatter (sd of log ratio) {np.std(np.log(v)):.2f}")
se = np.array([r['se_eff'] / r['fit_eff'] for r in rows if r['iid'] == 1])
P(f"   median relative standard error of one fitted slope: {np.median(se):.2f}")

# pooled: one factor s per candidate, free intercept per group
def pooled(key, sel, eff=True):
    groups = []
    for mi, m in enumerate(mins):
        for a in (0.1, 0.3):
            for iid in (1, 0):
                if not sel(a, iid):
                    continue
                cs = [c for c in m['cells'] if c['alpha'] == a and c['iid'] == iid and c['risk'] > 0]
                if not cs:
                    continue
                B = np.array([c['B'] for c in cs]); W = (2 - a) * B / a
                rho = np.array([1.0 if (iid or not eff) else et.rho_epoch(a, max(n // b, 1), b / n) for b in B])
                lam = dict(lam_exit=m['lam_exit'], lam_seg=m['lam_segment'], lam_fr=m['lam_frozen'], pb=m['pers'] / m['birth'])[key]
                groups.append((np.array([c['events'] for c in cs], float), np.array([c['risk'] for c in cs], float), W / (2 * rho) * lam))
    def dev(s):
        tot = 0.0
        for ev, risk, x in groups:
            if ev.sum() == 0:
                continue
            e = risk * np.exp(-s * x)
            mu = ev.sum() / e.sum() * e
            tot += np.sum(mu - ev * np.log(np.maximum(mu, 1e-300)))
        return tot
    r = minimize_scalar(dev, bounds=(1e-3, 20), method='bounded', options=dict(xatol=1e-6))
    return r.x, r.fun, sum(g[0].sum() for g in groups)
P("\npooled fit, log rate = c(group) - s * (W/2rho) * Lambda: s = 1 means the exponent is exactly the predicted one")
P("   reference            independent batches: s, NLL      shuffled epochs with W/rho: s, NLL      shuffled epochs, nominal W: s")
for key, name in (('lam_exit', 'Lambda_exit'), ('lam_seg', 'Lambda_segment'), ('lam_fr', 'Lambda_frozen'), ('pb', 'persistence/birth')):
    a1 = pooled(key, lambda a, iid: iid == 1); a2 = pooled(key, lambda a, iid: iid == 0); a3 = pooled(key, lambda a, iid: iid == 0, eff=False)
    P(f"   {name:<20} {a1[0]:.3f}  {a1[1]:10.1f}             {a2[0]:.3f}  {a2[1]:10.1f}                    {a3[0]:.3f}")
for a in (0.1, 0.3):
    a1 = pooled('lam_exit', lambda aa, iid: iid == 1 and aa == a); a2 = pooled('lam_exit', lambda aa, iid: iid == 0 and aa == a)
    P(f"   Lambda_exit, alpha={a}: independent s = {a1[0]:.3f} ({int(a1[2])} exits); epochs with W/rho s = {a2[0]:.3f} ({int(a2[2])} exits)")

# prefactor: rate at the fitted intercept, relative to alpha
pre = np.array([np.exp(r['c_eff']) / r['alpha'] for r in rows if r['iid'] == 1])
P(f"\nprefactor exp(c)/alpha (independent batches): median {np.median(pre):.2f}, quartiles {np.percentile(pre,25):.2f}-{np.percentile(pre,75):.2f}  (one-dimensional Kramers at x=4: sqrt(x/pi) = {np.sqrt(4/np.pi):.2f})")
# raw table of exits
tot_iid = sum(c['events'] for m in mins for c in m['cells'] if c['iid'] == 1); tot_ep = sum(c['events'] for m in mins for c in m['cells'] if c['iid'] == 0)
rk_iid = sum(c['risk'] for m in mins for c in m['cells'] if c['iid'] == 1); rk_ep = sum(c['risk'] for m in mins for c in m['cells'] if c['iid'] == 0)
P(f"\nraw counts at the same (alpha, B): independent batches {tot_iid} exits in {rk_iid} run-updates at risk; shuffled epochs {tot_ep} exits in {rk_ep}")
open(os.path.join(HERE, 'probe6c_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
json.dump(rows, open(os.path.join(HERE, 'probe6c_fits.json'), 'w'))
