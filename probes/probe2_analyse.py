import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

d = json.load(open(os.path.join(HERE, 'probe2_results.json')))
A, Bn = d['A'], d['B']
pers = np.array([r['pers'] for r in A]); Eth = np.array([r['Eth'] for r in A])
esc = np.array([r['esc'] for r in A]); left = np.array([r['left'] for r in A])
alpha = np.array([r['alpha'] for r in A]); Bs = np.array([r['B'] for r in A])
birth = np.array([r['birth'] for r in A]); W0 = np.array([r['W0'] for r in A])
relx = np.array([r['rel_excess'] for r in A])
r = pers / Eth
n_min = len(set((x['ds'], round(x['birth'], 9)) for x in A))
print(f"(A) {len(A)} (minimum, alpha, B) cells from {n_min} spurious minima; 12 runs each")
print(f"    persistence / birth: min {np.min(pers/birth):.2e}, median {np.median(pers/birth):.2e}, max {np.max(pers/birth):.2e}")
print(f"    E_th / birth: min {np.min(Eth/birth):.2e}, max {np.max(Eth/birth):.2e}")

edges = [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 1e9]
print("\n    r = persistence / E_th      cells   mean escape fraction   (left basin, any direction)")
rows = []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (r >= lo) & (r < hi)
    if m.sum():
        rows.append((lo, hi, int(m.sum()), float(esc[m].mean()), float(left[m].mean())))
        print(f"    [{lo:>5}, {hi:>5})            {m.sum():4d}        {esc[m].mean():.3f}                {left[m].mean():.3f}")


def auc(score, y):
    # y in [0,1] escape fraction -> binarise at 0.5 ; AUC that LOW score predicts escape
    yb = y >= 0.5
    if yb.all() or (~yb).all():
        return float('nan')
    from scipy.stats import rankdata
    rk = rankdata(-score)
    n1 = yb.sum(); n0 = (~yb).sum()
    return float((rk[yb].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

print("\n    AUC for predicting 'escapes in >= half of the runs' (higher = better predictor):")
print(f"      persistence / E_th          : {auc(r, esc):.3f}")
print(f"      persistence alone           : {auc(pers, esc):.3f}")
print(f"      persistence / loss          : {auc(pers/birth, esc):.3f}")
print(f"      1/E_th alone (temperature)  : {auc(1/Eth, esc):.3f}")
print(f"      excess loss of the minimum (W - W0)/W0, sign flipped: {auc(-relx, esc):.3f}")
print("    per (alpha, B): threshold r at which escape fraction crosses 0.5 (logistic fit in log r)")
from scipy.optimize import minimize
def fit(rr, y):
    X = np.log(rr)
    def nll(p):
        z = -(X - p[0]) * np.exp(p[1])
        pr = 1 / (1 + np.exp(-z)); pr = np.clip(pr, 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))
    res = minimize(nll, [np.log(2.0), 0.0], method='Nelder-Mead')
    return np.exp(res.x[0]), np.exp(res.x[1])
allfit = fit(r, esc)
print(f"      all cells: r50 = {allfit[0]:.2f}, slope {allfit[1]:.2f}")
for a in (0.1, 0.3, 0.9):
    for b in (30, 120):
        m = (alpha == a) & (Bs == b)
        f = fit(r[m], esc[m])
        print(f"      alpha={a:<4} B={b:<4} theta=E_th/loss median {np.median(Eth[m]/birth[m]):.4f}  cells {m.sum():3d}  mean escape {esc[m].mean():.3f}  r50 = {f[0]:.2f}")

# figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
cols = {0.1: '#2a6fbb', 0.3: '#d9822b', 0.9: '#b0303c'}
for a in (0.1, 0.3, 0.9):
    for b, mk in ((30, 'o'), (120, 's')):
        m = (alpha == a) & (Bs == b)
        ax[0].scatter(r[m], esc[m] + np.random.default_rng(1).normal(0, 0.012, m.sum()), s=14, marker=mk,
                      color=cols[a], alpha=0.6, label=f'α={a}, B={b}')
xs = np.logspace(-2.5, 3, 200)
ax[0].plot(xs, 1 / (1 + np.exp((np.log(xs) - np.log(allfit[0])) * allfit[1])), 'k-', lw=1.5, label='logistic fit')
ax[0].set_xscale('log'); ax[0].set_xlabel('persistence of the minimum / thermal loss E_th'); ax[0].set_ylabel('fraction of runs that escape to a lower minimum')
ax[0].set_title('Escape from spurious minima (1-D, k=3)'); ax[0].legend(fontsize=7, ncol=2)
ax[1].scatter(pers / birth, esc, s=12, c=[cols[a] for a in alpha], alpha=0.5)
ax[1].set_xscale('log'); ax[1].set_xlabel('persistence / loss (no temperature)'); ax[1].set_ylabel('escape fraction')
ax[1].set_title('Same cells, persistence alone')
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'probe2_escape.png'), dpi=140)

# ---------- (B)
print(f"\n(B) {len(Bn)} random initialisations over {len(set(x['ds'] for x in Bn))} datasets (k=3, n=600, B=64)")
W0b = np.array([x['W0'] for x in Bn])
def stuck(key, tol=0.01):
    v = np.array([x[key] for x in Bn])
    return float(np.mean(v > (1 + tol) * W0b)), v
names = [('lloyd', 'Lloyd to convergence'),
         ('emeans_T5', 'e-means-like, 5 epochs, after finalisation'),
         ('emeans_T5_basin', '   ... basin reached (Lloyd afterwards)'),
         ('emeans_T25', 'e-means-like, 25 epochs, after finalisation'),
         ('emeans_T25_basin', '   ... basin reached'),
         ('emeans_T25_revive_basin', 'e-means-like, 25 epochs, + revival: basin'),
         ('fullbatch_T25_basin', 'control: same schedule, full batch (no noise): basin'),
         ('cold_T25_basin', 'control: mini-batch, constant step 0.05: basin')]
res = {}
for key, lab in names:
    s, v = stuck(key)
    res[key] = s
    print(f"    {lab:<58} stuck (>1% above the exact optimum): {100*s:5.1f}%   mean excess {100*np.mean(v/W0b-1):.2f}%")
# only datasets where Lloyd is ever stuck
ds_stuck = sorted(set(x['ds'] for x in Bn if x['lloyd'] > 1.01 * x['W0']))
print(f"    datasets where Lloyd is stuck at least once: {len(ds_stuck)} of {len(set(x['ds'] for x in Bn))}")
# persistence of the basins where each method is stuck
for key in ('lloyd', 'emeans_T5_basin', 'emeans_T25_basin', 'cold_T25_basin', 'fullbatch_T25_basin'):
    ps = np.array([x.get(key + '_pers', np.nan) / x['W0'] for x in Bn if x[key] > 1.01 * x['W0']])
    ps = ps[np.isfinite(ps)]
    if len(ps):
        print(f"    stuck endpoints of {key:<22}: n={len(ps):4d}  persistence/optimum: median {np.median(ps):.4f}, 10th pct {np.percentile(ps,10):.4f}, share with persistence < 2% of optimum: {np.mean(ps<0.02):.2f}")
json.dump(dict(bins=rows, fit_all=allfit, stuck=res), open(os.path.join(HERE, 'probe2_summary.json'), 'w'))
