import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d = json.load(open('probe3_results.json'))
A = d['A']
base = [r for r in A if r['steps'] == 300]
longr = [r for r in A if r['steps'] == 1200]
key = lambda r: (r['ds'], r['mi'])
mins = sorted(set(key(r) for r in base))
print(f"macroscopic spurious minima: {len(mins)} (from {len(set(r['ds'] for r in base))} datasets with at least one); cells: {len(base)}; 20 runs per cell")
pers = np.array([r['pers'] for r in base]); Eth = np.array([r['Eth'] for r in base]); esc = np.array([r['esc'] for r in base])
birth = np.array([r['birth'] for r in base]); al = np.array([r['alpha'] for r in base]); Bs = np.array([r['B'] for r in base])
r = pers / Eth
print(f"persistence/loss range: {np.min(pers/birth):.4f} .. {np.max(pers/birth):.3f}; theta=E_th/loss range: {np.min(Eth/birth):.5f} .. {np.max(Eth/birth):.3f}")
edges = [0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 1e9]
print("\n r = persistence/E_th   cells  mean escape  share of cells with escape>0")
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (r >= lo) & (r < hi)
    if m.sum():
        print(f" [{lo:>6}, {hi:>6})   {m.sum():4d}    {esc[m].mean():.3f}        {np.mean(esc[m] > 0):.2f}")

def fit(x, y):
    X = np.log(x)
    def nll(p):
        z = -(X - p[0]) * np.exp(p[1])
        pr = np.clip(1 / (1 + np.exp(-z)), 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))
    res = minimize(nll, [np.log(np.median(x)), 0.0], method='Nelder-Mead', options=dict(maxiter=4000))
    return float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(res.fun)
f_r = fit(r, esc); f_p = fit(pers / birth, esc); f_t = fit(birth / Eth, esc)
n_obs = len(esc) * 20
print(f"\nlogistic fits (binomial deviance per run, lower is better; 2 parameters each):")
print(f"  x = persistence / E_th : x50 = {f_r[0]:.2f}, slope {f_r[1]:.2f}, NLL/run {20*f_r[2]/n_obs:.4f}")
print(f"  x = persistence / loss : x50 = {f_p[0]:.4f}, slope {f_p[1]:.2f}, NLL/run {20*f_p[2]/n_obs:.4f}")
print(f"  x = loss / E_th (temperature only): x50 = {f_t[0]:.1f}, slope {f_t[1]:.2f}, NLL/run {20*f_t[2]/n_obs:.4f}")
null = -np.sum(esc * np.log(esc.mean()) + (1 - esc) * np.log(1 - esc.mean()))
print(f"  constant model: NLL/run {20*null/n_obs:.4f}")
print("\nper setting, the persistence/loss at which half the runs escape, and the same in units of E_th:")
print("  alpha   B    theta=E_th/loss(median)   x50 in persistence/loss   x50 in persistence/E_th")
x50r, x50p = [], []
for a in (0.05, 0.1, 0.2, 0.4, 0.8):
    for b in (20, 60, 180):
        m = (al == a) & (Bs == b)
        if esc[m].max() == 0 or esc[m].min() == 1:
            print(f"  {a:<5} {b:<4} {np.median(Eth[m]/birth[m]):.5f}   no transition inside the sampled range (mean escape {esc[m].mean():.2f})")
            continue
        fr = fit(r[m], esc[m]); fp = fit(pers[m] / birth[m], esc[m])
        x50r.append(fr[0]); x50p.append(fp[0])
        print(f"  {a:<5} {b:<4} {np.median(Eth[m]/birth[m]):.5f}                 {fp[0]:.4f}                    {fr[0]:.2f}")
x50r = np.array(x50r); x50p = np.array(x50p)
print(f"\nspread of the half-escape threshold across the settings with a transition (max/min): in persistence/loss {x50p.max()/x50p.min():.1f}x ; in persistence/E_th {x50r.max()/x50r.min():.1f}x")
# longer runs
lr = {key(x): x for x in longr}
b0 = {key(x): x for x in base if x['alpha'] == 0.2 and x['B'] == 60}
ks = sorted(lr)
e300 = np.array([b0[k]['esc'] for k in ks]); e1200 = np.array([lr[k]['esc'] for k in ks]); rr = np.array([lr[k]['pers'] / lr[k]['Eth'] for k in ks])
m = (e300 > 0) | (e1200 > 0)
print(f"\nlonger runs (alpha=0.2, B=60): mean escape 300 steps {e300.mean():.3f} vs 1200 steps {e1200.mean():.3f}; thresholds: {fit(rr, e300)[0]:.2f} -> {fit(rr, e1200)[0]:.2f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
cm = plt.get_cmap('viridis')
for i, a in enumerate((0.05, 0.1, 0.2, 0.4, 0.8)):
    for b, mk in ((20, 'o'), (60, 's'), (180, '^')):
        m = (al == a) & (Bs == b)
        ax[0].scatter(pers[m] / birth[m], esc[m], s=16, marker=mk, color=cm(i / 4), alpha=0.7)
        ax[1].scatter(r[m], esc[m], s=16, marker=mk, color=cm(i / 4), alpha=0.7, label=f'α={a}, B={b}' if b == 60 else None)
xs = np.logspace(-2, 3, 300)
ax[1].plot(xs, 1 / (1 + np.exp((np.log(xs) - np.log(f_r[0])) * f_r[1])), 'k-', lw=1.5)
for a_, t in zip(ax, ('persistence / loss', 'persistence / thermal loss  E_th')):
    a_.set_xscale('log'); a_.set_xlabel(t); a_.set_ylabel('fraction of runs escaping to a lower minimum')
ax[0].set_title('Raw persistence: one curve per temperature'); ax[1].set_title('Rescaled by the thermal loss'); ax[1].legend(fontsize=7, title='markers: B=20 ○, 60 □, 180 △')
plt.tight_layout(); plt.savefig('probe3_collapse.png', dpi=140)
json.dump(dict(n_minima=len(mins), fit_r=f_r, fit_p=f_p, fit_t=f_t), open('probe3_summary.json', 'w'))
