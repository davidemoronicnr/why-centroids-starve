"""Summary figure for the 21 Nov 2026 probes (static PNG; colours from a validated 3-slot palette)."""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et

BLUE, ORANGE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
SURF, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'text.color': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.8,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF, 'font.family': 'DejaVu Sans'})
fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.6))

# (a) Arrhenius collapse, probe 6c
ax = axs[0, 0]
xs = {0: [], 1: []}; ys = {0: [], 1: []}
for fam in 'AB':
    D = json.load(open(os.path.join(HERE, f'probe6c_results_{fam}.json')))
    for m in D['minima']:
        for c in m['cells']:
            if c['events'] < 3 or c['risk'] == 0:
                continue
            W = (2 - c['alpha']) * c['B'] / c['alpha']
            xs[c['iid']].append(W / 2 * m['lam_exit']); ys[c['iid']].append(c['events'] / c['risk'] / c['alpha'])
ax.scatter(xs[1], ys[1], s=14, color=BLUE, alpha=0.75, linewidths=0, label='independent batches')
ax.scatter(xs[0], ys[0], s=14, color=ORANGE, alpha=0.75, linewidths=0, marker='s', label='shuffled epochs')
xx = np.linspace(1.5, 8, 50)
ax.plot(xx, 0.10 * np.exp(-xx), color=INK2, lw=1.2, ls='--')
ax.text(6.75, 0.10 * np.exp(-6.75) * 2.0, r'$0.1\,e^{-x}$', color=INK2, fontsize=9)
ax.set_yscale('log'); ax.set_xlabel(r'predicted exponent  $x=(W/2)\,\Lambda_{exit}$   (window $W=(2-\alpha)B/\alpha$)')
ax.set_ylabel(r'measured escape rate per update / $\alpha$')
ax.set_title('a  Escapes follow an Arrhenius law in the window\n   (24 traps, 1-D, k = 2, exact exit action)', loc='left', fontsize=10.5, fontweight='bold')
ax.legend(frameon=False, loc='lower left'); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

# (b) locality, probe 7
ax = axs[0, 1]
D = json.load(open(os.path.join(HERE, 'probe7_results.json'))); R = D['R']
def series(layout, iid):
    out = []
    for G in (1, 2, 4, 8, 16):
        cells = [[s for s in b['series'] if s['layout'] == layout and s['iid'] == iid and s['G'] == G] for b in D['bases']]
        if not all(cells):
            continue
        e = sum(c[0]['escapes'] for c in cells); n = R * len(cells)
        out.append((3 * G, e / n, np.sqrt(e / n * (1 - e / n) / n)))
    return np.array(out)
s1 = series('far', 0); s2 = series('fixedB', 0)
ax.errorbar(s1[:, 0], s1[:, 1], yerr=2 * s1[:, 2], color=BLUE, lw=2, marker='o', ms=6, capsize=3, label='batch grows with k (as the published law does)')
ax.errorbar(s2[:, 0], s2[:, 1], yerr=2 * s2[:, 2], color=ORANGE, lw=2, marker='s', ms=6, capsize=3, label='batch kept fixed')
ax.set_xscale('log', base=2); ax.set_xticks([3, 6, 12, 24, 48]); ax.set_xticklabels(['3', '6', '12', '24', '48'])
ax.set_ylim(0, 1); ax.set_xlabel('number of clusters k (the same local trap, replicated data)'); ax.set_ylabel('fraction of runs that leave the trap')
ax.text(48, s1[-1, 1] - 0.09, f'{s1[-1,1]:.2f}', color=INK, ha='center', fontsize=9); ax.text(3, s1[0, 1] - 0.09, f'{s1[0,1]:.2f}', color=INK, ha='center', fontsize=9)
ax.text(24, s2[-1, 1] + 0.05, f'{s2[-1,1]:.2f}', color=INK, ha='center', fontsize=9)
ax.set_title('b  The escape from a local trap does not depend on k\n   (10 traps, 100 runs per point; bars: 2 s.e.)', loc='left', fontsize=10.5, fontweight='bold')
ax.legend(frameon=False, loc='lower right'); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

# (c) 2-D toys, probe 8
ax = axs[1, 0]
res = {}
for tag in ('main', 'full'):
    for r in json.load(open(os.path.join(HERE, f'probe8_results_{tag}.json'))):
        res.setdefault(r['layout'], {}).update(r['methods'])
names = ['two_sizes', 'grid9', 'square5', 'line5']; lab = ['two sizes\n(k=8)', '3x3 grid\n(k=10)', 'square+centre\n(k=5, D=6.5)', 'line of five\n(k=5, D=7)']
meth = [('lloyd', 'Lloyd', BLUE), ('em_T25_full_norev', 'same schedule, full data (no noise)', ORANGE), ('em_T25_norev', 'mini-batches of 256 (noise)', AQUA)]
wbar = 0.25
for j, (mk, ml, col) in enumerate(meth):
    vals = []
    for nm in names:
        best = min(min(m['loss_polished']) for m in res[nm].values())
        vals.append(100 * np.mean(np.array(res[nm][mk]['loss_polished']) > 1.01 * best))
    xpos = np.arange(len(names)) + (j - 1) * (wbar + 0.02)
    ax.bar(xpos, vals, width=wbar, color=col, label=ml)
    for xp, v in zip(xpos, vals):
        ax.text(xp, v + 1.0, f'{v:.0f}', ha='center', va='bottom', fontsize=8.5, color=INK)
ax.set_xticks(np.arange(len(names))); ax.set_xticklabels(lab); ax.set_ylabel('starts ending more than 1% above the best loss (%)')
ax.set_ylim(0, 60)
ax.set_title('c  On 2-D toys the gain over Lloyd comes from the noise\n   (200 starts, 25 epochs, no revival)', loc='left', fontsize=10.5, fontweight='bold')
ax.legend(frameon=False, loc='upper left', fontsize=8.5); ax.grid(True, axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)

# (d) revival, probe 8d
ax = axs[1, 1]
D = json.load(open(os.path.join(HERE, 'probe8d_results.json')))
w = np.array([r['w'] for r in D])
def one(key):
    return np.array([r['runs'][key]['small_final'][1] / r['runs'][key]['n'] for r in D])
h_rev, h_no, keep = one('trap_rev'), one('trap_norev'), one('optimum_rev')
ax.plot(w, keep, color=AQUA, lw=5, alpha=0.55, marker='^', ms=8, label='optimum start, revival on:\nsmall blob keeps its centroid')
ax.plot(w, h_rev, color=BLUE, lw=2, marker='o', ms=6, label='trap start, revival on: healed')
ax.plot(w, h_no, color=ORANGE, lw=2, marker='s', ms=6, label='trap start, revival off: healed')
ax.axvline(0.025, color=INK2, lw=1, ls=':'); ax.text(0.0258, 1.085, '10% rule for\ntwo centroids', color=INK2, fontsize=8.5, va='center')
ax.axvline(0.0125, color=INK2, lw=1, ls=':'); ax.text(0.0129, 1.085, '10% rule for\none centroid', color=INK2, fontsize=8.5, va='center')
for v in (h_rev[0], keep[0]):
    ax.text(0.0092, v, f'{v:.2f}', ha='right', va='center', fontsize=8.5, color=INK)
ax.text(0.0104, 1.05, f'{h_no[0]:.2f}', ha='left', va='center', fontsize=8.5, color=INK)
ax.text(0.08 * 1.07, h_rev[4] + 0.03, f'{h_rev[4]:.2f}', ha='left', va='center', fontsize=8.5, color=INK)
ax.set_xscale('log'); ax.set_xlim(0.0085, 0.135); ax.set_xticks(w); ax.set_xticklabels([f'{v:g}' for v in w]); ax.minorticks_off(); ax.set_ylim(-0.04, 1.17)
ax.set_xlabel('share w of the points in the small blob (k = 8; trap = two centroids on it)'); ax.set_ylabel('fraction of runs')
ax.set_title("d  Revival acts on a cluster's share of the window: it heals\n   light duplicates and deletes clusters that are really small", loc='left', fontsize=10.5, fontweight='bold')
ax.legend(frameon=False, loc='center', bbox_to_anchor=(0.46, 0.50), fontsize=8.5); ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)

fig.tight_layout(h_pad=2.2, w_pad=2.0)
fig.savefig(os.path.join(HERE, 'explaining_emeans.png'), dpi=150)
print('saved')
