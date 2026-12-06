"""Figure of the landscape certificate: depth d and barrier b_seq after each threshold, per arm (written 23 Nov 2026,
while the registered run was going; it reads results/<folder>/runs.jsonl and changes nothing there).

Run:  python at_scale/landscape_certificate_figure.py results/<folder> OUT.png [version]
version: lloyd20 (default) or raw. OUT must not exist. Two panels with the same x axis (theta, times F0):
  left  the depth d / F0 reached by the chain (median over the seeds, bars from the smallest to the largest seed);
  right the barrier b_seq / F0 (moves one at a time), same convention.
A hollow marker on the bottom line: the median is 0 (no round accepted in most seeds); seeds at 0 are drawn at that line.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

folder, out = sys.argv[1], sys.argv[2]
version = sys.argv[3] if len(sys.argv) > 3 else 'lloyd20'
if os.path.exists(out):
    sys.exit(f'{out} exists and is not overwritten')
runs = [json.loads(line) for line in open(os.path.join(folder, 'runs.jsonl'))]
THETAS = json.load(open(os.path.join(folder, 'meta.json')))['thetas']
# fixed order and colours (the categorical slots of the reference palette, never cycled)
ARMS = [('lloyd25', 'Lloyd 25', '#2a78d6'), ('L_norev', 'nearest, no revival', '#eb6834'),
        ('L_rev', 'e-means (our code)', '#1baf7a'), ('H_norev', 'weighted rule', '#eda100'),
        ('Hartigan25', 'Hartigan 25', '#e87ba4'), ('pisces', 'PISCES', '#008300'), ('hmeans', 'h-means', '#6250d6')]
INK, MUTED, GRID, SURFACE = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)
for ax, key, ylab, floor in ((axes[0], 'd', 'depth d / F0', 1e-5), (axes[1], 'b_seq', 'barrier b_seq / F0', 1e-8)):
    ax.set_facecolor(SURFACE)
    for i, (arm, label, col) in enumerate(ARMS):
        R = sorted([r for r in runs if r['version'] == version and r['arm'] == arm], key=lambda r: r['seed'])
        if not R:
            continue
        V = np.array([[next(c[key] for c in r['curve'] if c['theta'] == th) for th in THETAS] for r in R])
        x = np.array(THETAS) * (1.06 ** (i - 3))       # a small horizontal offset per arm so the bars do not overlap
        med = np.median(V, 0)
        z = med <= 0                                   # no accepted round in most seeds: a hollow marker at the floor
        Vp = np.maximum(V, floor)
        lo, hi = Vp.min(0), Vp.max(0)
        ax.errorbar(x[~z], med[~z], yerr=[med[~z] - lo[~z], hi[~z] - med[~z]], color=col, lw=2, marker='o', ms=6,
                    mec=SURFACE, mew=1.5, elinewidth=1.2, capsize=0, label=f'{label} ({len(R)} seeds)')
        ax.plot(x[z], np.full(z.sum(), floor), ls='none', marker='o', ms=6, mfc=SURFACE, mec=col, mew=1.5)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('threshold theta / F0', color=MUTED); ax.set_ylabel(ylab, color=MUTED)
    ax.grid(True, which='major', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.set_ylim(bottom=floor * 0.7)
axes[0].set_title('how far below the start the chain gets', color=INK, fontsize=11, loc='left')
axes[1].set_title('how far above the start it ever climbs', color=INK, fontsize=11, loc='left')
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc='lower center', ncol=4, frameon=False, fontsize=9, labelcolor=INK)
fig.suptitle(f'Landscape certificate, DEEP* 1M, k = 16,384, version {version}: median over seeds, bars = range',
             color=INK, fontsize=11, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0.12, 1, 0.95))
fig.savefig(out, dpi=150, facecolor=SURFACE)
print('written', out)
