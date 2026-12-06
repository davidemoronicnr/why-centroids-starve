"""How concentrated is the test MSE of S-N? A diagnostic written on 23 Nov 2026, night, after the registered S-N run
(results/2026-11-23_sn_negative/), not registered before it.

Why. In S-N the test MSE of the arms with revival is up to 20 times Lloyd's (Covertype, k = 4,096), while their train
MSE is less than twice it. If a few test rows far from every centroid carry most of the test MSE, the percentages of
N4-N7 measure those rows: rare groups whose centroid revival removed (Weiss 2026a's reading), not the bulk of the data.

What. For each configuration, arm and seed of S-N: the saved final centroids (centroids/2026-11-23_sn_negative/), the
10,000 test rows of at_scale/uci_data.py, and the squared distance of each test row to its nearest centroid (float64,
NumPy, CPU). Reported, as medians over seeds 1-5: the test MSE; the share of it carried by the 10 and by the 100 rows
with the largest errors; the test MSE without those 10 rows. The same for the training rows, top 10 and 100 of all.

Run:  python at_scale/sn_concentration.py [OUT]      (prints; stores in OUT if given, never over an existing file)
"""
import os
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np                                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import uci_data                                                               # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else None
if OUT and os.path.exists(OUT):
    raise SystemExit(f"{OUT} exists and is not overwritten: give a new path")
CDIR = os.path.join(ROOT, 'centroids', '2026-11-23_sn_negative')
CONFIGS = dict(shuttle=(256, 1024), kddcup99=(256, 1024, 4096), covertype=(256, 1024, 4096))
ARMS = ['lloyd25', 'L_rev', 'L_norev', 'H_rev', 'H_norev']
lines = []


def P(s=''):
    print(s, flush=True); lines.append(s)


def nearest_sq(x, c, chunk=8192):
    """Squared distance of each row of x to its nearest row of c, float64."""
    x = x.astype(np.float64); c = c.astype(np.float64)
    cn = (c * c).sum(1)
    out = np.empty(len(x))
    for s in range(0, len(x), chunk):
        xs = x[s:s + chunk]
        d = (xs * xs).sum(1)[:, None] - 2 * xs @ c.T + cn[None, :]
        j = d.argmin(1)
        diff = xs - c[j]
        out[s:s + chunk] = (diff * diff).sum(1)
    return out


def summary(e):
    tot = e.sum()
    srt = np.sort(e)[::-1]
    return dict(mse=tot / len(e), top10=srt[:10].sum() / tot, top100=srt[:100].sum() / tot,
                trim10=srt[10:].sum() / (len(e) - 10))


P("Concentration of the S-N errors (medians over seeds 1-5): MSE; share of it in the 10 and 100 largest row errors;")
P("MSE without the 10 largest. Test: 10,000 rows; train: all training rows.")
for name, ks in CONFIGS.items():
    data = uci_data.load(name)
    xtr, xte = data['train'], data['test']
    for k in ks:
        P()
        P(f"{name}, k = {k:,} (train n = {len(xtr):,})")
        P(f"  {'arm':<8} {'test MSE':>9} {'top10':>6} {'top100':>6} {'trim10':>9} | {'train MSE':>9} {'top10':>7} {'top100':>7} {'trim10':>9}")
        for arm in ARMS:
            te, tr = [], []
            for seed in range(1, 6):
                c = np.load(os.path.join(CDIR, f"{name}_k{k}_{arm}_seed{seed}.npy"))
                te.append(summary(nearest_sq(xte, c)))
                tr.append(summary(nearest_sq(xtr, c)))
            m = lambda L, key: float(np.median([s[key] for s in L]))
            P(f"  {arm:<8} {m(te, 'mse'):>9.4g} {m(te, 'top10'):>6.3f} {m(te, 'top100'):>6.3f} {m(te, 'trim10'):>9.4g} | "
              f"{m(tr, 'mse'):>9.4g} {m(tr, 'top10'):>7.4f} {m(tr, 'top100'):>7.4f} {m(tr, 'trim10'):>9.4g}")

if OUT:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(lines) + '\n')
