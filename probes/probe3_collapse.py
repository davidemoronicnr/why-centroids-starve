"""Probe 3.
(A) Collapse test on MACROSCOPIC spurious minima (persistence >= 1e-3 of their loss):
    escape fraction under constant-step EMA mini-batch updates, over a 5 x 3 grid of
    (alpha, B), against r = persistence / E_th.
(B) Blog-like toy: three blobs on a line, light middle blob, k=3. Sweep the spacing D.
    Exact persistence of the spurious minima vs stuck rates of Lloyd and of an
    e-means-like run (cosine-annealed EMA, B=64, 25 epochs).
"""
import sys, json, time
import os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
sys.path.insert(0, HERE)
from kmeans_landscape import merge_tree
from probe2_escape import ema, lloyd, full_loss, last_epoch_mean, cosine, law_alpha, make

K = 3


def three_blobs(n, D, h, rng):
    w = np.array([(1 - h) / 2, h, (1 - h) / 2])
    comp = rng.choice(3, n, p=w)
    return np.sort(np.array([0.0, D, 2 * D])[comp] + rng.normal(0, 1.0, n))


def part_A(rng, n=600, n_random=70, n_blob=50, runs=20, steps=300):
    rec = []
    t0 = time.time()
    sets = [('random', None)] * n_random + [('blobs', None)] * n_blob
    for ds, (fam, _) in enumerate(sets):
        if fam == 'random':
            x = make(n, rng)
        else:
            x = three_blobs(n, rng.uniform(2.0, 6.0), rng.uniform(0.05, 0.2), rng)
        mt = merge_tree(x, K)
        W0 = mt['bars'][0]['birth']
        macro = [b for b in mt['bars'] if np.isfinite(b['death']) and min(b['counts']) > 0
                 and b['pers'] >= 1e-3 * b['birth']]
        for mi, b in enumerate(macro):
            C0 = np.array(b['centroids']); p = np.array(b['counts']) / n; var = np.array(b['var'])
            for alpha in (0.05, 0.1, 0.2, 0.4, 0.8):
                for B in (20, 60, 180):
                    Eth = alpha / (2 - alpha) * (1 - B / n) * var.sum() / B
                    esc = 0
                    for r in range(runs):
                        C = ema(x, C0, B * p, np.full(steps, alpha), B, rng)
                        esc += full_loss(x, lloyd(x, C)) < b['birth'] * (1 - 1e-7)
                    rec.append(dict(ds=ds, fam=fam, mi=mi, birth=b['birth'], pers=b['pers'], W0=W0,
                                    alpha=alpha, B=B, Eth=Eth, esc=esc / runs, steps=steps))
            # longer runs at one setting: does the threshold move like log(time)?
            alpha, B = 0.2, 60
            Eth = alpha / (2 - alpha) * (1 - B / n) * var.sum() / B
            esc = 0
            for r in range(runs):
                C = ema(x, C0, B * p, np.full(4 * steps, alpha), B, rng)
                esc += full_loss(x, lloyd(x, C)) < b['birth'] * (1 - 1e-7)
            rec.append(dict(ds=ds, fam=fam, mi=mi, birth=b['birth'], pers=b['pers'], W0=W0,
                            alpha=alpha, B=B, Eth=Eth, esc=esc / runs, steps=4 * steps))
        if ds % 10 == 0:
            print(f"A: dataset {ds} ({fam}): {len(macro)} macroscopic minima; {time.time()-t0:.0f}s", flush=True)
    return rec


def part_B(rng, n=1200, inits=300, B=64, T=25):
    rec = []
    per_epoch = n // B
    for h in (0.10,):
        for D in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0):
            x = three_blobs(n, D, h, rng)
            mt = merge_tree(x, K)
            W0 = mt['bars'][0]['birth']
            macro = [b for b in mt['bars'] if np.isfinite(b['death']) and min(b['counts']) > 0
                     and b['pers'] >= 1e-3 * b['birth']]
            st = dict(lloyd=0, em=0, em_rev=0, cold=0, fullbatch=0)
            for it in range(inits):
                C0 = np.sort(rng.choice(x, K, replace=False))
                M = T * per_epoch
                a0 = law_alpha(K, B, n, T)
                st['lloyd'] += full_loss(x, lloyd(x, C0)) > 1.01 * W0
                C = last_epoch_mean(x, ema(x, C0, np.full(K, 1e-10), cosine(a0, M), B, rng))
                st['em'] += full_loss(x, lloyd(x, C)) > 1.01 * W0
                C = last_epoch_mean(x, ema(x, C0, np.full(K, 1e-10), cosine(a0, M), B, rng, revive=True))
                st['em_rev'] += full_loss(x, lloyd(x, C)) > 1.01 * W0
                C = last_epoch_mean(x, ema(x, C0, np.full(K, 1e-10), np.r_[1.0, np.full(M - 1, 0.05)], B, rng))
                st['cold'] += full_loss(x, lloyd(x, C)) > 1.01 * W0
                C = last_epoch_mean(x, ema(x, C0, np.full(K, 1e-10), cosine(a0, M), B, rng, full_batch=True))
                st['fullbatch'] += full_loss(x, lloyd(x, C)) > 1.01 * W0
            var_opt = np.array(mt['bars'][0]['var'])
            row = dict(D=D, h=h, n=n, B=B, T=T, W0=W0, alpha0=a0,
                       theta_peak=a0 / (2 - a0) * K / B, theta_end=0.1 * a0 / (2 - 0.1 * a0) * K / B,
                       macro=[dict(excess=(b['birth'] - W0) / W0, pers_over_loss=b['pers'] / b['birth'],
                                   pers=b['pers'], centroids=b['centroids'],
                                   Eth_peak=a0 / (2 - a0) * (1 - B / n) * sum(b['var']) / B) for b in macro],
                       **{k: v / inits for k, v in st.items()})
            rec.append(row)
            print(f"B: D={D} h={h}: W0={W0:.3f}; macro minima " +
                  ", ".join(f"[excess {m['excess']:.1%}, pers/loss {m['pers_over_loss']:.3f}, pers/E_th(peak) {m['pers']/m['Eth_peak']:.2f}]" for m in row['macro']) +
                  f" | stuck: Lloyd {row['lloyd']:.1%}, e-means-like {row['em']:.1%}, +revival {row['em_rev']:.1%}, cold {row['cold']:.1%}, full-batch {row['fullbatch']:.1%}", flush=True)
    return rec


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    B = part_B(rng)
    A = part_A(rng)
    json.dump(dict(A=A, B=B), open(os.path.join(HERE, 'probe3_results.json'), 'w'))
