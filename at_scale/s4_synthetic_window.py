"""Block 5: a synthetic control of the window law (S1b's A5, S4), with known effective dimension.

Settings and predictions written on 22 Nov 2026, evening, before the code test; they may be refined before the
registered run, never after. It runs only if GPU time is left after the decomposition and S-N (Davide's brief).

Question. S1b found, on DEEP without the cold start, a critical window W_c' = 55-56 rows per cluster. That lies
between D and 2 D for D = 31 (plugin, the rule's estimator) and for D = 44 (the validated estimators); section 7.1 of
the account predicts that two centroids sharing a cluster cannot coexist when the window per centroid is below
about D. One data set gives one point of the law. This control puts D in by construction: mixtures whose components
have participation ratio D = 2, 4, 8, 16, 32 or 64, two centroids per component, and a measured critical window for
each D.

Data, generated:
- d = 96; C = 256 components, m = 2,000 rows each (n = 512,000).
- Component means: 3 N(0, I_96), drawn once with RandomState(7), the same for every D. Pairwise distances are about
  42, against a component RMS radius of 1, so no row is ever nearer to another component's centroids.
- Covariance diag(lambda), lambda the spectrum of S4 (lambda_i = i^-beta, beta set so that the participation ratio
  is D), scaled to trace 1.
- Rows with RandomState(1000 + D).

Start: two rows of each component drawn with RandomState(seed), then gpu_driver's start without the cold start
(start 'lloyd1', warm: one Lloyd step, masses at B p_j). k = 512.

Update: the authors' class through gpu_driver.run, mode epoch_lib (the library's shuffles, assignment and update),
no revival (tau 0), T = 3.
- B = k = 512: one row per centroid per batch on average, 1,000 updates per epoch.
- alpha0 = 2 B / (w k + B), so that the window per centroid (2 - alpha0) B / (alpha0 k) equals w, for
  w = 1, 2, 4, 8, 16, 32, 64, 128, 256 (alpha0 from 1 down to 0.0078).
- The library's cosine schedule; the window is defined at alpha0, as in S1b.

Outcome.
- starved: centroids holding fewer than 5 % of the mean size (50 rows) in an exact assignment at the end;
- lost: components left with one of their two centroids holding fewer than 5 % of the component;
- W_c(D): the window at which the median starved fraction over seeds 1-3 crosses 1 %, by log-linear interpolation
  between the bracketing windows (as P7 of S1 and A5 of S1b). Below the grid, or above it, is reported as such.

Predictions:
  W1  for every D, the median starved fraction falls as w grows (each step lower, or higher by at most two points).
  W2  for every D, W_c(D) lies between D and 2 D.
  Kill (of the window law with D as its scale): W_c(64) < 4 W_c(4). The law predicts a factor 16.

Code test: seed 99, D = 4 and 32, w = 2 and 32, before the registered run.
- First attempt, 22 Nov at 21:26. It stopped at the first record with a TypeError: the driver's record already holds
  alpha0 and B, and the script passed alpha0 again. The folder results/2026-11-22_synth_codetest_seed99/ holds only
  its meta.json.
- Fixed by taking the driver's record first, with an assertion that its alpha0 and B are the setting's. Nothing else
  was changed.
- Second attempt, 23 Nov at 03:49 (code at 70b552e): results/2026-11-23_synth_codetest_seed99/. The four runs ended,
  about 4 s each (0.7-0.8 ms per update; the first run 10 s with the warm-up), no revival, and every row's component
  kept its own pair of centroids. Starved centroids of 512 at the end (starved fraction) and lost components of 256:
  D = 4, w = 2: 0 (0 %), 0;      D = 4, w = 32: 0 (0 %), 0;
  D = 32, w = 2: 53 (10.4 %), 75; D = 32, w = 32: 0 (0 %), 0.
  At D = 32, w = 2, the count grows from update 1 (4, 8, 10, 17, 26, 50 at updates 1, 2, 3, 4, 6, 8).
  So D = 4 shows no starvation even at w = 2, below the law's D; and at D = 32 there is none at w = 32. Both point
  below W2's band, but the code test has one seed and two windows. Nothing was changed after it.

Run:  python at_scale/s4_synthetic_window.py [--profile codetest] [--seeds ...] [--out DIR] [--resume]
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', default='registered', choices=['registered', 'codetest'])
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
args = ap.parse_args()

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402
import faiss                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gpu_driver as gd                                                       # noqa: E402
from s4_effective_dimension import spectrum, pr                               # noqa: E402

DIM, C, M_ROWS, T = 96, 256, 2_000, 3
K = 2 * C
B = K
PROFILE = dict(registered=dict(D=(2, 4, 8, 16, 32, 64), w=(1, 2, 4, 8, 16, 32, 64, 128, 256), seeds=[1, 2, 3]),
               codetest=dict(D=(4, 32), w=(2, 32), seeds=[99]))[args.profile]


def mixture(D):
    """Rows (n x d float32), component of each row, and the participation ratio of the covariance."""
    mu = 3.0 * np.random.RandomState(7).standard_normal((C, DIM))
    lam = spectrum(D, DIM)
    lam = lam / lam.sum()
    rng = np.random.RandomState(1000 + D)
    z = rng.standard_normal((C, M_ROWS, DIM)) * np.sqrt(lam)[None, None, :]
    x = (mu[:, None, :] + z).reshape(-1, DIM).astype(np.float32)
    comp = np.repeat(np.arange(C), M_ROWS)
    return x, comp, float(pr(lam))


def main():
    seeds = args.seeds if args.seeds is not None else PROFILE['seeds']
    tag = 'synth_codetest_seed99' if args.profile == 'codetest' else 's4_synthetic_window'
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_{tag}")
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['D'], r['w'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    dev = torch.device('cuda')
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/s4_synthetic_window.py', profile=args.profile, d=DIM, C=C, m=M_ROWS, n=C * M_ROWS, k=K,
                B=B, T=T, D=list(PROFILE['D']), w=list(PROFILE['w']), seeds=seeds,
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    for D in PROFILE['D']:
        x, comp, D_true = mixture(D)
        n = len(x)
        xg = torch.from_numpy(x).to(dev)
        xn = (xg * xg).sum(1)
        compg = torch.from_numpy(comp).to(dev)
        for w in PROFILE['w']:
            a0 = 2 * B / (w * K + B)
            for seed in seeds:
                if (D, w, seed) in done:
                    continue
                rng = np.random.RandomState(seed)
                pick = np.concatenate([c * M_ROWS + rng.choice(M_ROWS, 2, replace=False) for c in range(C)])
                c0 = xg[torch.from_numpy(pick).to(dev)].clone()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                Cf, rec = gd.run(xg, xn, c0, seed, T, mode='epoch_lib', tau=0.0, B=B, alpha0=a0, start='lloyd1', warm=True)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                lab, _ = gd.assign(xg, Cf, xn)
                sz = torch.bincount(lab, minlength=K)
                starved = int((sz < 0.05 * n / K).sum())
                # the two centroids that started in component c are 2c and 2c + 1 (pick is ordered by component)
                own = torch.bincount(compg * K + lab, minlength=C * K).view(C, K).double()
                pair = torch.stack([own[torch.arange(C, device=dev), 2 * torch.arange(C, device=dev)],
                                    own[torch.arange(C, device=dev), 2 * torch.arange(C, device=dev) + 1]], 1)
                lost = int(((pair.min(1).values / M_ROWS) < 0.05).sum())
                cross = float(1 - pair.sum() / n)
                r = dict(rec)                                     # the driver's record (its alpha0 and B are the run's)
                assert abs(r['alpha0'] - a0) < 1e-12 and r['B'] == B
                r.update(D=D, D_true=D_true, w=w, seed=seed, starved=starved, starved_frac=starved / K, lost=lost,
                         lost_frac=lost / C, rows_not_with_own_pair=cross, seconds=t1 - t0)
                with open(runs_path, 'a') as f:
                    f.write(json.dumps(r) + '\n')
                print(f"seed {seed} D {D:>2} w {w:>3} alpha0 {a0:.4f}: starved {starved:>3} of {K}, lost {lost:>3} of {C}; "
                      f"rows outside their pair {cross:.4f}; {t1 - t0:.1f}s", flush=True)
        del xg, xn, compg
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
