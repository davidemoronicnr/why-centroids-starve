"""S3 of AT_SCALE_PLAN.md: the 2 x 2 table (sampling noise x revival), with independent batches and two more arms.

Settings and predictions written on 22 Nov 2026 before this script was run, after S1, S1b, S2 and S-H (reduced
configuration) had been analysed, and with Davide's agreement to the two extra arms (22 Nov). The plan's prediction
("only mini-batches with revival beat Lloyd by more than a fraction of a per cent", from probe 9's -3.8 %) is
reworded below, because on DEEP the full algorithm ends only 0.3-0.5 % below Lloyd (S0, S2).

Implementation: at_scale/gpu_driver.py (the authors' QuantizedEmeans in FP32 on the laptop GPU, driven batch by
batch; its audit checked against brute force and PISCES's function, results/2026-11-22_audit_check/check.txt).
DEEP* 1M, n = 10^6, k = 16,384; T = 3 and T = 5 with the fitted recipes (B = 65,536; alpha0 = 0.360899, 48 updates at
T = 3; alpha0 = 0.341929, 80 updates at T = 5); seeds 1 to 5 with the starts of S1 (the library's own for the seed).

Cells and arms (revival = the library's mass-based revival at unused_threshold 0.1)
  mb_rev      the e-means update: the library's statistics on shuffled epochs, revival
  mb_norev    the same without revival
  full_rev    the same schedule with every update on the full data (our statistics scaled by B_t / n), revival
  full_norev  the same without revival
  iid_rev     the library's statistics on independent batches drawn with replacement, revival
  wl_rev      arm 1, no cold start: one Lloyd iteration from the starts, the masses set to B p_j of that partition,
              then the e-means update with revival. It uses one more pass over the data than the others.
  H_rev       arm 2, Hartigan's rule: assignment by w_j |x - c_j|^2 with w_j = m_j / (m_j + 1), m_j Kish's effective
              size (as in S-H), on the same shuffles, revival
  lloyd25     Lloyd, 25 iterations from the same starts (the reference; the same for both T)
Measured for every run: train and test MSE (the paper's 5,000 test rows); the same after 20 further Lloyd iterations
from the final centroids (for lloyd25 that is Lloyd at 45 iterations); starved fraction; revivals; the split-merge
audit of the plan (r, its first-order gain, PISCES's r_P) on the final centroids.

Predictions and criteria (G(x) = the median over seeds of the per-seed relative train-MSE difference of x against
lloyd25; negative = better than Lloyd)
  1  (the 2 x 2) At T = 3 and at T = 5: mb_rev ends below lloyd25 in train and in test MSE (medians of the per-seed
     relative differences); mb_norev, full_rev and full_norev end above lloyd25 in train MSE.
  Kill  full_rev within 0.1 % of mb_rev in train MSE (median of the per-seed relative differences), at T = 3 or at
     T = 5: then the gain does not need sampling noise, and the account of section 7 falls.
  2  (a better basin) After 20 further Lloyd iterations mb_rev is still below Lloyd at 45 iterations in train MSE, at
     both T.
  3  (independent batches) iid_rev ends below lloyd25 in train MSE at both T.
  4  (the audit) mb_rev leaves at most half as many beneficial moves r as lloyd25; full_rev and full_norev leave as
     many as lloyd25 within a factor 1.5; mb_norev leaves at least as many as its starved clusters (medians, T = 3 and
     T = 5). Kill of the audit's reading: mb_rev within a factor 1.5 of lloyd25's r.
  5  (arm 1, a decision rule rather than a prediction) With g = -G (the gain over Lloyd): if g(wl_rev) < g(mb_rev) / 2,
     the re-seeding of the clusters starved by the cold start is the main source of e-means' gain over Lloyd; if
     g(wl_rev) > 0.8 g(mb_rev), the gain does not need the cold start; in between, both contribute. Read at T = 3,
     reported at T = 5.
  6  (arm 2, extrapolated from S-H at the reduced configuration) H_rev ends below mb_rev in train MSE (median of the
     per-seed relative differences below 0) and within 0.1 % of it in test MSE, at both T.

Seen before the registered run: a code test at the reduced configuration on seed 99, T = 3, all cells
(results/2026-11-22_shp_s3_codetest_seed99/s3_table/), after the predictions were written. Train MSE against
lloyd25 (0.404478): mb_rev 0.403169, mb_norev 0.415318, full_rev 0.405984, full_norev 0.406148, iid_rev 0.411609
(above Lloyd; 0.402363 after 20 more Lloyd iterations), wl_rev 0.402931 (572 revivals), H_rev 0.401902; audit r:
lloyd25 206, mb_rev 182, full_rev 236, mb_norev 1,279. Nothing was changed.

Output: results/<date>_s3_table/meta.json and runs.jsonl; an existing folder is reused only with --resume.
Analysis: at_scale/s3_analyse.py.

Run:  python at_scale/s3_table.py
      python at_scale/s3_table.py --profile reduced --seeds 99 --epochs 3 --out <scratch folder>     (code test)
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
ap.add_argument('--profile', default='paper', choices=['paper', 'reduced'])
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
ap.add_argument('--variants', nargs='*', default=None)
ap.add_argument('--epochs', type=int, nargs='*', default=[3, 5])
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
SEEDS = list(range(1, 6))
CELLS = {
    'mb_rev': dict(mode='epoch_lib', tau=0.1), 'mb_norev': dict(mode='epoch_lib', tau=0.0),
    'full_rev': dict(mode='full', tau=0.1), 'full_norev': dict(mode='full', tau=0.0),
    'iid_rev': dict(mode='iid_lib', tau=0.1),
    'wl_rev': dict(mode='epoch_lib', tau=0.1, start='lloyd1', warm=True),
    'H_rev': dict(mode='epoch_own', rule='hartigan_kish', tau=0.1),
}
N, K = (1_000_000, 16_384) if args.profile == 'paper' else (250_000, 4_096)


def main():
    seeds = SEEDS if args.seeds is None else args.seeds
    names = list(CELLS) + ['lloyd25'] if args.variants is None else args.variants
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_s3_table")
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed'], r['T']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load(N, verify=False)
    dev = torch.device('cuda')
    xg, xte = torch.from_numpy(X.copy()).to(dev), torch.from_numpy(Xte.copy()).to(dev)
    xn, xten = (xg * xg).sum(1), (xte * xte).sum(1)
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/s3_table.py', profile=args.profile, n=N, k=K, epochs=args.epochs, seeds=seeds,
                variants=names, cells=CELLS, started=datetime.datetime.now().isoformat(timespec='seconds'),
                host=platform.node(), gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              faiss_install='PyPI wheel faiss-cpu, not built from source', torch=torch.__version__,
                              triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=check, n_test=int(len(Xte))))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    for seed in seeds:
        c0 = xg[torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:K]].clone()
        jobs = [('lloyd25', 0)] if 'lloyd25' in names else []
        jobs += [(nm, T) for T in args.epochs for nm in names if nm != 'lloyd25']
        for name, T in jobs:
            if (name, seed, T) in done:
                continue
            t0 = time.perf_counter()
            if name == 'lloyd25':
                C = gd.lloyd(xg, xn, c0, 25)
                rec = dict(updates=25)
            else:
                C, rec = gd.run(xg, xn, c0, seed, T, **CELLS[name])
            sc = gd.score(xg, xn, xte, xten, C)
            C20 = gd.lloyd(xg, xn, C, 20)
            sc20 = gd.score(xg, xn, xte, xten, C20)
            au = gd.audit(xg, xn, C)
            line = dict(variant=name, seed=seed, T=T, **rec, **sc, train_mse_after20=sc20['train_mse'],
                        test_mse_after20=sc20['test_mse'], audit=au, seconds=round(time.perf_counter() - t0, 1),
                        finite=bool(torch.isfinite(C).all()))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(line) + '\n')
            print(f"seed {seed} T={T} {name:<10} starved {sc['final']['starved']:>5}; revivals "
                  f"{rec.get('revivals', {}).get('total', 0):>5}; train {sc['train_mse']:.6f} test {sc['test_mse']:.6f}; "
                  f"+20 Lloyd {sc20['train_mse']:.6f}; r {au['r']} r_P {au['r_P']}; {line['seconds']:6.1f}s", flush=True)
            del C, C20
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
