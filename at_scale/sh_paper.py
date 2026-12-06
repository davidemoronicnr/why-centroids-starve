"""S-H of AT_SCALE_PLAN.md (section 4b) at the paper's setting, through the authors' GPU class (Davide, 22 Nov).

Settings and predictions written on 22 Nov 2026 before this script was run: the predictions 1-3 and the kill are
those of the plan's entry (written after probe 11 and before any run at scale); prediction 5 was added after the
reduced pass (results/2026-11-22_sh_hartigan_reduced/), which it extrapolates.

Implementation: at_scale/gpu_driver.py. The authors' QuantizedEmeans (FP32) on the laptop GPU, driven batch by
batch; both rules use our float32 assignment on the library's shuffles (mode 'epoch_own'; S1 showed it gives the
library's own result for the nearest-centroid rule); the library's update, schedule and mass-based revival.
  L   nearest centroid
  H   argmin_j w_j |x - c_j|^2, w_j = m_j / (m_j + 1), m_j = N_j^2 / Q_j (Kish), floor 1; Q_j tracked next to the
      library's masses N_j; at a split the donor and the child get Q_donor / 4
DEEP* 1M, n = 10^6, k = 16,384, T = 3, the fitted recipe (B = 65,536, alpha0 = 0.360899, 48 updates); seeds 1 to 10
with the starts of S1 (the library's own for the seed). Variants: L_rev, L_norev, H_rev, H_norev (revival at
unused_threshold 0.1 or off), and lloyd25 (Lloyd, 25 iterations from the same starts, float32 assignment, empty
clusters keep their centroid).

Measured: starved fraction (below 5 % of the mean size) at checkpoints; revivals at each check, and the share of the
clusters revived at the first check that received at most one row in the first batch; train and test MSE (the
paper's 5,000 test rows), and after 20 further Lloyd iterations from the final centroids; the split-merge audit of
the plan (S3 entry: r, its first-order gain, PISCES's r_P) on the final centroids. gpu_driver.audit was checked
against brute force and against PISCES's own function (results/2026-11-22_audit_check/check.txt).

Predictions and kill
  1  Without revival, H leaves at most a fifth of L's starved fraction at the end (medians).
  2  With revival, H fires at most a third as many revivals as L (medians).
  3  The cost of removing revival (train MSE without against with, per seed, median) is for H at most a third of L's.
  5  (added after the reduced pass) H with revival ends below L with revival in train MSE (median of the per-seed
     relative differences below 0), and within 0.1 % of it in test MSE.
  Kill  H without revival starves at least half as much as L: the bias is not the driver of starvation on DEEP.
  No prediction on the audit.

Seen before the registered run: a code test at the reduced configuration on seed 99, all variants
(results/2026-11-22_shp_s3_codetest_seed99/sh_paper/), after the predictions were written. Train / test MSE:
L_rev 0.403186 / 0.432474 (1,646 revivals), H_rev 0.401902 / 0.432725 (4 revivals), H_norev 0.401857 / 0.432676,
lloyd25 0.404478 / 0.433185; audit r: L_rev 177, H_rev 63, lloyd25 206, L_norev 1,279. Nothing was changed.

Output: results/<date>_sh_paper/meta.json and runs.jsonl; an existing folder is reused only with --resume.
Analysis: at_scale/sh_paper_analyse.py.

Run:  python at_scale/sh_paper.py
      python at_scale/sh_paper.py --profile reduced --seeds 99 --out <scratch folder>     (code test)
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
SEEDS = list(range(1, 11))
VARIANTS = {'L_rev': ('nearest', 0.1), 'L_norev': ('nearest', 0.0), 'H_rev': ('hartigan_kish', 0.1),
            'H_norev': ('hartigan_kish', 0.0), 'lloyd25': None}
N, K = (1_000_000, 16_384) if args.profile == 'paper' else (250_000, 4_096)
T = 3


def main():
    seeds = SEEDS if args.seeds is None else args.seeds
    names = list(VARIANTS) if args.variants is None else args.variants
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_sh_paper")
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed']) for r in map(json.loads, open(runs_path))}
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
    meta = dict(script='at_scale/sh_paper.py', profile=args.profile, n=N, k=K, T=T, seeds=seeds, variants=names,
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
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
        for name in names:
            if (name, seed) in done:
                continue
            t0 = time.perf_counter()
            if VARIANTS[name] is None:
                C = gd.lloyd(xg, xn, c0, 25)
                rec = dict(updates=25)
            else:
                rule, tau = VARIANTS[name]
                C, rec = gd.run(xg, xn, c0, seed, T, mode='epoch_own', rule=rule, tau=tau)
            sc = gd.score(xg, xn, xte, xten, C)
            C20 = gd.lloyd(xg, xn, C, 20)
            sc20 = gd.score(xg, xn, xte, xten, C20)
            au = gd.audit(xg, xn, C)
            line = dict(variant=name, seed=seed, **rec, **sc, train_mse_after20=sc20['train_mse'],
                        test_mse_after20=sc20['test_mse'], audit=au, seconds=round(time.perf_counter() - t0, 1),
                        finite=bool(torch.isfinite(C).all()))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(line) + '\n')
            print(f"seed {seed:>2} {name:<8} starved {sc['final']['starved']:>5}; revivals "
                  f"{rec.get('revivals', {}).get('total', 0):>5}; train {sc['train_mse']:.6f} test {sc['test_mse']:.6f}; "
                  f"+20 Lloyd {sc20['train_mse']:.6f}; audit r {au['r']} r_P {au['r_P']}; {line['seconds']:6.1f}s", flush=True)
            del C, C20
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
