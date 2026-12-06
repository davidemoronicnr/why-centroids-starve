"""S0, second half: the paper's ablation of revival at the paper's own setting, with the authors' GPU class.

AT_SCALE_PLAN.md, step S0: "Reproduce one row of the paper's ablation (DEEP, n = 10^6, k = 16,384, T = 3): no
revival +2.24 % test MSE; and its count of dead clusters without revival (4,313 of 16,384)."
Run on the laptop GPU (Davide's decision of 21 Nov 2026, evening).
Settings, predictions and criteria below were written on 21 Nov 2026 before the first run.

What the paper reports [read in the HTML version of arXiv:2611.09501]
---------------------------------------------------------------------
  Table 1 (DEEP*, n = 10^6, k = 16,384, T = 3, medians over 30 seeds, random starts)
      recipe        train 0.3613             test 0.3880
      no revival    train 0.3721 (+2.97 %)   test 0.3967 (+2.24 %)
    "Training error is measured on the codes the final epoch itself produced, over a fixed 200,000-vector
    subset, and both columns are recomputed in double precision."
  Table 14 (DEEP* 1M; the number of epochs is not stated)
      revival on    47 dead clusters (0.3 %)       imbalance 1.194   test 0.38762
      revival off   4,313 dead clusters (26.3 %)   imbalance 1.647   test 0.39448
    dead = "fewer than ten database vectors are assigned to it in the final assignment".
  These numbers come from the authors' research code on an H100 with BF16 assignment, not from the library;
  the library reproduced the paper's Table 3 (benchs/e_means/README.md of the faiss repository, section 8).

Settings
--------
  data     DEEP* 1M as the paper (at_scale/deep_data.py): 10^6 training rows and the paper's 5,000 test rows
  k, T     16,384 and 3; batch_law="throughput": B = 65,536, alpha0 = 0.3609, 48 updates
  arms     bf16   Emeans with its defaults: FP32 data, BF16 operands in the assignment (the library's default
                  on a GPU, and the format of the paper's runs)
           fp32   QuantizedEmeans(quantizer=None): native FP32
           each with revival (default threshold 0.1) and without (unused_threshold=0)
  seeds    1 to 30. Starting centroids: the library's own for the seed, the first k rows of torch.randperm from
           a CUDA generator seeded with the seed (also how the paper draws its starts). They are computed
           once per seed and given to the four runs of that seed. Seed 0 is left out: for it the library's
           first shuffle is the permutation of its starts (FINDINGS_s0_reference_2026-11-21.md, section 3.5).
  machine  laptop GPU (GeForce RTX 3050 Ti, 4 GB), the library's Triton kernels

Measured for every run
----------------------
  test MSE       the 5,000 test rows: nearest centroid in float32, distance by direct difference in float64
  train MSE (a)  as in the paper's Table 1: the last-epoch labels returned by train(), over the first 200,000
                 training rows (the paper's subset is "fixed" and not specified), distance to the final
                 centroid of the label in float64
  train MSE (b)  a final exact assignment of all 10^6 rows to the final centroids
  sizes          from the final assignment and from the last-epoch labels: clusters with fewer than ten rows
                 (the paper's "dead"), with fewer than 5 % of the mean size, empty; imbalance k*sum(n_j^2)/n^2
  revived clusters; seconds of train()
  The exact assignment runs on the GPU in float32 (product in chunks, TF32 off), as the authors' scorer does.
  It is compared once with the CPU scorer of s0_compare.py (faiss.knn) on the test rows and on the first
  200,000 training rows, and the comparison is stored.

Predictions and criteria (the tolerances are mine)
--------------------------------------------------
  R1  Cost of removing revival, bf16 arm, median over the 30 seeds of the per-seed relative difference:
      test MSE between +1.9 % and +2.6 % (paper +2.24 %); train MSE (a) between +2.6 % and +3.3 % (paper +2.97 %).
  R2  Levels with revival, bf16 arm, median over the seeds: test MSE within 0.3 % of 0.3880; train MSE (a)
      within 0.5 % of 0.3613.
  R3  Clusters with fewer than ten rows in the final assignment, bf16 arm, median over the seeds: between 23 %
      and 30 % of k without revival (paper 26.3 %); below 1 % with revival (paper 0.3 %).
  R4  The fp32 arm answers like the bf16 arm: the two medians of R1 within 0.2 percentage points of the bf16
      ones, the two of R3 within 2 percentage points.
  Expected from the reduced configuration (k = 4,096, the CPU class, FINDINGS_s0_reference_2026-11-21.md):
  +2.0 % test, +2.8 % train (b), 28 % of the clusters under ten rows.
  If R1 or R3 fail: either the library's revival does not act as the research code's did (the perturbation of
  a split is 1e-4 in the library and 2**-7 in the paper, and BF16 does not resolve 1e-4: findings, section
  2.2), which the fp32 arm tells; or Table 14 was made with another number of epochs, which T = 5 would tell.

Added after a code test, before the registered run (21 Nov 2026)
-----------------------------------------------------------------
A test of this script on seed 99, outside the registered seeds, gave for the bf16 arm: test MSE 0.38784 with
revival and 0.39617 without (+2.15 %), train MSE (a) 0.36096 and 0.37180 (+3.00 %), and 5,169 clusters under
ten rows without revival, 31.5 % of k (26 with revival). The levels and the cost of removing revival are those
of Table 1; the count is above Table 14's 4,313 and outside the range of R3. Table 14's test errors (0.38762
with revival, 0.39448 without) are also not those of a run at T = 3: the paper's Table 5 gives 0.38788 at
3 epochs and 0.38692 at 5 for DEEP* 1M. R3 is kept as written. Added, to find out whether Table 14 is another
number of epochs:
  T-scan   the bf16 arm at T = 4 and at T = 5, seeds 1 to 10, with and without revival (option --epochs)
  R5       (a guess) one of T = 4, T = 5 matches Table 14 on its three numbers together and T = 3 does not:
           median test MSE with revival within 0.1 % of 0.38762, without revival within 0.2 % of 0.39448,
           clusters under ten rows without revival within 2 percentage points of 26.3 %.
           If none does, the library and the research code leave different numbers of dead clusters, for a
           reason that this step does not identify.

Added after the registered run and the T-scan were analysed (21 Nov 2026): exploratory, no criterion
----------------------------------------------------------------------------------------------------
The registered run reproduced Table 1 and the row of Table 14 with revival, and gave 31.3 % of the clusters
under ten rows without revival where Table 14 has 26.3 %; T = 4 and T = 5 gave 31.4 % and 31.6 %. Two more
runs, to understand that count:
  --batch-law quality   the paper's setting with the batch divided by 8 (B = 8,192), bf16, seeds 1 to 10: is
                        the row of Table 14 without revival a run with the smaller batch?
  --profile reduced     n = 250,000 and k = 4,096 (the first training rows), bf16, seeds 1 to 30: the same code
                        and the same kind of starts at a quarter of k and the same 61 points per cluster. The
                        CPU class left 28 to 29 % of the clusters under ten points there (findings, section 3).

Output: results/<date>_s0_paper_row/meta.json and runs.jsonl (one line per run, appended as it ends); the
folder name ends in _T4 or _T5 for the T-scan, in _quality and in _reduced for the two exploratory runs. An existing folder is reused only with --resume, which adds the
missing runs.
Analysis: at_scale/s0_paper_row_analyse.py.

Run:  python at_scale/s0_paper_row.py
      python at_scale/s0_paper_row.py --epochs 4 --arms bf16 --seeds 1 2 3 4 5 6 7 8 9 10     (and --epochs 5)
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

SEEDS = list(range(1, 31))
ARMS = ['bf16', 'fp32']
SUBSET = 200_000

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--out', default=None, help='output folder (default results/<today>_s0_paper_row)')
ap.add_argument('--resume', action='store_true', help='add the missing runs to an existing folder')
ap.add_argument('--seeds', type=int, nargs='*', default=None, help='subset of the seeds (for tests)')
ap.add_argument('--arms', nargs='*', default=None, help='subset of the arms (for tests)')
ap.add_argument('--epochs', type=int, default=3, help='T (3: the registered run; 4 and 5: the T-scan)')
ap.add_argument('--batch-law', default='throughput', choices=['throughput', 'quality'], help='exploratory')
ap.add_argument('--profile', default='paper', choices=['paper', 'reduced'], help='reduced: exploratory')
args = ap.parse_args()
T = args.epochs
N, K = (1_000_000, 16_384) if args.profile == 'paper' else (250_000, 4_096)
SUBSET = min(SUBSET, N)
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '4'

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402
from faiss.contrib.e_means import Emeans, QuantizedEmeans                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402

faiss.omp_set_num_threads(4)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


@torch.no_grad()
def gpu_assign(x, c, chunk=8192):
    """Nearest centroid of every row of x, in float32: argmin over j of |c_j|^2 - 2 x.c_j."""
    cn = (c.double() ** 2).sum(1).float()
    lab = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        p = x[s:s + chunk] @ c.t()
        p.mul_(-2.0).add_(cn[None, :])
        lab[s:s + chunk] = p.argmin(1)
    return lab


@torch.no_grad()
def gpu_mse(x, c, lab, chunk=65536):
    """Mean squared distance from each row to the centroid of its label, by direct difference in float64."""
    tot = torch.zeros((), dtype=torch.float64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        diff = x[s:s + chunk].double() - c[lab[s:s + chunk]].double()
        tot += (diff * diff).sum()
    return float(tot) / x.shape[0]


def cpu_score(X, C, chunk=65536):
    """The scorer of s0_compare.py: (MSE, labels) with faiss.knn in float32 and float64 differences."""
    C = np.ascontiguousarray(C, dtype=np.float32)
    lab = faiss.knn(X, C, 1)[1].ravel()
    tot = 0.0
    for s in range(0, len(X), chunk):
        diff = X[s:s + chunk].astype(np.float64) - C[lab[s:s + chunk]].astype(np.float64)
        tot += float(np.einsum('nd,nd->', diff, diff))
    return tot / len(X), lab


def sizes_stats(sz, n, k):
    sz = sz.double()
    return dict(dead_lt10=int((sz < 10).sum()), starved_lt5pct=int((sz < 0.05 * n / k).sum()),
                empty=int((sz == 0).sum()), imbalance=float(k * (sz ** 2).sum() / n ** 2))


def make(arm, d, seed, revive):
    kw = dict(nepochs=T, batch_law=args.batch_law, seed=seed, unused_threshold=0.1 if revive else 0.0)
    return Emeans(d, K, **kw) if arm == 'bf16' else QuantizedEmeans(d, K, quantizer=None, **kw)


def main():
    seeds = SEEDS if args.seeds is None else args.seeds
    arms = ARMS if args.arms is None else args.arms
    assert set(arms) <= set(ARMS), arms
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_s0_paper_row"
                                   + ('' if T == 3 else f'_T{T}') + ('' if args.batch_law == 'throughput' else '_quality')
                                   + ('' if args.profile == 'paper' else '_reduced'))
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done, have_check = set(), False
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume to add missing runs, or --out)")
        if os.path.exists(runs_path):
            old = [json.loads(l) for l in open(runs_path)]
            done = {(r['arm'], r['seed'], r['revival']) for r in old if 'revival' in r}
            have_check = any('check' in r for r in old)
    os.makedirs(out, exist_ok=True)

    assert torch.cuda.is_available(), "this script needs the GPU"
    data_check = deep_data.check()
    assert all(data_check.values()), data_check
    X, Xte = deep_data.load(N, verify=False)
    d = X.shape[1]
    xg, xte = torch.from_numpy(X.copy()).cuda(), torch.from_numpy(Xte.copy()).cuda()

    def git(*a):
        try:
            return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ''

    prop = torch.cuda.get_device_properties(0)
    import triton
    meta = dict(
        script='at_scale/s0_paper_row.py', n=N, k=K, T=T, d=d, seeds=seeds, arms=arms, subset=SUBSET,
        profile=args.profile, batch_law=args.batch_law,
        started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
        gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB, capability {prop.major}.{prop.minor}",
        versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                      torch=torch.__version__, triton=triton.__version__),
        git_commit=git('rev-parse', '--short', 'HEAD'), git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
        data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=data_check, n_test=int(len(Xte))),
    )
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)

    def append(rec):
        with open(runs_path, 'a') as f:
            f.write(json.dumps(rec) + '\n')

    for seed in seeds:
        gen = torch.Generator(device='cuda').manual_seed(seed)
        c0 = xg[torch.randperm(N, generator=gen, device='cuda')[:K]].clone()
        for arm in arms:
            for revive in (True, False):
                if (arm, seed, revive) in done:
                    continue
                m = make(arm, d, seed, revive)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                C, labels = m.train(xg, init_centroids=c0)
                torch.cuda.synchronize()
                secs = time.perf_counter() - t0
                peak = torch.cuda.max_memory_allocated() / 2 ** 20
                C = C.detach().float().contiguous()
                lab_fin = gpu_assign(xg, C)
                rec = dict(
                    arm=arm, seed=seed, revival=revive,
                    test_mse=gpu_mse(xte, C, gpu_assign(xte, C)),
                    train_mse_last_codes_subset=gpu_mse(xg[:SUBSET], C, labels[:SUBSET]),
                    train_mse_final=gpu_mse(xg, C, lab_fin),
                    final=sizes_stats(torch.bincount(lab_fin, minlength=K), N, K),
                    last_epoch=sizes_stats(torch.bincount(labels, minlength=K), N, K),
                    revived=int(m.n_splits), seconds=round(secs, 2), peak_gpu_mib=round(peak),
                    kernels=m.recipe.get('assignment_backend'), B=int(m.recipe['batch_size']),
                    alpha0=float(m.recipe['alpha0']), updates=int(m.recipe['total_steps']),
                    finite=bool(torch.isfinite(C).all()))
                append(rec)
                print(f"seed {seed:>2} {arm} {'revival' if revive else 'no rev.'} test {rec['test_mse']:.6f} "
                      f"train(a) {rec['train_mse_last_codes_subset']:.6f} train(b) {rec['train_mse_final']:.6f} "
                      f"<10 rows {rec['final']['dead_lt10']:>5} revived {rec['revived']:>5} {secs:5.1f}s", flush=True)

                if not have_check:
                    have_check = True
                    # the GPU scorer against the CPU scorer of s0_compare.py, and the starts against the library's own
                    Cn = C.cpu().numpy()
                    te_cpu, lab_te_cpu = cpu_score(Xte, Cn)
                    tr_cpu, lab_tr_cpu = cpu_score(X[:SUBSET], Cn)
                    lab_te_gpu = gpu_assign(xte, C).cpu().numpy()
                    chk = dict(check='scorer', seed=seed, arm=arm,
                               test_mse_gpu=rec['test_mse'], test_mse_cpu=te_cpu,
                               test_labels_equal=float(np.mean(lab_te_gpu == lab_te_cpu)),
                               train_subset_mse_gpu=gpu_mse(xg[:SUBSET], C, lab_fin[:SUBSET]), train_subset_mse_cpu=tr_cpu,
                               train_subset_labels_equal=float(np.mean(lab_fin[:SUBSET].cpu().numpy() == lab_tr_cpu)))
                    m2 = make('bf16', d, seed, True)
                    C2, _ = m2.train(xg)
                    m3 = make('bf16', d, seed, True)
                    C3, _ = m3.train(xg, init_centroids=c0)
                    chk['library_own_start_equals_given_start'] = bool(torch.equal(C2, C3))
                    append(chk)
                    print("checks:", json.dumps(chk), flush=True)
                    del m2, m3, C2, C3
                del m, C, labels, lab_fin
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
