"""S1 of AT_SCALE_PLAN.md: starvation on real embeddings, its noise control, and its dependence on the window.

Settings, predictions and criteria below were written on 21 Nov 2026 before the registered run.

The question
------------
Section 7 of EXPLAINING_EMEANS.md: under the e-means update, two centroids on the same cluster cannot coexist when
the window per centroid is small against the cluster's effective dimension; one of them starves. The mechanism
needs sampling noise, and revival recycles the starved centroids. S1 asks, on DEEP* with the authors' code: does
the update without revival leave starved clusters, does the same schedule on the full data (no sampling noise)
leave none, and how does the starved fraction depend on the window?

Implementation
--------------
The authors' GPU class (faiss.contrib.e_means.QuantizedEmeans, quantizer=None: FP32 assignment, Triton kernels)
on the laptop GPU (Davide's decision of 21 Nov), driven batch by batch through its public loop
(begin / accumulate / update / end_epoch / finalize). at_scale/s1_feasibility.py checked that this loop
reproduces the library's train() bit for bit (BF16, both for the fitted recipe and a manual one;
results/2026-11-21_s1_codetest_seed99/feasibility.txt). Where a variant needs statistics the library does not
make (epoch_own, full), they are computed here, in the library's layout (sums and counts of a k x (d+1) float32
buffer), and passed to the library's update(), whose docstring leaves the statistics to the caller. All
assignments of every variant are FP32. The class runs without revival (unused_threshold = 0) in every variant.

  data     DEEP* 1M as the paper (at_scale/deep_data.py): n = 1,000,000 training rows, the paper's 5,000 test rows
  k, T     16,384 and 3. Fitted recipe: B = 65,536, alpha0 = 0.360899, 48 updates (16 per epoch, the last one
           on the 16,960 rows left), peak window per cluster (2 - alpha0) B / (alpha0 k) = 18.2 rows
  seeds    1 to 10. Starting centroids: the library's own for the seed (the first k rows of torch.randperm from a
           CUDA generator seeded with the seed), computed once per seed and given to every variant of that seed

Variants at the fitted recipe
  epoch      shuffled epochs, the library's own shuffles and statistics: the e-means update without revival
  epoch_own  the same shuffles, statistics from our float32 assignment: control of the assignment code
  iid        batches of the same sizes drawn independently, uniformly and with replacement (a CUDA generator
             seeded with 1,000,003 * seed + 17), the library's statistics: control of the shuffled-epoch structure
  full       the same schedule, every update on the full data: sums and counts of all n rows (our float32
             assignment) multiplied by B_t / n, B_t the size the recipe gives that batch: the noise control
  lloyd25    Lloyd's algorithm, 25 iterations, our float32 assignment, empty clusters keep their centroid

Window sweep (shuffled epochs, the library's statistics; f is the factor on the peak window per cluster)
  alpha_x{f}   B = 65,536 and alpha0 = 2 / (1 + f (2 - a) / a) with a = 0.360899, for f = 1/4, 1/2, 2, 4:
               alpha0 = 0.9377, 0.6022, 0.1983, 0.1043, always 48 updates
  batch_x{f}   alpha0 = 0.360899 and B = f x 65,536 for f = 1/4, 1/2, 2, 4: 186, 93, 24, 12 updates
  f = 4 is the largest factor both paths allow at T = 3 without the run ending with the centroids far from
  converged on the alpha path (alpha0 would exceed 1 below f = 0.22).

Measured
--------
Checkpoints: the starting centroids (u = 0), the centroids after update u for u in {1, 2, 3, 4, 6, 8, 12, 16,
24, 32, 48, 64, 96, 128} up to the last update, after the last update, and the closing means returned by
finalize() ("closing"); for lloyd25 after iterations {1, 2, 3, 4, 6, 8, 12, 16, 24, 25}. At each checkpoint, an
exact float32 assignment of all n rows gives the cluster sizes:
  starved   clusters holding less than 5 % of the mean size, 0.05 n / k = 3.05 rows (the definition of S1)
  lt10      clusters with fewer than ten rows (the paper's "dead clusters", Appendix H.2)
  empty, imbalance k sum(n_j^2) / n^2, train MSE (float32 distances), and how many of the starved clusters were
  already starved at u = 0; for the e-means variants also the EMA masses N_j: how many are below 0.1 and below
  0.05 of their mean (what revival would see).
At the end (closing means): test MSE on the 5,000 test rows and train MSE on all rows, nearest centroid in float32
and distance by direct difference in float64 (the authors' scorer); sizes as above. "The starved fraction at the
end" below is the starved count at the closing checkpoint divided by k.

Known before this run (not predictions)
---------------------------------------
- S0, the paper's row (FP32 arm, train() of the same class, 30 seeds, no revival): median 4,686 clusters starved
  at the end (28.6 % of k) and 31.4 % with fewer than ten rows (results/2026-11-21_s0_paper_row/analysis.txt).
- The code test on seed 99 at the reduced configuration (n = 250,000, k = 4,096, FP32, no revival): starved at the
  end, epoch 1,127 (27.5 % of k), epoch_own 1,126, iid 1,237 (30.2 %), full 11 (0.27 %)
  (results/2026-11-21_s1_codetest_seed99/feasibility.txt). Predictions P1, P3 and P4 were written after seeing
  these four numbers; the prediction "none without noise" is the plan's, written before.
- A code test of this script (seed 99, reduced configuration, all variants) ran after the predictions below were
  written and before the registered run (results/2026-11-21_s1_codetest_seed99/s1_script_test/). It showed, for
  the starved clusters at the end: 13 of 4,096 at the start of every variant; epoch 1,127; full 11; lloyd25 10;
  alpha_x0.25 to alpha_x4: 2,065, 1,541, (1,127), 931, 869; batch_x0.25 to batch_x4: 2,290, 1,844, (1,127),
  479, 153. No setting and no prediction was changed after it.

Predictions and criteria
------------------------
  P1  (the central test) full leaves less than 1 % of the clusters starved at the end, in every seed; epoch leaves
      at least 20 %, in every seed. Kill of the noise account of starvation on DEEP: the median of full is 10 % or
      more. Between 1 % and 10 %: noise is not the whole cause.
  P2  lloyd25 leaves less than 1 % starved at the end (median).
  P3  iid leaves at least as many starved clusters as epoch (medians).
  P4  epoch_own and epoch differ by at most one percentage point (medians).
  P5  (time course; from the account, in which starvation happens while the window is small, and from probe 9b,
      where 91 % of the revivals came in the first third of the run) in epoch, the median starved fraction after
      update 16, a third of the run, is at least two thirds of its value at the end.
  P6  (window sweep, direction) along each path the median starved fraction at the end falls as f grows from 1/4
      to 4: each step lower, or within one percentage point of the previous one.
  P7  (window sweep, critical window) W_c is the smallest peak window per cluster at which the median starved
      fraction at the end is below 1 %, by linear interpolation of that median against log(window) between
      neighbouring settings of one path (fitted recipe included); computed for each path; "above the sweep" if no
      setting is below 1 %. The account predicts W_c between D and 2 D, D the effective dimension of the clusters.
      D is measured in S4, on the clusters of the lloyd25 solution of seed 1 that hold at least 20 rows, with a
      participation-ratio estimator validated in S4 on synthetic clusters of known participation ratio before it
      is applied to DEEP. W_c will be known when S4's estimator is chosen; the validation is the safeguard.

Output: results/<date>_s1_starvation/meta.json and runs.jsonl (one line per run, appended as it ends). An existing
folder is reused only with --resume, which adds the missing runs. Analysis: at_scale/s1_analyse.py.

Run:  python at_scale/s1_starvation.py
      python at_scale/s1_starvation.py --profile reduced --seeds 99 --out <scratch folder>     (code test)
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

SEEDS = list(range(1, 11))
LAW_VARIANTS = ['epoch', 'epoch_own', 'iid', 'full', 'lloyd25']
FACTORS = [0.25, 0.5, 2.0, 4.0]
SWEEP = [f'alpha_x{f:g}' for f in FACTORS] + [f'batch_x{f:g}' for f in FACTORS]
VARIANTS = LAW_VARIANTS + SWEEP
CHECK = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
LLOYD_CHECK = [1, 2, 3, 4, 6, 8, 12, 16, 24, 25]
CHUNK = 4096

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', default='paper', choices=['paper', 'reduced'], help='reduced: code tests only')
ap.add_argument('--out', default=None, help='output folder (default results/<today>_s1_starvation)')
ap.add_argument('--resume', action='store_true', help='add the missing runs to an existing folder')
ap.add_argument('--seeds', type=int, nargs='*', default=None, help='subset of the seeds (code tests)')
ap.add_argument('--variants', nargs='*', default=None, help='subset of the variants (code tests)')
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '4'

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402
from faiss.contrib.e_means import QuantizedEmeans                             # noqa: E402
from faiss.contrib.e_means.base import _epoch_seed, _resolve_recipe, _scheduled_alpha   # noqa: E402
from faiss.contrib.e_means.e_means_torch import _torch_generator             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
N, K = (1_000_000, 16_384) if args.profile == 'paper' else (250_000, 4_096)
T = 3


@torch.no_grad()
def assign(x, c, xn):
    """Nearest centroid of every row of x in float32 (argmin of |c|^2 - 2 x.c), and the float32 squared distance."""
    cn = (c * c).sum(1)
    lab = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    dmin = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    for s in range(0, x.shape[0], CHUNK):
        p = torch.addmm(cn[None, :], x[s:s + CHUNK], c.t(), beta=1, alpha=-2)
        dmin[s:s + CHUNK], lab[s:s + CHUNK] = p.min(1)
    return lab, (dmin + xn).clamp_min_(0)


@torch.no_grad()
def mse64(x, c, lab, chunk=65536):
    tot = torch.zeros((), dtype=torch.float64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        diff = x[s:s + chunk].double() - c[lab[s:s + chunk]].double()
        tot += (diff * diff).sum()
    return float(tot) / x.shape[0]


@torch.no_grad()
def stats_of(rows, lab, scale, k, d):
    """Batch statistics in the library's layout: sums and counts as views of one k x (d+1) float32 buffer."""
    buf = torch.zeros((k, d + 1), dtype=torch.float32, device=rows.device)
    buf[:, :-1].index_add_(0, lab, rows)
    buf[:, -1].index_add_(0, lab, torch.ones(lab.shape[0], dtype=torch.float32, device=rows.device))
    if scale != 1.0:
        buf.mul_(scale)
    return buf


def window_settings(B_law, a_law):
    s = {}
    for f in FACTORS:
        s[f'alpha_x{f:g}'] = dict(B=B_law, alpha0=2.0 / (1.0 + f * (2.0 - a_law) / a_law), factor=f, path='alpha')
        s[f'batch_x{f:g}'] = dict(B=int(round(f * B_law)), alpha0=a_law, factor=f, path='batch')
    return s


def main():
    seeds = SEEDS if args.seeds is None else args.seeds
    names = VARIANTS if args.variants is None else args.variants
    assert set(names) <= set(VARIANTS), names
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_s1_starvation")
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume to add missing runs, or --out)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)

    assert torch.cuda.is_available(), "this script needs the GPU"
    data_check = deep_data.check()
    assert all(data_check.values()), data_check
    X, Xte = deep_data.load(N, verify=False)
    d = X.shape[1]
    dev = torch.device('cuda')
    xg, xte = torch.from_numpy(X.copy()).to(dev), torch.from_numpy(Xte.copy()).to(dev)
    xn, xten = (xg * xg).sum(1), (xte * xte).sum(1)
    B_law, a_law = _resolve_recipe(N, K, T, 'throughput', None, None)
    sweep = window_settings(B_law, a_law)
    starved_min = 0.05 * N / K

    def git(*a):
        try:
            return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ''

    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(
        script='at_scale/s1_starvation.py', profile=args.profile, n=N, k=K, T=T, d=d, seeds=seeds, variants=names,
        law=dict(B=int(B_law), alpha0=float(a_law)), sweep={v: sweep[v] for v in SWEEP}, checkpoints=CHECK,
        lloyd_checkpoints=LLOYD_CHECK, starved_threshold_rows=starved_min,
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

    def sizes(lab):
        sz = torch.bincount(lab, minlength=K)
        st = sz < starved_min
        return sz, st, dict(starved=int(st.sum()), lt10=int((sz < 10).sum()), empty=int((sz == 0).sum()),
                            imbalance=float(K * (sz.double() ** 2).sum() / N ** 2))

    def checkpoint(u, C, starved0, usage=None, assigned=None):
        lab, dmin = assign(xg, C, xn) if assigned is None else assigned
        _, st, rec = sizes(lab)
        rec = dict(u=u, **rec, train_mse_f32=float(dmin.double().mean()))
        if starved0 is not None:
            rec['starved_also_at_0'] = int((st & starved0).sum())
        if usage is not None:
            mean = usage.double().mean()
            rec['mass_lt_0.1'] = int((usage.double() < 0.1 * mean).sum())
            rec['mass_lt_0.05'] = int((usage.double() < 0.05 * mean).sum())
        return rec, lab, st

    def final(C, lab):
        _, _, rec = sizes(lab)
        return dict(test_mse=mse64(xte, C, assign(xte, C, xten)[0]), train_mse=mse64(xg, C, lab), final=rec)

    for seed in seeds:
        c0 = xg[torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:K]].clone()
        ck0, _, starved0 = checkpoint(0, c0, None)
        for name in names:
            if (name, seed) in done:
                continue
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            if name == 'lloyd25':
                C, cks, t_run = c0.clone(), [dict(ck0)], 0.0
                assigned = assign(xg, C, xn)
                for it in range(1, 26):
                    sums = stats_of(xg, assigned[0], 1.0, K, d)
                    cnt = sums[:, -1]
                    C = torch.where((cnt > 0)[:, None], sums[:, :-1] / cnt.clamp_min(1)[:, None], C)
                    assigned = assign(xg, C, xn)            # the assignment of the centroids after iteration it
                    if it in LLOYD_CHECK:
                        rec, lab_c, _ = checkpoint(it, C, starved0, assigned=assigned)
                        cks.append(rec)
                info = dict(mode='lloyd', B=N, alpha0=1.0, updates=25, window_per_cluster_peak=None, sum_alpha=25.0)
                res = final(C, lab_c)
            else:
                mode = name if name in LAW_VARIANTS else 'epoch'
                B, a0 = (B_law, a_law) if name in LAW_VARIANTS else (sweep[name]['B'], sweep[name]['alpha0'])
                kw = dict(nepochs=T, seed=seed, unused_threshold=0.0, quantizer=None)
                m = (QuantizedEmeans(d, K, batch_law='throughput', **kw) if name in LAW_VARIANTS
                     else QuantizedEmeans(d, K, batch_size=B, alpha0=a0, **kw))
                m.begin(N, c0)
                r = m.recipe
                assert (r['batch_size'], abs(r['alpha0'] - a0) < 1e-12) == (B, True), (r['batch_size'], r['alpha0'], B, a0)
                M, Bs = r['total_steps'], r['batch_size']
                at = set(u for u in CHECK if u < M) | {M}
                cks = [dict(ck0)]
                gen = torch.Generator(device=dev).manual_seed(1_000_003 * seed + 17)
                u, t_run = 0, 0.0
                for epoch, rows in enumerate(r['epoch_rows']):
                    order = torch.randperm(N, generator=_torch_generator(dev, _epoch_seed(seed, epoch)), device=dev)
                    for begin in range(0, rows, Bs):
                        bt = min(Bs, rows - begin)
                        ts = time.perf_counter()
                        if mode == 'epoch':
                            m.update(m.accumulate(xg[order[begin:begin + bt]]))
                        elif mode == 'iid':
                            m.update(m.accumulate(xg[torch.randint(0, N, (bt,), generator=gen, device=dev)]))
                        else:
                            if mode == 'epoch_own':
                                rows_ = xg[order[begin:begin + bt]]
                                buf = stats_of(rows_, assign(rows_, m.current_centroids(), xn[order[begin:begin + bt]])[0], 1.0, K, d)
                            else:                                   # full: every row, statistics scaled to the batch
                                buf = stats_of(xg, assign(xg, m.current_centroids(), xn)[0], bt / N, K, d)
                            m.update(dict(sums=buf[:, :-1], counts=buf[:, -1], n=bt,
                                          objective=torch.zeros((), dtype=torch.float64, device=dev)))
                        torch.cuda.synchronize()
                        t_run += time.perf_counter() - ts
                        u += 1
                        if u in at:
                            rec, _, _ = checkpoint(u, m.current_centroids(), starved0, m._usage)
                            cks.append(rec)
                    m.end_epoch()
                C = m.finalize().detach().float().contiguous()
                rec, lab_c, _ = checkpoint('closing', C, starved0)
                cks.append(rec)
                alphas = [_scheduled_alpha(a0, s, M) for s in range(M)]
                info = dict(mode=mode, B=int(Bs), alpha0=float(a0), updates=int(M),
                            window_per_cluster_peak=(2 - a0) * Bs / (a0 * K), sum_alpha=float(sum(alphas)),
                            steps_per_pass=int(r['steps_per_pass']))
                if name in sweep:
                    info.update(path=sweep[name]['path'], factor=sweep[name]['factor'])
                res = final(C, lab_c)
                del m
            secs = time.perf_counter() - t0
            rec = dict(variant=name, seed=seed, **info, **res, checkpoints=cks, seconds_total=round(secs, 1),
                       seconds_updates=round(t_run, 1), peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20),
                       finite=bool(torch.isfinite(C).all()))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            st0 = cks[0]['starved']
            print(f"seed {seed:>2} {name:<12} starved {st0:>5} at start -> {res['final']['starved']:>5} at the end "
                  f"(<10 rows {res['final']['lt10']:>5}); test {res['test_mse']:.6f} train {res['train_mse']:.6f} "
                  f"{info['updates']:>3} updates {secs:6.1f}s", flush=True)
            del C
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
