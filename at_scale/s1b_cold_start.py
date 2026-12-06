"""S1b: is the starvation of S1 made by the cold start of the update? And the window criterion without it.

Settings, predictions and criteria below were written on 21 Nov 2026, while the registered run of S1 was in
progress and before S1b was run.

Why this step
-------------
A code test of S1 (seed 99, reduced configuration) and the first runs of S1's registered run (seed 1, the paper's
setting) show the same time course in the e-means update without revival: 0.7 % of the clusters starved at the
start, 22.4 % after the first update, 28.3 % at the end (results/2026-11-21_s1_starvation/, seed 1, variant epoch;
results/2026-11-21_s1_codetest_seed99/s1_script_test/). So most of the starvation is made by the first update.

A reading, derived from Algorithm 1 and section 7.1 of EXPLAINING_EMEANS.md, not tested: the EMA masses start at
almost zero (1e-10 in the paper, 2**-16 in the library). The first update therefore moves every centroid that
receives points all the way to the mean of the n_j rows it receives in the first batch, n_j about Binomial(B, p_j)
with mean B/k = 4; a centroid that receives none stays at its starting row. For the next few updates the masses are
still small (N_j reaches 89 % of its stationary value B p_j only after five updates at alpha0 = 0.36), so each
update still replaces a large part of every centroid. Of two neighbouring centroids, the one averaged from more rows
sits closer to the local mean and takes the shared region: in high dimension the difference of the two squared
distances is dominated by tr(Sigma) (1/m_1 - 1/m_2) (section 7.1). Centroids built from few rows starve. On this
reading the window that matters for most of the starvation is the first-batch count n_j, not the peak window
(2 - alpha0) B / (alpha0 k) of section 4, and the window criterion of section 7.1 (and P7 of S1) applies only to
what is left once the cold start is removed.

Implementation
--------------
As at_scale/s1_starvation.py: the authors' GPU class in FP32 (QuantizedEmeans, quantizer=None) on the laptop GPU,
driven batch by batch, no revival, DEEP* 1M, n = 10^6, k = 16,384, T = 3, the fitted recipe (B = 65,536,
alpha0 = 0.360899, 48 updates) unless stated; the starting centroids of seed s are the library's own for that seed
(first k rows of torch.randperm from a CUDA generator seeded with s). Starved = fewer than 5 % of the mean size
(3.05 rows); every measurement as in S1 (exact float32 assignment of all rows at checkpoints; at the end test and
train MSE with distances in float64).

Variants
  epoch        S1's epoch again, with one addition: for every cluster, the number n_j of rows it receives in the
               first batch (the counts of the library's first accumulate), and whether it is starved after update 1
               and at the end. Seeds 1 to 10.
  warm         the same, except that after begin() the EMA masses are set to their stationary values for the
               starting partition, N_j = B p_j(0), p_j(0) the share of the n rows nearest to starting centroid j
               (floor 2**-16). The first update is then an ordinary EMA step. Seeds 1 to 10.
  warm_lloyd   the run starts from one Lloyd iteration applied to the starting centroids (the means of their
               cells; empty cells keep their centroid), with the masses set to B p_j for the partition of these
               centroids. It removes the cold start of the masses and the noise of single-row starts, at the cost
               of one more pass over the data. Seeds 1 to 10.
  wl_alpha_x{f}, wl_batch_x{f}
               warm_lloyd at the window settings of S1 (f = 1/4, 1/2, 2, 4; alpha path: B = 65,536 and alpha0 =
               0.9377, 0.6022, 0.1983, 0.1043; batch path: alpha0 = 0.360899 and B = 16,384, 32,768, 131,072,
               262,144), the masses set to B p_j with the setting's B. Seeds 1 to 5.
The masses are set through the library's private attribute _usage (a tensor of k float32 masses): warm and
warm_lloyd are modifications of the algorithm made for this test, not the authors' algorithm.

Predictions and criteria
------------------------
  A1  (per cluster, epoch, pooled over the ten seeds) the fraction of clusters starved at the end falls as the
      first-batch count n_j grows from 0 to 6 (each step lower, or higher by at most two percentage points); it is
      at least 50 % for n_j = 0 and for n_j = 1, and at most 10 % for every n_j of 6 or more.
  A2  (epoch, pooled) at least 70 % of the clusters starved at the end were already starved after update 1.
  A3  warm leaves fewer starved clusters at the end than epoch (medians over the ten seeds; direction only).
  A4  warm_lloyd leaves at most a third of epoch's starved fraction at the end (medians over the ten seeds).
      If A4 fails, most of the starvation is not a cold-start effect, and the reading above is wrong.
  A5  (the window criterion without the cold start) along each path of the wl sweep (warm_lloyd at f = 1 included)
      the median starved fraction at the end falls as the window grows (as P6 of S1), and W_c', defined as P7 of S1
      on these settings, lies between D and 2 D, D measured in S4 as stated in the docstring of s1_starvation.py.

Added after a code test, before the registered run
--------------------------------------------------
A code test of this script (seed 99, reduced configuration, variants epoch, warm, warm_lloyd) ran after the
predictions above were written (results/2026-11-21_s1_codetest_seed99/s1b_script_test/; the table by starting
cell size, added after it, was tested on epoch alone: s1b_script_test_2/). Starved at the end:
epoch 1,127 of 4,096, warm 687, warm_lloyd 295. In epoch the fraction starved at the end was 0.83, 0.71, 0.26,
0.05, 0.02 for n_j = 0 to 4 and at most 0.01 from 5 on, and 790 of the 1,127 were starved after update 1.
It also showed that n_j is far more spread than a Poisson count of mean 4 (528 clusters with n_j = 0), because the
starting cells differ in size. Added then, descriptive, no prediction: for epoch, the same counts tabulated by the
size of the starting cell (rows nearest to the starting centroid, buckets 0-3, 4-9, 10-19, 20-39, 40-59, 60-79,
80-119, 120 and more) crossed with n_j (0, 1, 2, 3, 4, 5 and more), to separate the draw of the first batch from
the size of the cell it is drawn from. No prediction or setting was changed.

Output: results/<date>_s1b_cold_start/meta.json and runs.jsonl (one line per run, appended as it ends). An existing
folder is reused only with --resume, which adds the missing runs. Analysis: at_scale/s1b_analyse.py.

Run:  python at_scale/s1b_cold_start.py
      python at_scale/s1b_cold_start.py --profile reduced --seeds 99 --out <scratch folder>     (code test)
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

SEEDS, SWEEP_SEEDS = list(range(1, 11)), list(range(1, 6))
FACTORS = [0.25, 0.5, 2.0, 4.0]
MAIN = ['epoch', 'warm', 'warm_lloyd']
SWEEP = [f'wl_alpha_x{f:g}' for f in FACTORS] + [f'wl_batch_x{f:g}' for f in FACTORS]
VARIANTS = MAIN + SWEEP
CHECK = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
CHUNK = 4096
NJ_MAX = 16                     # first-batch counts 0 .. NJ_MAX-1 tabulated one by one, NJ_MAX and more pooled
SIZE_EDGES = [0, 4, 10, 20, 40, 60, 80, 120]   # buckets of the starting cell size (rows), the last one open
NJ_2D = 5                       # n_j buckets of the cross table: 0 .. NJ_2D-1, NJ_2D and more

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', default='paper', choices=['paper', 'reduced'], help='reduced: code tests only')
ap.add_argument('--out', default=None, help='output folder (default results/<today>_s1b_cold_start)')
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
from faiss.contrib.e_means.base import _epoch_seed, _resolve_recipe, _scheduled_alpha, _INIT_USAGE   # noqa: E402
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


def main():
    seeds = SEEDS if args.seeds is None else args.seeds
    names = VARIANTS if args.variants is None else args.variants
    assert set(names) <= set(VARIANTS), names
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_s1b_cold_start")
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
    settings = {v: dict(B=B_law, alpha0=a_law) for v in MAIN}
    for f in FACTORS:
        settings[f'wl_alpha_x{f:g}'] = dict(B=B_law, alpha0=2.0 / (1.0 + f * (2.0 - a_law) / a_law), factor=f, path='alpha')
        settings[f'wl_batch_x{f:g}'] = dict(B=int(round(f * B_law)), alpha0=a_law, factor=f, path='batch')
    starved_min = 0.05 * N / K

    def git(*a):
        try:
            return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ''

    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(
        script='at_scale/s1b_cold_start.py', profile=args.profile, n=N, k=K, T=T, d=d, seeds=seeds, variants=names,
        sweep_seeds=SWEEP_SEEDS, law=dict(B=int(B_law), alpha0=float(a_law)), settings=settings, checkpoints=CHECK,
        starved_threshold_rows=starved_min, nj_max=NJ_MAX,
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

    def checkpoint(u, C, usage=None, assigned=None):
        lab, dmin = assign(xg, C, xn) if assigned is None else assigned
        sz, st, rec = sizes(lab)
        rec = dict(u=u, **rec, train_mse_f32=float(dmin.double().mean()))
        if usage is not None:
            mean = usage.double().mean()
            rec['mass_lt_0.1'] = int((usage.double() < 0.1 * mean).sum())
            rec['mass_lt_0.05'] = int((usage.double() < 0.05 * mean).sum())
        return rec, lab, st, sz

    for seed in seeds:
        c0 = xg[torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:K]].clone()
        a0_assigned = assign(xg, c0, xn)
        ck_start, lab0, _, sz0 = checkpoint('start', c0, assigned=a0_assigned)
        # one Lloyd iteration from the starts (for warm_lloyd and its sweep)
        buf = torch.zeros((K, d + 1), dtype=torch.float32, device=dev)
        buf[:, :-1].index_add_(0, lab0, xg)
        buf[:, -1].index_add_(0, lab0, torch.ones(N, dtype=torch.float32, device=dev))
        c1 = torch.where((buf[:, -1] > 0)[:, None], buf[:, :-1] / buf[:, -1].clamp_min(1)[:, None], c0).contiguous()
        del buf
        ck_lloyd1, _, _, sz1 = checkpoint(0, c1)
        for name in names:
            if (name, seed) in done or (name in SWEEP and seed not in SWEEP_SEEDS):
                continue
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            B, a0 = settings[name]['B'], settings[name]['alpha0']
            kw = dict(nepochs=T, seed=seed, unused_threshold=0.0, quantizer=None)
            m = (QuantizedEmeans(d, K, batch_law='throughput', **kw) if (B, a0) == (B_law, a_law)
                 else QuantizedEmeans(d, K, batch_size=B, alpha0=a0, **kw))
            lloyd_start = name == 'warm_lloyd' or name in SWEEP
            start = c1 if lloyd_start else c0
            m.begin(N, start)
            r = m.recipe
            assert r['batch_size'] == B and abs(r['alpha0'] - a0) < 1e-12, (r['batch_size'], r['alpha0'], B, a0)
            if name != 'epoch':
                share = (sz1 if lloyd_start else sz0).float() / N
                m._usage.copy_(torch.clamp_min(B * share, _INIT_USAGE))
            M, Bs = r['total_steps'], r['batch_size']
            at = set(u for u in CHECK if u < M) | {M}
            cks = [dict(ck_start)] + ([dict(ck_lloyd1)] if lloyd_start else [])
            nj = starved_u1 = None
            u = 0
            for epoch, rows in enumerate(r['epoch_rows']):
                order = torch.randperm(N, generator=_torch_generator(dev, _epoch_seed(seed, epoch)), device=dev)
                for begin in range(0, rows, Bs):
                    bt = min(Bs, rows - begin)
                    stats = m.accumulate(xg[order[begin:begin + bt]])
                    if u == 0:
                        nj = stats['counts'].detach().round().long().clone()
                    m.update(stats)
                    u += 1
                    if u in at:
                        rec, _, st, _ = checkpoint(u, m.current_centroids(), m._usage)
                        cks.append(rec)
                        if u == 1:
                            starved_u1 = st.clone()
                m.end_epoch()
            C = m.finalize().detach().float().contiguous()
            rec, lab_c, st_end, _ = checkpoint('closing', C)
            cks.append(rec)
            res = dict(test_mse=mse64(xte, C, assign(xte, C, xten)[0]), train_mse=mse64(xg, C, lab_c),
                       final={x: rec[x] for x in ('starved', 'lt10', 'empty', 'imbalance')})
            per_cluster = None
            if name == 'epoch':
                bucket = nj.clamp_max(NJ_MAX)
                per_cluster = dict(
                    clusters=torch.bincount(bucket, minlength=NJ_MAX + 1).tolist(),
                    starved_u1=torch.bincount(bucket[starved_u1], minlength=NJ_MAX + 1).tolist(),
                    starved_end=torch.bincount(bucket[st_end], minlength=NJ_MAX + 1).tolist(),
                    starved_end_and_u1=int((st_end & starved_u1).sum()),
                    first_batch_rows=int(nj.sum()))
                edges = torch.tensor(SIZE_EDGES[1:], device=dev)
                sb = torch.bucketize(sz0, edges, right=True)          # 0 .. len(SIZE_EDGES)-1
                cell = sb * (NJ_2D + 1) + nj.clamp_max(NJ_2D)
                nb = len(SIZE_EDGES) * (NJ_2D + 1)
                per_cluster['by_start_size'] = dict(
                    size_edges=SIZE_EDGES, nj_buckets=NJ_2D + 1,
                    clusters=torch.bincount(cell, minlength=nb).view(len(SIZE_EDGES), NJ_2D + 1).tolist(),
                    starved_end=torch.bincount(cell[st_end], minlength=nb).view(len(SIZE_EDGES), NJ_2D + 1).tolist())
            alphas = [_scheduled_alpha(a0, s, M) for s in range(M)]
            info = dict(B=int(Bs), alpha0=float(a0), updates=int(M), window_per_cluster_peak=(2 - a0) * Bs / (a0 * K),
                        sum_alpha=float(sum(alphas)), steps_per_pass=int(r['steps_per_pass']), lloyd_start=lloyd_start)
            if 'path' in settings[name]:
                info.update(path=settings[name]['path'], factor=settings[name]['factor'])
            secs = time.perf_counter() - t0
            line = dict(variant=name, seed=seed, **info, **res, checkpoints=cks, per_cluster=per_cluster,
                        seconds_total=round(secs, 1), peak_gpu_mib=round(torch.cuda.max_memory_allocated() / 2 ** 20),
                        finite=bool(torch.isfinite(C).all()))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(line) + '\n')
            print(f"seed {seed:>2} {name:<14} starved {cks[0]['starved']:>5} at start -> {res['final']['starved']:>5} at the end; "
                  f"test {res['test_mse']:.6f} train {res['train_mse']:.6f} {M:>3} updates {secs:6.1f}s", flush=True)
            del m, C
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
