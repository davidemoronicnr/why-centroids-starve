"""What in Hartigan's rule does the work? (block 2 of the session of 22-23 Nov 2026; AT_SCALE_PLAN.md, after S-H)

Settings and decision rules written on 22 Nov 2026, afternoon, before the code test; they may be refined before the
registered run, never after (Davide's brief).

The question
------------
At the paper's setting S-H showed that weighting the assignment cost by m_j/(m_j + 1), m_j Kish's effective number of
points behind centroid j (H), removes starvation, makes revival unnecessary and ends below e-means in train and test
MSE (results/2026-11-22_sh_paper/). Which part of H does that: the specific size m_j, the correction at the cold start
or during the rest of the run, or simply Hartigan's rule, whatever the noise?

Implementation: at_scale/gpu_driver.py (the authors' QuantizedEmeans in FP32 on the laptop GPU, driven batch by batch;
our float32 assignment on the library's shuffles for every rule, mode 'epoch_own', unless stated). DEEP* 1M,
n = 10^6, k = 16,384, T = 3, the fitted recipe (B = 65,536, alpha0 = 0.360899, 48 updates); the starts of S-H (the
first k rows of torch.randperm from a CUDA generator seeded with the seed). Seeds 1-10, or 1-5 where marked (5).
Revival, where on: the library's mass-based revival at unused_threshold 0.1.

Arms
  a. L_rev        nearest centroid, revival (e-means in our code path)                                   seeds 1-10
     H_norev      Hartigan-Kish (S-H's H), no revival                                                     seeds 1-10
  b. H_hm_norev   the rule of h-means' EMA passes, no revival                                             seeds 1-10
     H_hm_rev     the same with revival                                                                   seeds 1-10
     The rule as read in the h-means source (github.com/heldernoid/hmeans, commit f7a11428 of 17 Nov 2026,
     hmeans/hmeans.py: _ema_passes and _hartigan_assign; technical note h-means.github.io/assets/hmeans.pdf, 4.2-4.3):
     size N^_j = N_j n / B, N_j the EMA mass; join cost N^_j / (N^_j + 1) |x - c_j|^2, infinite when N_j is exactly 0
     (only exactly empty clusters are excluded: a near-empty cluster, N^_j small but positive, has a join factor
     close to N^_j, so close to 0); stay cost of the row's current cluster a, N^_a / (N^_a - 1) |x - c_a|^2 when
     N^_a > 1, else 0. The current cluster of a row inside a mini-batch is its label at its previous visit (h-means
     keeps one label per row), and the rule is applied to a batch only when every row of it has such a label; so the
     whole first epoch is assigned by nearest centroid and the rule acts from the second epoch on. Nothing else of
     h-means is used (no warm start, no SSE allocation, no exact tail passes, the library's revival). Check of the
     brief's orientation: after update 1, N^ = alpha0 n_j n / B = 5.5 n_j, so for a one-row centroid against a
     four-row neighbour the join factors would be 0.846 and 0.957 (ratio 0.88; Kish's would be 0.5 and 0.8, ratio
     0.625), and for n_j = 0 about 1.5e-4; but in h-means' code these factors are not used before the second epoch.
  c. H_cnt_norev  m_j = the decayed mass N_j, floor 1 (probe 11's over-correcting variant), no revival    seeds 1-5
  d. H_until5_norev, H_until16_norev, H_until5_rev
                  Hartigan-Kish weights for updates 1..u, nearest centroid afterwards (u = 5: the first revival
                  check; u = 16: the first epoch); Kish's Q tracked throughout                            seeds 1-5
  e. Hartigan25   Hartigan's k-means without mini-batches (gpu_driver.hartigan_full): the partition of the nearest
                  start and its means, then 25 passes in a random order per pass, rows in chunks of 4,096, true
                  counts, n_b/(n_b + 1) to join, n_a/(n_a - 1) to stay (0 for a singleton), means and counts updated
                  after each chunk, empty clusters not joinable                                           seeds 1-10
     Hartigan3    the same with 3 passes (4 passes over the data with the initial partition, against 3 for the
                  mini-batch arms): added after the code test, before the registered run (see below)     seeds 1-10
     lloyd25      Lloyd, 25 iterations from the same starts                                               seeds 1-10
  timing reference: L_rev_lib, e-means through the library's own statistics and Triton kernels (mode 'epoch_lib'),
                  revival                                                                                 seeds 1-5

Measured for every run: starved fraction (below 5 % of the mean size) at checkpoints along the run; revivals; train
MSE; test MSE on the paper's 5,000 test rows and on the auxiliary 100,000 rows (rows 1,010,000-1,109,999 of the same
file, at_scale/deep_data.py, SHA-256 recorded); the same after 20 further Lloyd iterations; imbalance; the split-merge
audit of the plan for arms a, b and e; wall-clock per run and per update (updates only, GPU synchronised). The final
centroids of every run are saved as float32 .npy in centroids/<results folder>/ (kept out of git and of the copy to
private cloud folder).

Decision rules
  DR1  (does the specific size matter?) L's starved fraction at the end without revival is 28.66 % (S-H at the paper's
       setting, the same starts and code path; results/2026-11-22_sh_paper/analysis.txt). If H_hm_norev ends with less
       than a fifth of it (5.73 %), Kish's m is not what removes starvation; with more than half (14.33 %), it is; in
       between, partly. (Medians over the seeds.)
  DR2  (does H's gain need the bias-under-noise reading?) G(x) = median over seeds of (train MSE of lloyd25 - train
       MSE of x) / train MSE of lloyd25. If G(Hartigan25) > G(H_norev) / 2, H's gain does not need that reading: the
       noise-free Hartigan rule gets most of it. Otherwise that reference accounts for at most half of it.
  DR2b (added after the code test, before the registered run) The same rule read with Hartigan3 in place of
       Hartigan25: the comparison at about equal passes. DR2 with Hartigan25 stays as registered.
  DR3  (when does H act?) Reported, no threshold: the share of H_norev's train gain over L_rev that H_until5_norev,
       H_until16_norev and H_until5_rev keep, (L_rev - arm) / (L_rev - H_norev) in train MSE, per seed, median over
       seeds 1-5.
  Noted for the findings, from S-H: at the end Kish's m (median 91) exceeds the rows per cluster (61), so late in the
  run most rows are already averaged into their centroid and the fresh-point correction is no longer exact (for a
  member the bias has the other sign).

Seen before the registered run
------------------------------
A code test at the reduced configuration on seed 99, all arms except Hartigan3, ran after the decision rules above
were written (results/2026-11-22_shd_codetest_seed99/). Starved clusters of 4,096 at the end / train MSE:
L_rev 0 / 0.403170; H_norev 0 / 0.401857; H_hm_norev 29 / 0.407788 (starved after updates 1-12 as L without revival,
1,129 at update 12, then recovered in the second epoch); H_hm_rev 0 / 0.402202; H_cnt_norev 0 / 0.403150;
H_until5_norev 154 / 0.404174; H_until16_norev 6 / 0.402210; H_until5_rev 1 / 0.402848; Hartigan25 0 / 0.398220;
lloyd25 10 / 0.404496; L_rev_lib 0 / 0.403193. Median wall-clock per update: 55 ms (L, our path), 67 ms (H), 59 ms
(H_hm), 23.5 ms (the library's Triton path). Hartigan25's train gain over lloyd25 (1.55 %) exceeded H_norev's (0.65 %)
with 25 passes against 3; Hartigan3 and DR2b were added for the comparison at about equal passes. Nothing else was
changed.

Output: results/<date>_sh_decompose/meta.json and runs.jsonl (one line per run, appended as it ends); centroids in
centroids/<date>_sh_decompose/. An existing folder is reused only with --resume. Analysis: at_scale/sh_decompose_analyse.py.

Run:  python at_scale/sh_decompose.py
      python at_scale/sh_decompose.py --profile reduced --seeds 99 --out <scratch folder>     (code test)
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
ARMS = {
    'L_rev': (dict(mode='epoch_own', rule='nearest', tau=0.1), 10, True),
    'H_norev': (dict(mode='epoch_own', rule='hartigan_kish', tau=0.0), 10, True),
    'H_hm_norev': (dict(mode='epoch_own', rule='hartigan_hm', tau=0.0), 10, True),
    'H_hm_rev': (dict(mode='epoch_own', rule='hartigan_hm', tau=0.1), 10, True),
    'H_cnt_norev': (dict(mode='epoch_own', rule='hartigan_count', tau=0.0), 5, False),
    'H_until5_norev': (dict(mode='epoch_own', rule='hartigan_kish', tau=0.0, until=5), 5, False),
    'H_until16_norev': (dict(mode='epoch_own', rule='hartigan_kish', tau=0.0, until=16), 5, False),
    'H_until5_rev': (dict(mode='epoch_own', rule='hartigan_kish', tau=0.1, until=5), 5, False),
    'Hartigan25': (None, 10, True),
    'Hartigan3': (None, 10, True),
    'lloyd25': (None, 10, True),
    'L_rev_lib': (dict(mode='epoch_lib', rule='nearest', tau=0.1), 5, False),
}
N, K = (1_000_000, 16_384) if args.profile == 'paper' else (250_000, 4_096)
T = 3


def main():
    names = list(ARMS) if args.variants is None else args.variants
    seeds = args.seeds if args.seeds is not None else list(range(1, 11))
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_sh_decompose")
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(os.path.normpath(out))) if args.out is None else os.path.join(out, 'centroids')
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load(N, verify=False)
    Xaux = deep_data.load_aux()
    dev = torch.device('cuda')
    xg = torch.from_numpy(X.copy()).to(dev)
    xn = (xg * xg).sum(1)
    sets = {}
    for name, arr in (('paper', Xte), ('aux', Xaux)):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
        sets[name] = (t, (t * t).sum(1))
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/sh_decompose.py', profile=args.profile, n=N, k=K, T=T, seeds=seeds, variants=names,
                arms={a: dict(settings=ARMS[a][0], seeds=ARMS[a][1], audit=ARMS[a][2]) for a in names},
                centroids_folder=os.path.relpath(cdir, ROOT), started=datetime.datetime.now().isoformat(timespec='seconds'),
                host=platform.node(), gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              faiss_install='PyPI wheel faiss-cpu, not built from source', torch=torch.__version__,
                              triton=triton.__version__),
                hmeans_source='github.com/heldernoid/hmeans commit f7a11428f5597acdf1e76979a4bad5dee78f6608',
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=check, n_test=int(len(Xte)),
                          aux_file=os.path.relpath(deep_data.AUX_PATH, ROOT), aux_sha256=deep_data.AUX_SHA256))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    # seeds 1-5 with every arm first, then the 10-seed arms for seeds 6-10
    jobs = [(nm, s) for s in seeds for nm in names if (args.seeds is not None or s <= ARMS[nm][1])]
    for name, seed in jobs:
        if (name, seed) in done:
            continue
        c0 = xg[torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:K]].clone()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        settings, _, do_audit = ARMS[name]
        if name == 'lloyd25':
            C = gd.lloyd(xg, xn, c0, 25)
            rec = dict(updates=25)
        elif name in ('Hartigan25', 'Hartigan3'):
            passes = 25 if name == 'Hartigan25' else 3
            C, moves = gd.hartigan_full(xg, xn, c0, passes=passes, chunk=4096, seed=seed)
            rec = dict(updates=passes, moves_per_pass=moves)
        else:
            C, rec = gd.run(xg, xn, c0, seed, T, **settings)
        torch.cuda.synchronize()
        t_run = time.perf_counter() - t0
        path = os.path.join(cdir, f"{name}_seed{seed}.npy")
        if os.path.exists(path):
            sys.exit(f"{path} exists and is not overwritten")
        np.save(path, C.cpu().numpy().astype(np.float32))
        sc = gd.score_sets(xg, xn, sets, C)
        C20 = gd.lloyd(xg, xn, C, 20)
        sc20 = gd.score_sets(xg, xn, sets, C20)
        au = gd.audit(xg, xn, C) if do_audit else None
        line = dict(variant=name, seed=seed, **rec, **sc, after20={k_: v for k_, v in sc20.items()},
                    audit=au, seconds_run=round(t_run, 2), seconds_total=round(time.perf_counter() - t0, 1),
                    centroids=os.path.relpath(path, ROOT), finite=bool(torch.isfinite(C).all()))
        with open(runs_path, 'a') as f:
            f.write(json.dumps(line) + '\n')
        print(f"seed {seed:>2} {name:<16} starved {sc['final']['starved']:>5}; revivals "
              f"{rec.get('revivals', {}).get('total', 0):>5}; train {sc['train_mse']:.6f} test {sc['test_mse_paper']:.6f} "
              f"aux {sc['test_mse_aux']:.6f}; +20 {sc20['train_mse']:.6f}; run {t_run:6.1f}s"
              + (f"; r {au['r']} r_P {au['r_P']}" if au else ''), flush=True)
        del C, C20
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
