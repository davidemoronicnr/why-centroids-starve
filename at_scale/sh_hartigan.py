"""S-H of AT_SCALE_PLAN.md (section 4b): the Hartigan control at scale, first pass at the reduced configuration.

Settings and predictions are those of the S-H entry of the plan (22 Nov 2026), written after probe 11 and before any
run at scale; restated here before this script was run.

Question
--------
On DEEP, is starvation driven by the bias of nearest-centroid assignment toward the better-averaged centroid? A
centroid that averages m points is farther from a fresh point by tr(Sigma)/m in squared distance; m/(m + 1) |x - c|^2
has expectation tr(Sigma) whatever m (Hartigan's factor; bibliography/RELATED_WORK.md, section 1.5).

Implementation
--------------
at_scale/emeans_np.py (validated against NumpyEmeans at the reduced configuration by S0: C1 and C2b), with the
library's choices of faiss 1.16.0: batch and step of the library's throughput recipe, the last partial batch kept,
initial mass 2**-16, split perturbation 1e-4, a child revived in the last epoch keeps its last-epoch sums
(reset_last=False), the library's shuffles and donor draws for each seed (draws='faiss'), mass-based revival at
tau = 0.1 checked every 5 updates, cosine schedule, last-epoch mean. Both rules use our NumPy assignment
(emeans_np.assign for L, emeans_np.weighted_assign for H), so that they differ only in the rule.
  L   nearest centroid (assign_rule='nearest')
  H   argmin_j w_j |x - c_j|^2, w_j = m_j / (m_j + 1), m_j = N_j^2 / Q_j (Kish), floor 1 (assign_rule='hartigan_kish')

  profile reduced   DEEP*, the first 250,000 training rows, k = 4,096, T = 3: B = 16,384, alpha0 = 0.366546,
                    48 updates (this run)
  profile paper     DEEP* 1M, k = 16,384, T = 3 (later, if the reduced pass warrants it)
  seeds             1 to 10; starting centroids X[RandomState(seed).permutation(n)[:k]], the library's own
  variants          L_rev, L_norev, H_rev, H_norev; lloyd25 (Lloyd, 25 iterations from the same starts, empty
                    clusters keep their centroid) as the reference

Measured (exact assignments by faiss.knn in float32, distances by direct difference in float64)
  - starved fraction (clusters with less than 5 % of the mean size) at u = 0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32 and
    after the last update, and for the closing means; also clusters with fewer than ten rows, empty clusters
  - revivals at each check; for the revived clusters, their first-batch count n_j (rows received in update 1,
    recovered as N_j(after update 1) / alpha0): the share with n_j <= 1
  - train and test MSE (the paper's 5,000 test rows), and after 20 further Lloyd iterations from the final centroids
Not measured in this first pass, deferred to S2 and S3 where they are defined: duplicates among revived clusters,
the split-merge audit.

Predictions (from the plan entry) and kill
------------------------------------------
  1  Without revival, H leaves at most a fifth of L's starved fraction at the end (medians over the seeds).
  2  With revival, H fires at most a third as many revivals as L (medians).
  3  The cost of removing revival (train MSE without against with, per seed, median) for H is at most a third of
     L's.
  4  No prediction on the sign of the loss of H against L with revival.
  Kill  H without revival starves at least half as much as L: the bias is not the driver of starvation on DEEP.

Seen before the registered run
------------------------------
A code test (seed 99, outside the registered seeds; variants L_norev and H_norev;
results/2026-11-22_sh_codetest_seed99/) ran after the predictions above were written. Starved clusters: L 16 at the
start, 852 after update 1, 1,111 at the end; H the same 852 after update 1 (all weights are 1/2 there, so H and L
assign alike), then 149, 13, 2 after updates 2 to 4, and none from update 6 on. Train MSE at the end: L 0.414974,
H 0.401940; test MSE 0.442388 and 0.431248. No setting or prediction was changed after it.

Output: results/<date>_sh_hartigan_<profile>/meta.json and runs.jsonl (one line per run, appended as it ends); an
existing folder is reused only with --resume. Analysis: at_scale/sh_analyse.py.

Run:  python at_scale/sh_hartigan.py --profile reduced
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
ap.add_argument('--profile', default='reduced', choices=['reduced', 'paper'])
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None, help='subset (code tests)')
ap.add_argument('--variants', nargs='*', default=None, help='subset (code tests)')
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = str(args.threads)

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
from faiss.contrib.e_means import base as fbase                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import emeans_np as em                                                        # noqa: E402

faiss.omp_set_num_threads(args.threads)
SEEDS = list(range(1, 11))
VARIANTS = ['L_rev', 'L_norev', 'H_rev', 'H_norev', 'lloyd25']
CHECK = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
N, K = (250_000, 4_096) if args.profile == 'reduced' else (1_000_000, 16_384)
T = 3


def knn_labels(X, C):
    return faiss.knn(X, np.ascontiguousarray(C, dtype=np.float32), 1)[1].ravel()


def mse64(X, C, lab, chunk=65536):
    C = np.asarray(C, dtype=np.float32)
    tot = 0.0
    for s in range(0, len(X), chunk):
        diff = X[s:s + chunk].astype(np.float64) - C[lab[s:s + chunk]].astype(np.float64)
        tot += float(np.einsum('nd,nd->', diff, diff))
    return tot / len(X)


def sizes(lab):
    sz = np.bincount(lab, minlength=K)
    return dict(starved=int((sz < 0.05 * N / K).sum()), lt10=int((sz < 10).sum()), empty=int((sz == 0).sum()),
                imbalance=float(K * (sz.astype(np.float64) ** 2).sum() / N ** 2))


def lloyd_knn(X, C, iters):
    C = np.ascontiguousarray(C, dtype=np.float32).copy()
    for _ in range(iters):
        lab = knn_labels(X, C)
        s, n = em.sums_counts(X, lab, K)
        C = np.where(n[:, None] > 0, s / np.maximum(n, 1)[:, None], C).astype(np.float32)
    return C


def main():
    seeds = SEEDS if args.seeds is None else args.seeds
    names = VARIANTS if args.variants is None else args.variants
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_sh_hartigan_{args.profile}")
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
    B, a0 = fbase._resolve_recipe(N, K, T, 'throughput', None, None)
    lib = dict(B=B, alpha0=a0, tail='keep', init_mass=fbase._INIT_USAGE, delta=fbase._SPLIT_EPSILON, reset_last=False,
               draws='faiss', tau=fbase._UNUSED_THRESHOLD, revive_every=fbase._CHECK_UNUSED_EVERY)
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    meta = dict(script='at_scale/sh_hartigan.py', profile=args.profile, n=N, k=K, T=T, seeds=seeds, variants=names,
                library_choices={k_: (float(v) if isinstance(v, float) else v) for k_, v in lib.items()},
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(), threads=args.threads,
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              faiss_install='PyPI wheel faiss-cpu, not built from source'),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=check, n_test=int(len(Xte))))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)

    for seed in seeds:
        C0 = np.ascontiguousarray(X[np.random.RandomState(seed).permutation(N)[:K]])
        lab0 = knn_labels(X, C0)
        ck0 = dict(u=0, **sizes(lab0))
        for name in names:
            if (name, seed) in done:
                continue
            t0 = time.perf_counter()
            if name == 'lloyd25':
                C = lloyd_knn(X, C0, 25)
                info, cks, rev = dict(updates=25), [ck0], None
            else:
                rule = 'nearest' if name.startswith('L') else 'hartigan_kish'
                revive = name.endswith('_rev')
                cks, nj1, revived, lg = [ck0], {}, [], []
                M_expected = T * (N // B + (1 if N % B else 0))         # the last partial batch is kept

                def step_hook(t, S, Nm):
                    u = t + 1
                    if t == 0:
                        nj1['nj'] = np.rint(Nm / a0).astype(np.int64)
                    if u in CHECK or u == M_expected:
                        cks.append(dict(u=u, **sizes(knn_labels(X, (S / Nm[:, None]).astype(np.float32)))))

                def revive_hook(t, dead, donors, C, Nm):
                    revived.append(dict(t=int(t), dead=[int(j) for j in dead]))

                C = em.emeans(X, K, T, B=lib['B'], alpha0=lib['alpha0'], seed=seed, C0=C0, sampling='epoch', revive=revive,
                              tau=lib['tau'], revive_every=lib['revive_every'], delta=lib['delta'], tail=lib['tail'],
                              init_mass=lib['init_mass'], reset_last=lib['reset_last'], draws=lib['draws'],
                              assign_rule=rule, log=lg, step_hook=step_hook, revive_hook=revive_hook)
                M = len(lg)
                assert M == M_expected, (M, M_expected)
                st = em.emeans_state()
                nj = nj1.get('nj')
                rev_nj = np.array([nj[j] for r in revived for j in r['dead']], dtype=np.int64) if revived else np.zeros(0, int)
                rev = dict(total=int(sum(len(r['dead']) for r in revived)),
                           per_check=[(r['t'] + 1, len(r['dead'])) for r in revived],
                           first_batch_le1=float(np.mean(rev_nj <= 1)) if rev_nj.size else None,
                           first_batch_hist=np.bincount(np.minimum(rev_nj, 8), minlength=9).tolist() if rev_nj.size else None)
                kish = st['N'] ** 2 / st['Q']
                info = dict(updates=M, kish_m_median=float(np.median(kish)), kish_m_q10=float(np.quantile(kish, 0.1)),
                            first_batch_le1_all=float(np.mean(nj <= 1)) if nj is not None else None)
            lab = knn_labels(X, C)
            closing = dict(u='closing', **sizes(lab))
            cks.append(closing)
            C20 = lloyd_knn(X, C, 20)
            lab20 = knn_labels(X, C20)
            rec = dict(variant=name, seed=seed, **info, revivals=rev, checkpoints=cks,
                       train_mse=mse64(X, C, lab), test_mse=mse64(Xte, C, knn_labels(Xte, C)),
                       train_mse_after20=mse64(X, C20, lab20), test_mse_after20=mse64(Xte, C20, knn_labels(Xte, C20)),
                       final=closing, seconds=round(time.perf_counter() - t0, 1), finite=bool(np.isfinite(C).all()))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f"seed {seed:>2} {name:<8} starved {ck0['starved']:>5} -> {closing['starved']:>5}; revivals "
                  f"{(rev or {}).get('total', 0):>5}; train {rec['train_mse']:.6f} test {rec['test_mse']:.6f}; "
                  f"after 20 Lloyd {rec['train_mse_after20']:.6f} {rec['seconds']:6.1f}s", flush=True)


if __name__ == '__main__':
    main()
