"""S0 of AT_SCALE_PLAN.md: is at_scale/emeans_np.py the published algorithm?

Reference: NumpyEmeans of faiss.contrib.e_means in faiss-cpu 1.16.0, the authors' CPU class.
Settings, predictions and criteria below were written on 21 Nov 2026 before the first run.

Known before the run, from reading the paper and the shipped code (base.py, e_means.py), not from results
---------------------------------------------------------------------------------------------------------
at_scale/emeans_np.py follows Algorithm 1 of the paper. The shipped library departs from the paper in:
  1. tail    the paper makes T*floor(n/B) updates; the library keeps the n mod B points left at the end
             of each shuffle as a last, smaller batch (16 updates per epoch instead of 15 in both profiles)
  2. mass    initial N_j: 1e-10 in the paper, 2**-16 in the library
  3. delta   perturbation of a split: 2**-7 in the paper (machine epsilon of BF16), 1e-4 in the library
  4. alpha   the library uses the fitted coefficients of the laws with 4 to 6 digits, the paper prints 2 or
             3: alpha0 = 0.3665 (library) against 0.3678 (paper) at the reduced configuration; same batch
and emeans_np.py departs from the library in one point on which the paper is silent:
  5. reset   emeans_np.py makes a cluster revived during the last epoch forget, in the final mean, the
             points it received before; the library keeps them
Besides: float32 statistics in the library, float64 here; different random draws; different assignment
code (faiss.knn there, a NumPy product here).

Data
----
DEEP* as the paper uses it (at_scale/deep_data.py, checked against the authors' fingerprints). The test set
is the paper's 5,000 test rows of DEEP* 1M in both profiles.
  reduced   n = 250,000 (the first training rows), k = 4,096, T = 3            laptop
  full      n = 1,000,000, k = 16,384, T = 3: the setting of the paper's Table 1    DGX
Seeds 0 to 4. For each seed the starting centroids are X[RandomState(seed).permutation(n)[:k]], which is
what the library draws by itself for that seed, and they are given to every variant.

Variants (cosine schedule, revival threshold 0.1 checked every 5 updates, last-epoch mean, unless stated)
--------
  ref              NumpyEmeans, batch_law="throughput" (what "auto" resolves to for d > 16)
  ours             emeans_np.emeans as it was before S0: Algorithm 1, B and alpha0 from the printed laws
  aligned          emeans_np with the library's choices 1-5 and the library's B and alpha0; its own random
                   draws and its own assignment code
  mirror           aligned, with the library's random draws (shuffles and donors) and faiss.knn for the
                   assignment: only float32 against float64 statistics is left
  mirror-tail, mirror-mass, mirror-delta, mirror-alpha, mirror-reset
                   mirror with one choice put back to what emeans_np.py did before S0
  ref_norev, ours_norev, aligned_norev, mirror_norev      the same without revival
  lloyd25          Lloyd, 25 iterations, empty clusters keep their centroid (lloyd() of emeans_np.py);
                   a reference line, not part of the criteria

Measured for every run
  train MSE over the n training rows and test MSE: nearest centroid by faiss.knn in float32, distance
  recomputed in float64 by direct difference (the scorer of benchs/e_means/README.md, section 5);
  revived clusters; clusters with fewer than ten training points in the final assignment (the paper's
  "dead clusters", Appendix H.2) and with fewer than 5 % of the mean size (the "starved" of S1);
  imbalance k*sum(n_j^2)/n^2; seconds.

Predictions and criteria
------------------------
  C1  The plan's criterion: the mean over the seeds of the relative difference between ours and ref, and
      between ours_norev and ref_norev, is within 0.3 % for train and for test MSE.
      If it fails: choices 1-5 matter and S1-S3 must use the aligned settings.
  C2  Do we know every difference? mirror reproduces ref seed by seed: every relative difference in train
      and test MSE is at least five times smaller than the standard deviation of ref over the seeds
      (relative to its mean), and the numbers of revived clusters agree within 2 % for every seed. The same
      for mirror_norev against ref_norev (MSE only).
      If it fails: the two codes differ in a way this reading missed, and that has to be found first.
  C3  Which choice matters? Prediction: none of the five moves the mean train or test MSE by more than
      0.1 %; the tail is the largest (three more updates, 1.7 % more points in the final mean).
  P4  Not a criterion of S0: a first look at the paper's ablation and at locality in k (S7). The paper, at
      n = 10^6 and k = 16,384 (61 points per cluster, as in both profiles): without revival +2.24 % test
      MSE and +2.97 % train MSE at T = 3 (Table 1, medians over 30 seeds), and 26.3 % of the clusters left
      with fewer than ten points, against 0.3 % with revival (Table 14; its number of epochs is not
      stated). If the update is local in k (EXPLAINING_EMEANS.md, sections 3 and 4) the reduced
      configuration gives about the same. Predicted for ref_norev against ref in the reduced profile:
      +1.5 to +3 % test MSE, and 18 to 35 % of the clusters under ten points.

Added after a code test, before the registered run (21 Nov 2026)
-----------------------------------------------------------------
A test of this script on seed 99, outside the registered seeds, gave mirror_norev equal to ref_norev to six
digits, and mirror 0.016 % (train) and 0.038 % (test) away from ref, with 1,619 revived clusters against
1,625. at_scale/s0_trace.py located the cause (output stored with the results): the two codes agree to 6e-8
up to and including the first revival, where they make the same 1,123 splits; in the next batch 16 points of
16,384 go to the other child of a split. The two children are 2*delta apart, so the gap between a point's two
squared distances (median 1.4e-5) is at the rounding of float32 for 0.4 % of the points. Past a revival, one
code reproduces another only if every bit agrees. A control for this cause was added, and a criterion:
  ref_ulp   the library itself, driven batch by batch, with every coordinate of the clusters created by its
            first revival moved once by one unit in the last place (about 6e-8 relative)
  C2b       mirror is as close to ref as ref_ulp is: the root-mean-square over the seeds of the relative
            differences in train MSE, and in test MSE, are within a factor 3 of each other.
            If mirror is further from ref than that, a difference between the two codes is still unexplained.
C2 is kept as written and reported as it comes out.

Output: results/<date>_s0_<profile>/meta.json and runs.jsonl (one line per run, appended as it ends). An
existing folder is never reused unless --resume is given, which only adds the missing runs.
Analysis: at_scale/s0_analyse.py.

Run:  python at_scale/s0_compare.py --profile reduced
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

PROFILES = {
    'reduced': dict(n=250_000, k=4_096, T=3, seeds=[0, 1, 2, 3, 4]),
    'full': dict(n=1_000_000, k=16_384, T=3, seeds=[0, 1, 2, 3, 4]),
}
VARIANTS = ['ref', 'ref_norev', 'ours', 'ours_norev', 'aligned', 'aligned_norev', 'mirror', 'mirror_norev',
            'mirror-tail', 'mirror-mass', 'mirror-delta', 'mirror-alpha', 'mirror-reset', 'ref_ulp', 'lloyd25']

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', choices=sorted(PROFILES), required=True)
ap.add_argument('--threads', type=int, default=4, help='BLAS and faiss threads (physical cores)')
ap.add_argument('--out', default=None, help='output folder (default results/<today>_s0_<profile>)')
ap.add_argument('--resume', action='store_true', help='add the missing runs to an existing folder')
ap.add_argument('--seeds', type=int, nargs='*', default=None, help='subset of the seeds (for tests)')
ap.add_argument('--variants', nargs='*', default=None, help='subset of the variants (for tests)')
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):   # before NumPy is imported
    os.environ[var] = str(args.threads)

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
from faiss.contrib.e_means import NumpyEmeans                                 # noqa: E402
from faiss.contrib.e_means import base as fbase                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import emeans_np as em                                                        # noqa: E402

faiss.omp_set_num_threads(args.threads)


def score(X, C, chunk=65536):
    """(MSE, cluster sizes): nearest centroid in float32, distance by direct difference in float64."""
    C = np.ascontiguousarray(C, dtype=np.float32)
    lab = faiss.knn(X, C, 1)[1].ravel()
    tot = 0.0
    for s in range(0, len(X), chunk):
        diff = X[s:s + chunk].astype(np.float64) - C[lab[s:s + chunk]].astype(np.float64)
        tot += float(np.einsum('nd,nd->', diff, diff))
    return tot / len(X), np.bincount(lab, minlength=len(C))


def faiss_assign(x, c):
    return faiss.knn(x, c, 1)[1].ravel(), None


def run_ref(X, k, T, seed, C0, revive):
    m = NumpyEmeans(X.shape[1], k, nepochs=T, batch_law='throughput', seed=seed,
                    unused_threshold=0.1 if revive else 0.0)
    C, _ = m.train(X, init_centroids=C0)
    r = m.recipe
    return np.array(C), dict(revived=int(m.n_splits), B=int(r['batch_size']), alpha0=float(r['alpha0']),
                             updates=int(r['total_steps']))


def run_ref_manual(X, k, T, seed, C0, ulp=False):
    """The library driven batch by batch, as its train() does. With ulp, every coordinate of the clusters
    created by the first revival is moved once by one unit in the last place."""
    n = len(X)
    m = NumpyEmeans(X.shape[1], k, nepochs=T, batch_law='throughput', seed=seed, capture_assignments=False,
                    unused_threshold=0.1)
    m.begin(n, C0)
    B = m.recipe['batch_size']
    choose, made = m._choose_splits, []

    def spy(rng):
        src, tgt = choose(rng)
        if src is not None:
            made.append(np.array(tgt))
        return src, tgt

    m._choose_splits = spy
    nudged = not ulp
    for epoch, rows in enumerate(m.recipe['epoch_rows']):
        order = np.random.RandomState(fbase._epoch_seed(seed, epoch)).permutation(n)
        for begin in range(0, rows, B):
            m.update(m._accumulate(X, order[begin:min(begin + B, rows)]))
            if not nudged and made:
                m._centroids[made[0]] = np.nextafter(m._centroids[made[0]], np.float32(np.inf))
                nudged = True
        m.end_epoch()
    C = np.array(m.finalize())
    r = m.recipe
    return C, dict(revived=int(m.n_splits), B=int(r['batch_size']), alpha0=float(r['alpha0']), updates=int(r['total_steps']))


def run_ours(X, k, T, seed, C0, **kw):
    lg = []
    C = em.emeans(X, k, T, seed=seed, C0=C0, log=lg, **kw)
    return C, dict(revived=int(sum(l['revived'] for l in lg)), B=int(lg[0]['batch']), alpha0=float(lg[0]['alpha']),
                   updates=len(lg))


def main():
    p = PROFILES[args.profile]
    n, k, T = p['n'], p['k'], p['T']
    seeds = p['seeds'] if args.seeds is None else args.seeds
    names = VARIANTS if args.variants is None else args.variants
    assert set(names) <= set(VARIANTS), names
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_s0_{args.profile}")
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume to add missing runs, or --out)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)

    data_check = deep_data.check()
    assert all(data_check.values()), data_check
    X, Xte = deep_data.load(n, verify=False)
    d = X.shape[1]
    B_lib, a_lib = fbase._resolve_recipe(n, k, T, 'throughput', None, None)
    B_paper, a_paper = em.law(n, k, T)
    assert B_lib == B_paper, (B_lib, B_paper)
    lib = dict(B=B_lib, alpha0=a_lib, tail='keep', init_mass=fbase._INIT_USAGE, delta=fbase._SPLIT_EPSILON,
               reset_last=False)
    mir = dict(lib, draws='faiss', assign_fn=faiss_assign)
    settings = {
        'ours': {}, 'ours_norev': dict(revive=False),
        'aligned': lib, 'aligned_norev': dict(lib, revive=False),
        'mirror': mir, 'mirror_norev': dict(mir, revive=False),
        'mirror-tail': dict(mir, tail='drop'), 'mirror-mass': dict(mir, init_mass=1e-10),
        'mirror-delta': dict(mir, delta=2.0 ** -7), 'mirror-alpha': dict(mir, alpha0=a_paper),
        'mirror-reset': dict(mir, reset_last=True),
    }

    def git(*a):
        try:
            return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
        except OSError:
            return ''

    meta = dict(
        script='at_scale/s0_compare.py', profile=args.profile, n=n, k=k, T=T, d=d, seeds=seeds, variants=names,
        started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
        cpu=platform.processor() or platform.machine(), threads=args.threads,
        versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__),
        git_commit=git('rev-parse', '--short', 'HEAD'), git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
        data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=data_check, n_test=int(len(Xte))),
        library=dict(B=int(B_lib), alpha0=float(a_lib), init_mass=fbase._INIT_USAGE, delta=fbase._SPLIT_EPSILON,
                     tau=fbase._UNUSED_THRESHOLD, check_every=fbase._CHECK_UNUSED_EVERY),
        paper=dict(B=int(B_paper), alpha0=float(a_paper), init_mass=1e-10, delta=2.0 ** -7),
    )
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)

    for seed in seeds:
        C0 = np.ascontiguousarray(X[np.random.RandomState(seed).permutation(n)[:k]])
        for name in names:
            if (name, seed) in done:
                continue
            t0 = time.perf_counter()
            if name in ('ref', 'ref_norev'):
                C, info = run_ref(X, k, T, seed, C0, revive=(name == 'ref'))
            elif name == 'ref_ulp':
                C, info = run_ref_manual(X, k, T, seed, C0, ulp=True)
            elif name == 'lloyd25':
                C, _ = em.lloyd(X, C0, 25)
                info = dict(revived=0, B=n, alpha0=1.0, updates=25)
            else:
                C, info = run_ours(X, k, T, seed, C0, **settings[name])
            secs = time.perf_counter() - t0
            tr, sizes = score(X, C)
            te, _ = score(Xte, C)
            rec = dict(profile=args.profile, variant=name, seed=seed, train_mse=tr, test_mse=te,
                       dead_lt10=int((sizes < 10).sum()), starved_lt5pct=int((sizes < 0.05 * n / k).sum()),
                       empty=int((sizes == 0).sum()), imbalance=float(k * (sizes.astype(np.float64) ** 2).sum() / n ** 2),
                       seconds=round(secs, 2), finite=bool(np.isfinite(C).all()), **info)
            with open(runs_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f"seed {seed} {name:<14} train {tr:.6f} test {te:.6f} revived {info['revived']:>5} "
                  f"dead<10 {rec['dead_lt10']:>5} updates {info['updates']:>3} alpha0 {info['alpha0']:.4f} "
                  f"{secs:6.1f}s", flush=True)

        # once per seed: the library started by itself gives the centroids it gives when handed C0
        if ('init_check', seed) not in done and 'ref' in names and seed == seeds[0]:
            m = NumpyEmeans(d, k, nepochs=T, batch_law='throughput', seed=seed, unused_threshold=0.1)
            Ca, _ = m.train(X)
            Cb, _ = run_ref(X, k, T, seed, C0, True)
            Cc, _ = run_ref_manual(X, k, T, seed, C0, ulp=False)
            same = bool(np.array_equal(np.array(Ca), Cb))
            manual = bool(np.array_equal(Cb, Cc))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(dict(profile=args.profile, variant='init_check', seed=seed, identical=same,
                                        manual_identical=manual)) + '\n')
            print(f"seed {seed}: library with its own start == library given C0 (and repeatable): {same}; "
                  f"library driven batch by batch == its train(): {manual}", flush=True)


if __name__ == '__main__':
    main()
