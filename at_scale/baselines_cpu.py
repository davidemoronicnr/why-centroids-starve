"""External baselines on the CPU at the paper's setting (block 3 of the session of 22-23 Nov 2026).

Settings and predictions written on 22 Nov 2026, late afternoon, before the code test; settings may be refined
before the registered run, never after (rule 1).

Purpose. To place H (Hartigan's rule with the Kish size, results/2026-11-22_sh_paper/) next to the paper's baseline
and two published improvements of e-means, on the same data, from the same starts where a method accepts one.

  faiss25     faiss.Kmeans(d, k, niter=25), every other option at faiss 1.16.0's default (seed 1234;
              max_points_per_centroid 256, so no subsampling at n/k = 61; empty clusters split as faiss does),
              trained from the start (init_centroids). The paper's baseline.
  emeans_cpu  the library's NumpyEmeans (faiss 1.16.0, CPU): nepochs 3, batch_law "throughput", unused_threshold 0.1,
              seed = the seed, from the start. e-means as PISCES's author ran it; the pair of `pisces`.
  pisces      aries.pisces(x, k, nepochs=3, seed=seed, init=start) with its default configuration (PISCES =
              PISCES_V10 + fused statistics kernel + 8-bit codec; grow 0). Files of huggingface.co/Nabidnur/PISCES at
              commit c09a3f48ced3bdadce2f3402cc67c0609006cd82 (read on 21 Nov), kept in .venv/src/pisces_c09a3f48/,
              SHA-256 checked at import. numba 0.68.1.
  hmeans      hmeans.HMeans(n_clusters=k, n_passes=3, random_state=seed, backend="numpy"), defaults otherwise.
              Package github.com/heldernoid/hmeans at commit f7a11428f5597acdf1e76979a4bad5dee78f6608 (read on
              22 Nov), kept in .venv/src/hmeans_f7a11428/. At n/k = 61 its rule sets ema_frac 0.8:
              - two EMA passes with the batch and step of T = 2 (B = 32,768), Hartigan's rule in the second;
              - then one exact Hartigan pass.
              Its warm start (k/16 coarse centroids, children allocated by SSE) replaces the start, so h-means is
              compared in distribution. Backend "numpy" because "auto" would take the GPU, which the GPU runs use;
              the package says the two backends agree up to the order of summation.

Settings.
- Data: DEEP* 1M (deep_data.py), n = 10^6, k = 16,384, d = 96; seeds 1-5.
- Start of seed s: the training rows torch.randperm(n, generator=torch.Generator('cuda').manual_seed(s),
  device='cuda')[:k], the starts of S-H, S3 and the decomposition. They are computed in a child process, the only
  GPU work here, and stored in starts.npz; a rerun recomputes them and checks they are equal.
- Threads: three (BLAS, OpenMP, Numba, faiss), leaving a core to the GPU runs. Wall-clock is recorded; it is not
  comparable with the GPU runs or with the machines of the papers.
- Scoring, on the CPU: nearest centroid by faiss.knn (float32), squared distances accumulated in float64.
  - train MSE on the n rows;
  - test MSE on the paper's 5,000 rows ("paper") and on the auxiliary 100,000 rows ("aux");
  - sizes as in gpu_driver.sizes: starved = below 5 % of the mean size, rows < 10, empty, imbalance.
- Recorded per run: wall-clock of the fit and of the scoring, and peak memory of the process.
- Final centroids: float32 .npy in centroids/<results folder>/<method>_seed<s>.npy.

Predictions. The comparisons with GPU runs use results/2026-11-22_sh_paper/, seeds 1-5, same starts.
  P1  faiss25 is our Lloyd reference: its train MSE and test MSE (paper) are within 0.1 % of lloyd25 of S-H in every
      seed (same start; faiss splits empty clusters, our lloyd25 leaves them). If it fails, every "against Lloyd"
      of the findings is restated against faiss25.
  P2  emeans_cpu is the GPU class's e-means: the median per-seed difference to L_rev of S-H is within 0.05 % in
      train MSE and within 0.1 % in test MSE (paper). Same start, another batch order.
  P3  PISCES reproduces its README at 3 epochs. Its test MSE (paper) is below emeans_cpu's by 0.19 to 0.35 % (median
      of the paired differences; their 95 % interval), and below it in 5 of 5 seeds.
  P4  h-means at 3 passes ends below e-means in train MSE: 0.2 to 0.8 % below the median of emeans_cpu (median of
      h-means), and every h-means seed below that median. The band comes from its own logged 3-pass runs with
      ema_frac 0.8 at 56-71 points per cluster (experiments/results/main.jsonl and v2.jsonl of the package:
      GMM -0.25 %, GloVe -0.30 %, SIFT -0.48 %, NYTimes -0.78 %). There their test differences were -0.44 to +0.04 %,
      so the test MSE has no prediction.
  No prediction: the order of H (H_norev of S-H), PISCES and h-means. It is reported for the train MSE and both
  test sets.

Code test: seed 99 at the reduced configuration (n = 250,000, k = 4,096), run on 22 Nov at 16:12 beside S3, before
the registered run, into results/2026-11-22_bl_codetest_seed99/; the GPU numbers are those of seed 99 in
results/2026-11-22_shd_codetest_seed99/. Nothing was changed after it. What it showed:
- faiss25 against our lloyd25: train -0.004 %, test (paper) -0.003 %;
- emeans_cpu against L_rev of the GPU class: train -0.011 %, test +0.016 %;
- pisces against emeans_cpu: train -0.255 %, test -0.222 % (paper), -0.275 % (aux);
- hmeans against emeans_cpu: train -0.407 %, test -0.077 % (paper), -0.051 % (aux);
- against H_norev: pisces train +0.059 % and test -0.291 % (paper), hmeans train -0.093 % and test -0.146 %;
- fit times with three threads: emeans_cpu 6.7 s, pisces 6.2 s, hmeans 30.5 s, faiss25 44.4 s;
- peak memory 1.4 GB, reached in hmeans.

Run:  python at_scale/baselines_cpu.py [--profile reduced] [--seeds ...] [--methods ...] [--out DIR] [--resume]
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', default='paper', choices=['paper', 'reduced'])
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
ap.add_argument('--methods', nargs='*', default=None)
ap.add_argument('--threads', type=int, default=3)
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[var] = str(args.threads)

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402

SRC = os.path.join(ROOT, '.venv', 'src')
PISCES_DIR, PISCES_COMMIT = os.path.join(SRC, 'pisces_c09a3f48'), 'c09a3f48ced3bdadce2f3402cc67c0609006cd82'
PISCES_SHA256 = {
    'aries/__init__.py': 'eaaa710f25ee60e6f8f4bc71b30a8d5584c19497bcdc64385ef5cc04511dea35',
    'aries/_kernels.py': '9384798ffd3ecc28581dc28b278cb4937e974e98f4953fe2b0de0dc3af180cad',
    'aries/pemeans.py': '694ef3908e3fd84f821def84561163e6e858bb4645aca25c9bef9942021ae73a',
    'aries/pisces.py': 'd661bc68c052ece4d0583aaa3adbda2ff5d95fd5afe71ef76b200aaf41904ee8',
}
HMEANS_DIR, HMEANS_COMMIT = os.path.join(SRC, 'hmeans_f7a11428'), 'f7a11428f5597acdf1e76979a4bad5dee78f6608'
for rel, h in PISCES_SHA256.items():
    got = hashlib.sha256(open(os.path.join(PISCES_DIR, rel), 'rb').read()).hexdigest()
    assert got == h, f"{rel} of PISCES differs from the files of commit {PISCES_COMMIT}"
git_h = lambda *a: subprocess.run(('git', '-C', HMEANS_DIR) + a, capture_output=True, text=True).stdout.strip()
assert git_h('rev-parse', 'HEAD') == HMEANS_COMMIT, "h-means is not at the commit read on 22 Nov"
assert git_h('status', '--porcelain', '--untracked-files=no') == '', "h-means has local changes"
sys.path[:0] = [PISCES_DIR, HMEANS_DIR]
from faiss.contrib.e_means import NumpyEmeans                                # noqa: E402
from aries import pisces as pisces_train                                      # noqa: E402
from aries.pemeans import PISCES as PISCES_CONFIG                              # noqa: E402
from hmeans import HMeans                                                     # noqa: E402
import numba                                                                  # noqa: E402

faiss.omp_set_num_threads(args.threads)
PROFILES = dict(paper=(1_000_000, 16_384), reduced=(250_000, 4_096))
N, K = PROFILES[args.profile]
T = 3
METHODS = ('emeans_cpu', 'pisces', 'hmeans', 'faiss25')
OWN_START = ('hmeans',)

START_CODE = r'''
import sys, numpy as np, torch
n, k, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
dev = torch.device('cuda')
out = {f'seed{s}': torch.randperm(n, generator=torch.Generator(device=dev).manual_seed(s), device=dev)[:k].cpu().numpy()
       for s in map(int, sys.argv[4:])}
np.savez(path, torch_version=np.array(torch.__version__), gpu=np.array(torch.cuda.get_device_name(0)), **out)
'''


def starts(seeds, out):
    """Row indices of the starts, from the GPU in a child process; stored once, checked on every rerun."""
    tmp = os.path.join(out, f'.starts_{os.getpid()}.npz')
    subprocess.run([sys.executable, '-c', START_CODE, str(N), str(K), tmp] + [str(s) for s in seeds], check=True)
    new = dict(np.load(tmp))
    path = os.path.join(out, 'starts.npz')
    if os.path.exists(path):
        old = dict(np.load(path))
        for key in new:
            if key.startswith('seed') and key in old:
                assert np.array_equal(old[key], new[key]), f"start {key} differs from the stored one"
        os.remove(tmp)
        missing = [k for k in new if k.startswith('seed') and k not in old]
        assert not missing, f"starts.npz lacks {missing}: run these seeds into a new folder"
    else:
        os.rename(tmp, path)
    return {int(k[4:]): v.astype(np.int64) for k, v in new.items() if k.startswith('seed')}


def nearest(xq, c):
    return faiss.knn(np.ascontiguousarray(xq), np.ascontiguousarray(c), 1)[1].ravel()


def mse64(xq, c, lab, chunk=65536):
    tot = 0.0
    for s in range(0, len(xq), chunk):
        diff = xq[s:s + chunk].astype(np.float64) - c[lab[s:s + chunk]].astype(np.float64)
        tot += float(np.einsum('ij,ij->', diff, diff))
    return tot / len(xq)


def sizes(lab, k, n):
    sz = np.bincount(lab, minlength=k)
    return dict(starved=int((sz < 0.05 * n / k).sum()), lt10=int((sz < 10).sum()), empty=int((sz == 0).sum()),
                imbalance=float(k * (sz.astype(np.float64) ** 2).sum() / n ** 2))


def score(X, sets, c):
    lab = nearest(X, c)
    out = dict(train_mse=mse64(X, c, lab), final=sizes(lab, len(c), len(X)))
    for name, xt in sets.items():
        out[f'test_mse_{name}'] = mse64(xt, c, nearest(xt, c))
    return out


def jsonable(d):
    return json.loads(json.dumps(d, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))


def fit(method, X, c0, seed):
    """Final centroids (float32) and what the method reports about itself."""
    if method == 'faiss25':
        km = faiss.Kmeans(X.shape[1], K, niter=25)
        km.train(X, init_centroids=c0)
        cp = km.cp
        return km.centroids.copy(), dict(
            iterations=len(km.obj), obj_first=float(km.obj[0]), obj_last=float(km.obj[-1]),
            splits=int(sum(s['nsplit'] for s in km.iteration_stats)),
            params={a: getattr(cp, a) for a in ('niter', 'nredo', 'seed', 'max_points_per_centroid',
                                                'min_points_per_centroid', 'spherical', 'int_centroids')})
    if method == 'emeans_cpu':
        km = NumpyEmeans(X.shape[1], K, nepochs=T, seed=seed, batch_law='throughput', unused_threshold=0.1)
        c, _ = km.train(X, init_centroids=c0)
        return np.array(c, dtype=np.float32), dict(splits=int(km.n_splits), recipe=jsonable(
            {key: km.recipe[key] for key in km.recipe if key != 'epoch_rows'}))
    if method == 'pisces':
        c, km, info = pisces_train(X, K, nepochs=T, seed=seed, init=c0)
        return np.array(c, dtype=np.float32), dict(splits=int(km.n_splits), recipe=jsonable(
            {key: km.recipe[key] for key in km.recipe if key != 'epoch_rows'}), stages=jsonable(info['stages']))
    if method == 'hmeans':
        est = HMeans(n_clusters=K, n_passes=T, random_state=seed, backend='numpy').fit(X)
        core = est._core_
        return est.cluster_centers_.astype(np.float32), dict(
            splits=int(core.n_splits_), recipe=jsonable(est.recipe_), passes_spent=float(est.n_passes_),
            core_fit_s=float(core.fit_time_), warm_s=float(getattr(core, 'warm_time_', float('nan'))),
            train_mse_reported=float(est.inertia_) / len(X))
    raise ValueError(method)


def main():
    methods = list(METHODS) if args.methods is None else args.methods
    assert set(methods) <= set(METHODS), methods
    seeds = args.seeds if args.seeds is not None else [1, 2, 3, 4, 5]
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_baselines_cpu")
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(os.path.normpath(out)))
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['method'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load(N, verify=False)
    sets = dict(paper=np.ascontiguousarray(Xte), aux=deep_data.load_aux())
    st = starts(seeds, out)
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    cpu = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?')
    meta = dict(script='at_scale/baselines_cpu.py', profile=args.profile, n=N, k=K, T=T, seeds=seeds, methods=methods,
                threads=args.threads, centroids_folder=os.path.relpath(cdir, ROOT),
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(), cpu=cpu,
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              faiss_install='PyPI wheel faiss-cpu, not built from source', numba=numba.__version__),
                pisces_source=f"huggingface.co/Nabidnur/PISCES commit {PISCES_COMMIT}", pisces_sha256=PISCES_SHA256,
                pisces_config=jsonable(PISCES_CONFIG),
                hmeans_source=f"github.com/heldernoid/hmeans commit {HMEANS_COMMIT}",
                starts='torch.randperm on the CUDA device, generator seeded with the seed, first k rows (starts.npz)',
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=check, n_test=int(len(Xte)),
                          aux_file=os.path.relpath(deep_data.AUX_PATH, ROOT), aux_sha256=deep_data.AUX_SHA256))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    for seed in seeds:
        for method in methods:
            if (method, seed) in done:
                continue
            c0 = None if method in OWN_START else np.ascontiguousarray(X[st[seed]])
            t0 = time.perf_counter()
            C, info = fit(method, X, c0, seed)
            t1 = time.perf_counter()
            rec = dict(method=method, seed=seed, profile=args.profile, n=N, k=K, T=T,
                       start='own (warm start)' if method in OWN_START else 'start of S-H (starts.npz)',
                       finite=bool(np.isfinite(C).all()))
            rec.update(score(X, sets, C))
            t2 = time.perf_counter()
            rec.update(fit_s=t1 - t0, score_s=t2 - t1, peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                       info=info, finished=datetime.datetime.now().isoformat(timespec='seconds'))
            with open(os.path.join(cdir, f"{method}_seed{seed}.npy"), 'xb') as f:
                np.save(f, C.astype(np.float32))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            fs = rec['final']
            print(f"seed {seed} {method:<10} train {rec['train_mse']:.6f} test {rec['test_mse_paper']:.6f} "
                  f"aux {rec['test_mse_aux']:.6f}; starved {fs['starved']:>5} empty {fs['empty']:>4}; "
                  f"splits {info.get('splits', 0)}; fit {rec['fit_s']:.1f}s score {rec['score_s']:.1f}s; "
                  f"peak {rec['peak_rss_mb']:.0f} MB", flush=True)


if __name__ == '__main__':
    main()
