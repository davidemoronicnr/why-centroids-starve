"""Does the authors' GPU class run on this machine's GPU, and with which kernels?

A check of the environment, not an experiment (AT_SCALE_PLAN.md, section 2: "whether the laptop GPU is
visible inside WSL, and whether the Triton path runs on a 4 GB card"). Fixed before the run, 21 Nov 2026:

  sizes     reduced: n = 250,000, k = 4,096      ablation size: n = 1,000,000, k = 16,384      T = 3
  data      DEEP* (at_scale/deep_data.py); starting centroids X[RandomState(0).permutation(n)[:k]], seed 0
  classes   Emeans, default                      FP32 data, BF16 operands in the assignment
            QuantizedEmeans(quantizer=None)      native FP32
            Emeans(assignment_backend="native")  plain PyTorch kernels, the fallback (reduced size only)
  reported  kernels chosen (recipe["assignment_backend"]); seconds of the first call (with compilation) and
            of a second, identical call; peak GPU memory of the second call; test MSE of both calls, and
            train MSE at the reduced size, with the scorer of s0_compare.py (faiss.knn in float32,
            distance by direct difference in float64)

The shuffles and donor draws of the GPU class come from a different generator from the CPU class's, so its
losses are comparable to those of NumpyEmeans in distribution only.

Run:  python at_scale/gpu_check.py [OUT]      (the printed lines are stored in OUT, never over a file)
"""
import os
import sys
import time

OUT = sys.argv[1] if len(sys.argv) > 1 else None
if OUT is not None and os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten: give a new path")
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '4'

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402
from faiss.contrib.e_means import Emeans, QuantizedEmeans                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402

faiss.omp_set_num_threads(4)
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)


def score(X, C, chunk=65536):
    C = np.ascontiguousarray(C, dtype=np.float32)
    lab = faiss.knn(X, C, 1)[1].ravel()
    tot = 0.0
    for s in range(0, len(X), chunk):
        diff = X[s:s + chunk].astype(np.float64) - C[lab[s:s + chunk]].astype(np.float64)
        tot += float(np.einsum('nd,nd->', diff, diff))
    return tot / len(X)


def save():
    if OUT is not None:
        os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
        open(OUT, 'x').write('\n'.join(out) + '\n')


P(f"torch {torch.__version__} (CUDA build {torch.version.cuda}), faiss {faiss.__version__}, numpy {np.__version__}")
if not torch.cuda.is_available():
    P("CUDA is not available to PyTorch: nothing to check"); save(); sys.exit(0)
prop = torch.cuda.get_device_properties(0)
P(f"GPU: {prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB, compute capability {prop.major}.{prop.minor}")
try:
    import triton
    P(f"triton {triton.__version__}")
except Exception as e:                                                        # noqa: BLE001
    P(f"triton not importable: {type(e).__name__}: {e}")

T, seed = 3, 0
for label, n, k in (('reduced', 250_000, 4_096), ('ablation size', 1_000_000, 16_384)):
    X, Xte = deep_data.load(n)
    d = X.shape[1]
    C0 = np.ascontiguousarray(X[np.random.RandomState(seed).permutation(n)[:k]])
    xg, c0g = torch.from_numpy(X).cuda(), torch.from_numpy(C0).cuda()
    P()
    P(f"{label}: n = {n:,}, k = {k:,}, d = {d}, T = {T}, seed {seed}; data on the GPU: {xg.numel() * 4 / 2 ** 20:.0f} MiB")
    makers = [('Emeans, default (BF16 operands)', lambda: Emeans(d, k, nepochs=T, batch_law='throughput', seed=seed, unused_threshold=0.1)),
              ('QuantizedEmeans, quantizer=None (FP32)',
               lambda: QuantizedEmeans(d, k, nepochs=T, batch_law='throughput', seed=seed, quantizer=None,
                                       unused_threshold=0.1))]
    if label == 'reduced':
        makers.append(('Emeans, assignment_backend="native"',
                       lambda: Emeans(d, k, nepochs=T, batch_law='throughput', seed=seed, assignment_backend='native',
                              unused_threshold=0.1)))
    for name, make in makers:
        try:
            res = []
            for call in range(2):
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                m = make()
                t0 = time.perf_counter()
                C, _ = m.train(xg, init_centroids=c0g)
                torch.cuda.synchronize()
                secs = time.perf_counter() - t0
                Cn = C.detach().float().cpu().numpy()
                res.append((secs, torch.cuda.max_memory_allocated() / 2 ** 20, score(Xte, Cn),
                            score(X, Cn) if label == 'reduced' else float('nan'), m))
            m = res[1][4]
            P(f"  {name:<40} kernels: {m.recipe.get('assignment_backend')}; B = {m.recipe['batch_size']:,}, "
              f"alpha0 = {m.recipe['alpha0']:.4f}, {m.recipe['total_steps']} updates, {m.n_splits} revived")
            P(f"  {'':<40} first call {res[0][0]:.2f} s, second call {res[1][0]:.2f} s; peak GPU memory {res[1][1]:.0f} MiB; "
              f"test MSE {res[0][2]:.6f} and {res[1][2]:.6f}"
              + (f"; train MSE {res[0][3]:.6f} and {res[1][3]:.6f}" if label == 'reduced' else ''))
        except Exception as e:                                                # noqa: BLE001
            P(f"  {name:<40} FAILED: {type(e).__name__}: {str(e)[:300]}")
    del xg, c0g
    torch.cuda.empty_cache()
save()
