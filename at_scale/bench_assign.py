"""Throughput of one pass of assignment on this machine's CPU, by number of threads.

A measurement of the environment, not an experiment. One pass = nearest centroid of n points among k
centroids in dimension d, counted as 2*n*k*d floating-point operations (AT_SCALE_PLAN.md, section 2).
Reduced configuration: the first 250,000 rows of DEEP*, k = 4,096 centroids drawn from them, d = 96.
For each thread count: faiss.knn (what NumpyEmeans uses) and assign() of emeans_np.py (a NumPy product),
best of three passes.

Run:  python at_scale/bench_assign.py THREADS [OUT]     (one thread count per process: OpenBLAS reads
      its thread count when NumPy is imported; the line is appended to OUT)
"""
import os
import sys
import time

threads = int(sys.argv[1])
OUT = sys.argv[2] if len(sys.argv) > 2 else None
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = str(threads)

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import emeans_np as em                                                        # noqa: E402

faiss.omp_set_num_threads(threads)
X, _ = deep_data.load(250_000)
C = np.ascontiguousarray(X[np.random.default_rng(0).choice(len(X), 4096, replace=False)])
flop = 2.0 * len(X) * len(C) * X.shape[1]


def best(f, reps=3):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return min(ts)


tf, tn = best(lambda: faiss.knn(X, C, 1)), best(lambda: em.assign(X, C))
line = (f"{threads} threads: faiss.knn {tf:.2f} s = {flop / tf / 1e9:.0f} GFLOP/s; emeans_np.assign {tn:.2f} s = "
        f"{flop / tn / 1e9:.0f} GFLOP/s   (n = {len(X):,}, k = {len(C):,}, d = {X.shape[1]}: {flop:.2e} flop per pass; "
        f"numpy {np.__version__}, faiss {faiss.__version__})")
print(line)
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    with open(OUT, 'a') as f:
        f.write(line + '\n')
