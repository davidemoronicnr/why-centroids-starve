"""Timing of the building blocks of at_scale/landscape_certificate.py at the paper's scale (nothing saved)."""
import os, sys, time
sys.argv = [sys.argv[0]]
ROOT = os.path.expanduser('~/emeans_fm_tda')
sys.path.insert(0, os.path.join(ROOT, 'at_scale'))
import landscape_certificate as lc   # parses empty argv: profile paper
import numpy as np, torch
import deep_data, gpu_driver as gd
X, _ = deep_data.load(1_000_000, verify=False)
x = torch.from_numpy(X.copy()).cuda(); xn = (x * x).sum(1)
C = torch.from_numpy(np.load(os.path.join(ROOT, 'centroids/2026-11-22_sh_decompose/lloyd25_seed1.npy'))).cuda()
def T(f, *a):
    torch.cuda.synchronize(); t = time.perf_counter(); r = f(*a); torch.cuda.synchronize(); return r, time.perf_counter() - t
A, t1 = T(lc.exact2, x, C); print('exact2', round(t1, 2), 's; F', A['F'], 'reranked', A['reranked'], 'lowgap', A['low_gap'])
R, t2 = T(lc.analyse, x, C, A); print('analyse', round(t2, 2), 's')
_, t3 = T(lc.dist64, x, C[0]); print('dist64 per move', round(t3 * 1000, 1), 'ms')
_, t4 = T(gd.lloyd, x, xn, C, 1); print('gd.lloyd 1 iteration', round(t4, 2), 's')
for th in lc.THETAS:
    p, t5 = T(lc.pick_pairs, R, th * A['F']); print('theta', th, 'pairs', len(p), round(t5, 2), 's')
print('peak GPU GiB', torch.cuda.max_memory_allocated() / 2 ** 30)
