"""Are the +20 codebooks of the landscape certificate local minima of the k-means loss? (24 Nov 2026, about 05:17 (the docstring first said 05:45 by mistake; committed at 05:18); written after
the registered run of at_scale/landscape_certificate.py had ended and its analysis had been read: a check, not a
registered step, prompted by the control d_L being exactly 0 for Hartigan25 in all five seeds.)

Why it matters [derived]. The certificate bounds the persistence of the H0 bar of a local minimum m in the component of
C_0 by F(C_0) + b_seq - F(m). If the float64 Lloyd update M of C_0 keeps every row's nearest centroid, and no row is
tied (within the rounding of M to float32) between its two nearest centroids, then F equals near M the convex quadratic
Q_a of that assignment and M is its minimiser, so M is a local minimum (strict along every non-empty cluster). The
segment from C_0 to M is a descent path (L4), so M lies in C_0's component and its bar has persistence at most
b_seq + (F(C_0) - F(M)).

Settings (fixed before the run).
- Codebooks: centroids/2026-11-23_landscape_certificate/<arm>_seed<s>_lloyd20.npy, the seven arms, seeds 1-5 (35).
- Data: DEEP* 1M (deep_data.load, verified fingerprints). Laptop GPU.
- For each codebook C:
  - exact2 (float32 top-4 candidates, float64 re-rank by direct difference) gives l1, d1, l2, d2;
  - M = float64 means of the clusters of l1 (an empty cluster keeps its centroid); max |M - C| over all coordinates;
  - exact2 at M rounded to float32 (M32): rows whose nearest centroid differs from l1; F(M32) - F(C) over F(C);
  - the smallest gap d2 - d1 at C and at M32 (squared distances, float64), and the rows with a gap below 1e-6 and
    below 1e-9 at M32;
  - empty clusters (no row) at C.
- Prediction: Hartigan25: 0 rows change in every seed, |F(M32) - F(C)| / F(C) <= 1e-12, no row with a gap below 1e-6
  at M32; hence M is a local minimum and the persistence of its bar is at most b_seq + (F(C_0) - F(M)). Every other
  arm: rows change in every seed (their d_L > 0).
- Outputs: results/2026-11-24_lcert_fixed_point/ (runs.jsonl, meta.json); the script refuses to write over them.

Run:  python at_scale/landscape_certificate_fixed_point.py
"""
import datetime
import json
import os
import subprocess
import sys
import time

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '4'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
_argv = sys.argv
sys.argv = [sys.argv[0]]                       # landscape_certificate parses its own arguments at import: defaults
import landscape_certificate as lc             # noqa: E402  (profile paper; exact2 only)
sys.argv = _argv
import numpy as np                             # noqa: E402
import torch                                   # noqa: E402
import deep_data                               # noqa: E402

OUT = os.path.join(ROOT, 'results/2026-11-24_lcert_fixed_point')
CB = os.path.join(ROOT, 'centroids/2026-11-23_landscape_certificate')
ARMS = ['L_norev', 'lloyd25', 'L_rev', 'H_norev', 'Hartigan25', 'pisces', 'hmeans']
SEEDS = [1, 2, 3, 4, 5]


@torch.no_grad()
def means64(x, l1, C, chunk=131072):
    k, d = C.shape
    S = torch.zeros((k, d), dtype=torch.float64, device=x.device)
    cnt = torch.zeros(k, dtype=torch.float64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        S.index_add_(0, l1[s:s + chunk], x[s:s + chunk].double())
        cnt.index_add_(0, l1[s:s + chunk], torch.ones(min(chunk, x.shape[0] - s), dtype=torch.float64, device=x.device))
    M = torch.where((cnt > 0)[:, None], S / cnt.clamp_min(1)[:, None], C.double())
    return M, int((cnt == 0).sum())


def main():
    os.makedirs(OUT, exist_ok=False)
    meta = dict(script='at_scale/landscape_certificate_fixed_point.py', started=datetime.datetime.now().isoformat(timespec='seconds'),
                gpu=torch.cuda.get_device_name(0),
                git_commit=subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
                git_dirty=bool(subprocess.run(['git', 'status', '--porcelain', '--', 'at_scale'], cwd=ROOT, capture_output=True, text=True).stdout.strip()),
                codebooks=CB, arms=ARMS, seeds=SEEDS)
    with open(os.path.join(OUT, 'meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    X, _ = deep_data.load(1_000_000, verify=True)
    x = torch.from_numpy(X.copy()).cuda()
    with open(os.path.join(OUT, 'runs.jsonl'), 'x') as f:
        for arm in ARMS:
            for s in SEEDS:
                t0 = time.perf_counter()
                C = torch.from_numpy(np.load(os.path.join(CB, f'{arm}_seed{s}_lloyd20.npy'))).cuda()
                A = lc.exact2(x, C)
                M, empty = means64(x, A['l1'], C)
                M32 = M.float()
                B = lc.exact2(x, M32)
                gB = B['d2'] - B['d1']
                r = dict(arm=arm, seed=s, F=A['F'], F_M32=B['F'], rel_F_M32_minus_F=(B['F'] - A['F']) / A['F'],
                         max_abs_M_minus_C=float((M - C.double()).abs().max()), max_abs_M_minus_M32=float((M - M32.double()).abs().max()),
                         rows_nearest_changed=int((B['l1'] != A['l1']).sum()), empty_clusters=empty,
                         min_gap_C=float((A['d2'] - A['d1']).min()), min_gap_M32=float(gB.min()),
                         rows_gap_lt_1e6_M32=int((gB < 1e-6).sum()), rows_gap_lt_1e9_M32=int((gB < 1e-9).sum()),
                         seconds=round(time.perf_counter() - t0, 1))
                f.write(json.dumps(r) + '\n'); f.flush()
                print(json.dumps(r), flush=True)


if __name__ == '__main__':
    main()
