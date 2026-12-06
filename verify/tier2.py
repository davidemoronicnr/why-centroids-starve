"""Tier 2 of verify.py: the central claims on a CPU, with the independent implementation at_scale/emeans_np.py.

Written on 29 Nov 2026, before the reference run on the laptop. NumPy only: no GPU, no Faiss, no PyTorch.

Why the reduced configuration. The brief asks for Lloyd 25, L_norev and H_norev with emeans_np.py at the paper's
setting within 30 minutes on 4 cores, and for the reduced configuration otherwise. On the laptop (i7-11370H, 4
threads) one Lloyd iteration of emeans_np at n = 10^6, k = 16,384 took 109 s on 29 Nov, so Lloyd 25 alone would take
about 45 minutes. Tier 2 therefore runs at the reduced configuration of this project.

Setting.
- DEEP1M, the first 250,000 training rows (at_scale/deep_data.py; the authors' fingerprints are checked); k = 4,096;
  T = 3.
- Start: rows numpy.random.default_rng(1).choice(250000, 4096, replace=False) (NumPy's PCG64 gives the same rows on
  every platform).
- The library's recipe for this size, given explicitly because emeans_np's own law() rounds the coefficients:
  B = 16,384 and alpha0 = 0.3665460416967571, as resolved by faiss 1.16.0
  (results/2026-11-29_two_implementations/result.json).
- Arms:
  lloyd25  emeans_np.lloyd, 25 iterations from the start
  L_norev  emeans_np.emeans, nearest-centroid assignment, no revival
  H_norev  emeans_np.emeans, assign_rule 'hartigan_kish', no revival
  Both e-means arms use the switches that reproduce the library's choices: tail 'keep', init_mass 2**-16,
  reset_last False, draws 'faiss'; seed 1.
- Scored the same way for every arm: nearest centroid by emeans_np.assign (float32), squared distances by direct
  difference in float64; starved = clusters below 5 % of the mean size (at most 3 rows).

The claims of at_scale/reproduce_central.py, read here at the reduced size:
  C1  L_norev ends with at least 25 % of the clusters starved.
  C2  H_norev ends with fewer than 0.1 % starved.
  C3  H_norev's train MSE is at least 0.6 % below lloyd25's.
  C4  L_norev's train MSE is at least 2 % above lloyd25's.
The laptop's reference run is stored in results/2026-11-29_tier2_reference/result.json. On another machine tier 2
passes when C1-C4 hold. Its numbers are also compared with the reference: NumPy and BLAS may round differently, so
those differences are reported, not judged.

Run (the reference):  python verify/tier2.py --store results/2026-11-29_tier2_reference
"""
import argparse
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
N, K, T, SEED = 250_000, 4_096, 3, 1
B, ALPHA0 = 16_384, 0.3665460416967571


def run(log=print):
    import numpy as np
    sys.path.insert(0, str(ROOT / 'at_scale'))
    import deep_data
    import emeans_np
    check = deep_data.check()
    if not all(check.values()):
        raise RuntimeError(f"DEEP1M does not match the paper's fingerprints: {check}")
    X, _ = deep_data.load(N, verify=False)
    X = np.ascontiguousarray(X, dtype=np.float32)
    start = np.random.default_rng(SEED).choice(N, K, replace=False)
    C0 = X[start].copy()

    def score(C):
        lab, _ = emeans_np.assign(X, np.asarray(C, np.float32))
        tot = 0.0
        for s in range(0, N, 65536):
            diff = X[s:s + 65536].astype(np.float64) - np.asarray(C, np.float64)[lab[s:s + 65536]]
            tot += float((diff * diff).sum())
        starved = int((np.bincount(lab, minlength=K) < 0.05 * N / K).sum())
        return dict(train_mse=tot / N, starved=starved)

    kw = dict(B=B, alpha0=ALPHA0, seed=SEED, C0=C0, revive=False, tail='keep', init_mass=2.0 ** -16,
              reset_last=False, draws='faiss')
    res, times = {}, {}
    for name in ('lloyd25', 'L_norev', 'H_norev'):
        t0 = time.time()
        if name == 'lloyd25':
            C, _ = emeans_np.lloyd(X, C0, iters=25)
        else:
            C = emeans_np.emeans(X, K, T, assign_rule='nearest' if name == 'L_norev' else 'hartigan_kish', **kw)
        res[name] = score(C)
        times[name] = round(time.time() - t0, 1)
        log(f"  tier 2 {name:<8} train {res[name]['train_mse']:.6f}  starved {res[name]['starved']:>5}  ({times[name]} s)")
    claims = {
        'C1 L_norev starves >= 25 %': 100 * res['L_norev']['starved'] / K >= 25,
        'C2 H_norev starves < 0.1 %': 100 * res['H_norev']['starved'] / K < 0.1,
        'C3 H_norev train >= 0.6 % below lloyd25': 100 * (res['H_norev']['train_mse'] / res['lloyd25']['train_mse'] - 1) <= -0.6,
        'C4 L_norev train >= 2 % above lloyd25': 100 * (res['L_norev']['train_mse'] / res['lloyd25']['train_mse'] - 1) >= 2,
    }
    return dict(setting=dict(n=N, k=K, T=T, seed=SEED, B=B, alpha0=ALPHA0, start='default_rng(1).choice(250000, 4096)'),
                fingerprints=check, results=res, seconds=times, claims=claims,
                start_rows_head=[int(v) for v in start[:5]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    a = ap.parse_args()
    out = ROOT / a.store
    if out.exists():
        sys.exit(f"{out} exists (rule 4)")
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
    r = run()
    out.mkdir(parents=True)
    (out / 'result.json').write_text(json.dumps(r, indent=1))
    print(json.dumps(r['claims'], indent=1))
