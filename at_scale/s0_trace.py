"""Diagnostic for S0: follow NumpyEmeans (faiss 1.16.0) and the 'mirror' settings of emeans_np.py update by
update on the same data, starts, shuffles and donor draws, and report where their states part.

Not an experiment with a prediction: a tool to find differences between the two codes. Written on
21 Nov 2026 after a code test of s0_compare.py on seed 99 (outside the registered seeds 0-4) gave identical
losses without revival and losses 0.02-0.04 % apart with revival.

Run:  python at_scale/s0_trace.py [--seed 99] [OUT]
"""
import argparse
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument('out', nargs='?', default=None)
ap.add_argument('--seed', type=int, default=99)
ap.add_argument('--threads', type=int, default=4)
args = ap.parse_args()
if args.out is not None and os.path.exists(args.out):
    sys.exit(f"{args.out} exists and is not overwritten: give a new path")
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = str(args.threads)

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
from faiss.contrib.e_means import NumpyEmeans                                 # noqa: E402
from faiss.contrib.e_means import base as fbase                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import emeans_np as em                                                        # noqa: E402

faiss.omp_set_num_threads(args.threads)
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)


n, k, T, seed = 250_000, 4_096, 3, args.seed
X, _ = deep_data.load(n)
d = X.shape[1]
C0 = np.ascontiguousarray(X[np.random.RandomState(seed).permutation(n)[:k]])

# ---- the library, driven batch by batch exactly as its train() does
lib = NumpyEmeans(d, k, nepochs=T, batch_law='throughput', seed=seed, capture_assignments=False,
                  unused_threshold=0.1)
lib.begin(n, C0)
B, a0 = lib.recipe['batch_size'], lib.recipe['alpha0']
L_state, L_split = [], {}
choose = lib._choose_splits


def spy(rng):
    src, tgt = choose(rng)
    if src is not None:
        L_split[lib._step] = (np.array(src), np.array(tgt))
    return src, tgt


lib._choose_splits = spy
for epoch, rows in enumerate(lib.recipe['epoch_rows']):
    order = np.random.RandomState(fbase._epoch_seed(seed, epoch)).permutation(n)
    for begin in range(0, rows, B):
        lib.update(lib._accumulate(X, order[begin:min(begin + B, rows)]))
        L_state.append((lib._centroids.copy(), lib._usage.copy()))
    lib.end_epoch()
C_lib = np.array(lib.finalize())

# ---- the mirror
M_state, M_split = [], {}


def faiss_assign(x, c):
    return faiss.knn(x, c, 1)[1].ravel(), None


kw = dict(B=B, alpha0=a0, tail='keep', init_mass=fbase._INIT_USAGE, delta=fbase._SPLIT_EPSILON, reset_last=False,
          draws='faiss', assign_fn=faiss_assign,
          step_hook=lambda t, S, N: M_state.append(((S / N[:, None]).astype(np.float32), N.copy())),
          revive_hook=lambda t, dead, donors, C, N: M_split.__setitem__(t, (np.array(donors), np.array(dead))))
C_mir = em.emeans(X, k, T, seed=seed, C0=C0, **kw)

P(f"seed {seed}, n = {n:,}, k = {k:,}, T = {T}: B = {B:,}, alpha0 = {a0:.6f}, {len(L_state)} updates")
P("state after each update (and after its revival, if any); 'live' clusters only (mass above a thousandth of the mean)")
P(f"{'t':>3} {'max |c_lib - c_mir|':>20} {'clusters > 1e-5':>16} {'max rel |N diff|':>17} {'splits lib':>10} {'mir':>5} "
  f"{'same targets':>12} {'same donors':>11}")
for t, ((Cl, Nl), (Cm, Nm)) in enumerate(zip(L_state, M_state)):
    live = Nl > 1e-3 * Nl.mean()
    dc = np.abs(Cl - Cm).max(1)
    dn = np.abs(Nl - Nm) / np.maximum(Nl, 1e-30)
    sl, sm = L_split.get(t), M_split.get(t)
    st = '' if sl is None and sm is None else str(sl is not None and sm is not None and np.array_equal(np.sort(sl[1]), np.sort(sm[1])))
    sd = '' if sl is None and sm is None else str(sl is not None and sm is not None and np.array_equal(sl[0], sm[0]))
    P(f"{t:>3} {dc[live].max():>20.3e} {int((dc[live] > 1e-5).sum()):>16} {dn[live].max():>17.3e} "
      f"{'' if sl is None else len(sl[0]):>10} {'' if sm is None else len(sm[0]):>5} {st:>12} {sd:>11}")
dfin = np.abs(C_lib - C_mir).max(1)
P(f"final centroids: max |difference| {dfin.max():.3e}; clusters differing by more than 1e-5: {int((dfin > 1e-5).sum())} of {k}; "
  f"identical arrays: {bool(np.array_equal(C_lib, C_mir))}")

# ---- the first batch after the first revival: which points do the two codes assign differently?
t1 = min(L_split)
src, tgt = L_split[t1]
order0 = np.random.RandomState(fbase._epoch_seed(seed, 0)).permutation(n)
assert t1 + 1 < len(range(0, n, B)), "first revival at the end of an epoch: not handled"
xb = np.ascontiguousarray(X[order0[(t1 + 1) * B:(t1 + 2) * B]])
lab_l = faiss.knn(xb, np.ascontiguousarray(L_state[t1][0]), 1)[1].ravel()
lab_m = faiss.knn(xb, np.ascontiguousarray(M_state[t1][0]), 1)[1].ravel()
pair = -np.ones(k, dtype=np.int64); pair[src] = tgt; pair[tgt] = src
in_pair = pair[lab_l] >= 0
diff = lab_l != lab_m
P()
P(f"first revival at update {t1}: {len(src)} clusters split, same donors and targets in the two codes: "
  f"{np.array_equal(src, M_split[t1][0]) and np.array_equal(np.sort(tgt), np.sort(M_split[t1][1]))}; "
  f"centroids after it differ by at most {np.abs(L_state[t1][0] - M_state[t1][0]).max():.2e}")
P(f"next batch ({len(xb):,} points): {int(in_pair.sum()):,} points fall in a split pair; "
  f"{int(diff.sum())} points are assigned differently by the two codes, "
  f"{int((diff & (pair[lab_l] == lab_m)).sum())} of them between the two children of one split")
gap = None
if diff.any():
    Cl = L_state[t1][0].astype(np.float64); xs = xb[diff].astype(np.float64)
    da = ((xs - Cl[lab_l[diff]]) ** 2).sum(1); db = ((xs - Cl[lab_m[diff]]) ** 2).sum(1)
    P(f"for those points, |difference of the two squared distances| (float64, library centroids): "
      f"median {np.median(np.abs(da - db)):.2e}, max {np.abs(da - db).max():.2e}; squared distances are about {np.median(da):.2f}")
    allp = xb[in_pair].astype(np.float64)
    ga = np.abs(((allp - Cl[lab_l[in_pair]]) ** 2).sum(1) - ((allp - Cl[pair[lab_l[in_pair]]]) ** 2).sum(1))
    P(f"for all points of the split pairs, the same gap between the two children: median {np.median(ga):.2e}; "
      f"{100 * np.mean(ga < 1e-6):.2f} % of them below 1e-6, {100 * np.mean(ga < 1e-7):.2f} % below 1e-7")
if args.out is not None:
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, 'x').write('\n'.join(out) + '\n')
