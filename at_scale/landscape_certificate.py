"""A landscape certificate at scale: how deep, at most, are the minima in which each method ends? (23 Nov 2026)

Settings, predictions and decision rules written on 23 Nov 2026, afternoon, before the code test (Davide's brief of
that day); they may be refined before the registered run, never after. Toy validation first: probes/probe12 and 12b
(the certificate against the exact 1-D merge tree).

What is certified [derived; each lemma asserted numerically below]
------------------------------------------------------------------
F(C) is the training MSE of codebook C, in float64 by direct difference (as gpu_driver.mse64).
  L1  adding a centroid anywhere never raises F;
  L2  moving one centroid c_j along any path, the others fixed, keeps F <= F(C \\ c_j) = F(C) + delta_j, delta_j the
      sum over the rows of cluster j of (second nearest - nearest squared distance), over n;
  L3  if no row of a deleted cluster has another deleted centroid as its second nearest, deleting a set S costs
      exactly sum_{j in S} delta_j;
  L4  on the segment from C to its Lloyd update F <= Q_a <= F(C) (F <= Q_a; Q_a convex, minimised at the update).
A round that moves a set S of non-adjacent centroids to new positions and then runs Lloyd iterations joins its start
C_s to its end C_{s+1} inside {F <= F(C_s) + sum_S delta}. Chaining from C_0, with b = max over rounds of
(F(C_s) + sum delta) - F(C_0) and d = F(C_0) - F(C_final): C_0 and C_final lie in one connected component of
{F <= F(C_0) + b}. So every local minimum of that component with value above F(C_final) has an H0 bar that dies at or
below F(C_0) + b: its persistence is at most b + d, and at most b if C_0 is itself a minimum. These are upper bounds on
barriers and lower bounds on reachable depth; delete-insert paths are not optimal (in 1-D the true persistence was a
median 0.105 of the bound, probe 5).
Added here [derived]: b_seq, the same chain with the moves of each round made one at a time in acceptance order.
The level of move i is the exact loss of the configuration without the moving centroid: by L3, from the nearest and
second nearest of C_s and the distances to the centroids inserted before it. b_seq <= b; both are reported, and the
decision rules below do not use either.

Codebooks (DEEP* 1M, n = 10^6, k = 16,384, d = 96; seeds 1-5, the starts of S-H on the laptop for every arm)
  lloyd25, L_rev (e-means in our code path), H_norev (the weighted rule), Hartigan25
                                  centroids/2026-11-22_sh_decompose/<arm>_seed<s>.npy
  L_norev (nearest centroid, no revival; trained on the A100 from the laptop's starts)
                                  centroids/2026-11-23_dgx_d1/L_norev_seed<s>_full.npy
  pisces, hmeans                  centroids/2026-11-22_baselines_cpu/<method>_seed<s>.npy (h-means' own warm start
                                  replaces the start)
Each is loaded and its train MSE compared with the stored one (stop if they differ by more than 1e-5 relative: wrong
file). Two versions of each: 'raw' (the stored codebook) and 'lloyd20' (gpu_driver.lloyd, 20 iterations, as the
"+20" of the earlier steps; compared with the stored +20 train MSE where there is one, reported).
Primary version for the predictions and the decision rule: lloyd20, which is close to a Lloyd fixed point, so that the
persistence statements apply to C_0 itself. The raw version is reported with the same criteria; its depth includes
the Lloyd descent the raw codebook has not done (the control d_L below measures it).

Measurements, for every codebook and version
  a. Exact assignment (exact2): float32 top-4 candidates (the expanded form, as gpu_driver.assign2), then the squared
     distances to the four candidates by direct difference in float64, re-ranked: nearest and second nearest. Rows
     whose float32 gap between the 2nd and 4th candidate is below 1e-4 are counted (where the re-rank could miss the
     true second nearest). delta_j for every j; the split gain and the two children of every cluster as in
     gpu_driver.audit (top eigenpair of the cluster's covariance, children c_j +- sqrt(2 lam / pi) u, 10 Lloyd
     iterations of the two children on the cluster's rows, gain = SSE_j - SSE of the children, 0 below two rows; float32
     distances as there, sums in float64).
  b. Q1, the first certified move. j in ascending delta_j; donor = the cluster of largest split gain that is not j and
     not adjacent to j (adjacent: a row of one has the other as its second nearest); c_j moves to the donor's child
     whose insertion, donor kept, lowers the loss of the donor's rows most; exact loss. The first j for which it is
     below F(C_0) gives P_ub = delta_j (at most 50 tries). Reported: P_ub / F(C_0), the size of the deleted cluster,
     its rank among the cluster sizes. L2 asserted along the straight path of the move (17 points, by the exact
     incremental formula) and by a full exact assignment at its midpoint.
  c. Q2, the certified chain. Thresholds theta = 1e-7, 1e-6, 1e-5, 1e-4, 1e-3 times F(C_0), in this order, the chain
     continuing from where the previous threshold left it. At each theta, rounds until no pair is accepted or five
     rounds have run:
       - candidates t with delta_t <= theta F(C_0), ascending delta; donors g by descending split gain; a pair (t, g)
         accepted while gain_g > delta_t;
       - blocking: the audit's (PISCES's swap_audit: donor and target blocked, and the second nearest of every row of
         the target), plus two conditions that make L3 hold, which the audit's blocking alone does not ensure: no row
         of t has an already deleted centroid as its second nearest, and t and g are not adjacent (else the next
         donor is tried);
       - each accepted c_t moves to one child of its donor (the child chosen as in Q1); then two Lloyd iterations on
         the exact assignment (sums by gpu_driver.stats; empty clusters keep their centroid); exact loss;
       - asserted: L3 (exact loss of C_s \\ S = F(C_s) + sum delta), L1-L2 (loss after the moves <= F(C_s) + sum
         delta; it equals the incremental value), b_seq <= b, L4 (no Lloyd iteration raises the exact loss; at the
         midpoint of the first Lloyd segment of each round the loss is at most the loss at its start); all within
         TOL = 1e-9 F(C_0);
       - a round whose end is not below its start is undone and retried with the first half of its pairs.
     Recorded per round: theta, pairs, sum delta, every loss, the sequential level, time. Per codebook: the curve
     (b, b_seq, d) after each theta, all over F(C_0); train MSE (gpu_driver.score_sets) and test MSE on the paper's
     5,000 and on the auxiliary 100,000 rows at the start and at the end of the chain; the final codebook saved.
  d. Control for the depth (rule 2): d_L, the decrease of F under plain Lloyd from C_0 (gpu_driver.lloyd) with as many
     iterations as the chain's accepted rounds ran (two per round), exact loss at the end. d - d_L is what the moves
     add.
  e. Numerical resolution, once, on the first codebook of the run (lloyd25 seed 1, version lloyd20): exact2 twice
     (repeatability); exact2 against gpu_driver's float32 nearest centroid + mse64; exact2 against a full float64
     assignment of every row (rows with a different nearest or second nearest, |dF| / F, max |d delta_j| / F); one
     gpu_driver.lloyd iteration twice (repeatability of a Lloyd step on the GPU).

Predictions (from the chat; refined before the code test only by naming the version they apply to: lloyd20, and the
raw version reported against the same numbers) and own additions
  T1  P_ub / F < 1e-5 for lloyd25 and for L_norev in every seed: both end on a plateau, since they keep clusters of a
      few rows whose deletion costs almost nothing.
  T2  The median P_ub of H_norev and of Hartigan25 is at least three times that of lloyd25: they leave no starved
      cluster.
  T3  The certified depth d at the largest threshold orders the methods as the audit's r_P does (4,928; 468; 268;
      100; 47): L_norev > lloyd25 > L_rev > H_norev > Hartigan25 in medians; pisces at or below H_norev.
  T4  For L_norev, d at the largest threshold is at least 1.5 % of F(C_0): starvation leaves the run on a plateau from
      which delete-insert moves recover most of the deficit.
  T5  (own) The moves, not the Lloyd iterations, carry the depth where it is large: for L_norev, d - d_L >= d / 2.
  T6  (own) Resolution: exact2 and the full float64 assignment give the same F to 1e-12 relative and the same delta_j
      to 1e-12 F; so TOL = 1e-9 F is far above the rounding and far below one row's deletion (about 1e-7 F).
  T7  (own) Q1's deleted cluster is among the 1 % smallest clusters for every arm and seed (probe 5: the cheapest
      profitable deletion was the lightest cluster in 94 % of the 1-D cases).
Decision rule on the bridge (lloyd20 version; the raw version reported with the same rule)
  Informative: at one threshold or more, the depths d of at least two of lloyd25, L_rev and H_norev have
  non-overlapping ranges over the seeds.
  Trivial: P_ub below 1e-5 F for every arm and no such separation.
  Kill: the toy validation (probe 12, 12b) fails; then nothing here is run.
What this cannot show: these are upper bounds on persistence and merge levels and lower bounds on depth, on the
training loss, for one data set, k and n; the optimal paths may be far cheaper (probe 5).

Order of the registered run: version lloyd20 of lloyd25, L_rev, H_norev, L_norev, Hartigan25, pisces (seeds 1-5 each),
then the raw versions in the same order, then hmeans (both versions) if there is time; resumable (--resume).

Code test: seed 99 at the reduced configuration (n = 250,000, k = 4,096), on stored codebooks: lloyd25, L_rev,
L_norev, H_norev from centroids/2026-11-23_dgx_codetest/ (A100, its own starts) and pisces, hmeans from
centroids/2026-11-22_bl_codetest_seed99/; Hartigan25 has no stored reduced codebook and is left out of the code test.

Seen before the registered run (23 Nov, 15:47-16:04)
---------------------------------------------------
- Code test 1 (results/2026-11-23_lcert_codetest_seed99/, git adf4f39): 12 codebooks (6 arms x 2 versions), every
  assertion passed, 7.6 min. Resolution there: exact2 identical on repetition and identical to the full float64
  assignment (0 rows differ, dF = 0, max |d delta| 1e-19 F). Q1's deleted cluster had 1-92 rows and was among the 1 %
  smallest for L_norev only (T7, written before, is kept as it is).
- After it, one change: the sequential levels are computed for all the moves of a round at once (float64 products
  with the round's children, chunk by chunk, and a running minimum over the move order) instead of one move at a
  time, which took 28.6 ms per move at the paper's scale. Same quantities, still checked against the full exact
  assignment of the moved codebook.
- Code test 2 (results/2026-11-23_lcert_codetest2_seed99/, git dbec3d4): the same pairs in every round as code test
  1, sequential levels equal to 7e-12 F, d equal to 1e-9 relative (Lloyd's float32 sums on the GPU are not
  repeatable bit for bit); 6.9 min.
- Timing of the parts at the paper's scale on lloyd25 seed 1 (nothing saved): exact2 3.7 s, analysis (split gains)
  17.6 s, one gpu_driver.lloyd iteration 2.8 s, peak GPU memory 2.5 GiB. Estimate: about 40 s per round, about 11 min
  per codebook, about 11 h for the 60 codebooks of the six main arms and about 13 h with hmeans, on the laptop GPU
  (Davide's answer of 23 Nov: no A100 for this step).
- Nothing else changed after the code tests; no setting, prediction or decision rule.

Output: results/<date>_landscape_certificate/ (meta.json, runs.jsonl one line per codebook and version,
resolution.json) and centroids/<same name>/ (the lloyd20 codebooks and the chain's end codebooks, float32).
Refuses to overwrite; --resume continues.
Run:  python at_scale/landscape_certificate.py [--resume]
      python at_scale/landscape_certificate.py --profile reduced --out results/<date>_lcert_codetest_seed99  (code test)
Analysis: at_scale/landscape_certificate_analyse.py
"""
import argparse
import datetime
import glob
import json
import math
import os
import platform
import subprocess
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', default='paper', choices=['paper', 'reduced'])
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--arms', nargs='*', default=None)
ap.add_argument('--versions', nargs='*', default=None)
ap.add_argument('--seeds', type=int, nargs='*', default=None)
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '4'

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
THETAS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]
ROUNDS = 5
TOL_REL = 1e-9
Q1_TRIES = 50
KCAND = 4
GAP_WARN = 1e-4

if args.profile == 'paper':
    N, K = 1_000_000, 16_384
    SEEDS = [1, 2, 3, 4, 5]
    SRC = {
        'lloyd25': ('centroids/2026-11-22_sh_decompose/lloyd25_seed{s}.npy', 'sh'),
        'L_rev': ('centroids/2026-11-22_sh_decompose/L_rev_seed{s}.npy', 'sh'),
        'H_norev': ('centroids/2026-11-22_sh_decompose/H_norev_seed{s}.npy', 'sh'),
        'L_norev': ('centroids/2026-11-23_dgx_d1/L_norev_seed{s}_full.npy', 'd1'),
        'Hartigan25': ('centroids/2026-11-22_sh_decompose/Hartigan25_seed{s}.npy', 'sh'),
        'pisces': ('centroids/2026-11-22_baselines_cpu/pisces_seed{s}.npy', 'bl'),
        'hmeans': ('centroids/2026-11-22_baselines_cpu/hmeans_seed{s}.npy', 'bl'),
    }
    REC = {'sh': ['results/2026-11-22_sh_decompose/runs.jsonl'], 'd1': sorted(glob.glob(os.path.join(ROOT, 'results/2026-11-23_dgx_d1/runs.part*.jsonl'))),
           'bl': ['results/2026-11-22_baselines_cpu/runs.jsonl']}
else:
    N, K = 250_000, 4_096
    SEEDS = [99]
    SRC = {
        'lloyd25': ('centroids/2026-11-23_dgx_codetest/lloyd25_seed{s}_full.npy', 'ct'),
        'L_rev': ('centroids/2026-11-23_dgx_codetest/L_rev_seed{s}_full.npy', 'ct'),
        'H_norev': ('centroids/2026-11-23_dgx_codetest/H_norev_seed{s}_full.npy', 'ct'),
        'L_norev': ('centroids/2026-11-23_dgx_codetest/L_norev_seed{s}_full.npy', 'ct'),
        'pisces': ('centroids/2026-11-22_bl_codetest_seed99/pisces_seed{s}.npy', 'blct'),
        'hmeans': ('centroids/2026-11-22_bl_codetest_seed99/hmeans_seed{s}.npy', 'blct'),
    }
    REC = {'ct': ['results/2026-11-23_dgx_codetest/runs.jsonl'], 'blct': ['results/2026-11-22_bl_codetest_seed99/runs.jsonl']}
MAIN_ARMS = [a for a in ['lloyd25', 'L_rev', 'H_norev', 'L_norev', 'Hartigan25', 'pisces'] if a in SRC]


def stored_record(arm, seed):
    """The stored record of the run that produced the codebook (train MSE, and +20 where there is one)."""
    src = SRC[arm][1]
    for p in REC[src]:
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        for line in open(p):
            r = json.loads(line)
            name = r.get('variant') or r.get('method')
            if name == arm and r['seed'] == seed and r.get('measure', 'full') == 'full':
                return r
    raise KeyError((arm, seed))


# ------------------------------------------------------------------------------------------------ exact assignment
@torch.no_grad()
def exact2(x, c, chunk=4096):
    """Nearest and second nearest of every row: float32 top-4 candidates, then float64 squared distances by direct
    difference, re-ranked. Returns l1, d1, l2, d2 (float64), the rows re-ranked, and the rows whose float32 gap between
    the 2nd and the 4th candidate is below GAP_WARN."""
    cn = (c * c).sum(1)
    c64 = c.double()
    n = x.shape[0]
    kk = min(KCAND, c.shape[0])
    l1 = torch.empty(n, dtype=torch.int64, device=x.device); l2 = torch.empty_like(l1)
    d1 = torch.empty(n, dtype=torch.float64, device=x.device); d2 = torch.empty_like(d1)
    rer = torch.zeros((), dtype=torch.int64, device=x.device); low = torch.zeros_like(rer)
    for s in range(0, n, chunk):
        xs = x[s:s + chunk]
        p = torch.addmm(cn[None, :], xs, c.t(), beta=1, alpha=-2)
        v, i = p.topk(kk, dim=1, largest=False)
        diff = xs.double()[:, None, :] - c64[i]
        dd = (diff * diff).sum(2)
        o = torch.sort(dd, dim=1, stable=True).indices
        ii = i.gather(1, o); ddo = dd.gather(1, o)
        l1[s:s + chunk], l2[s:s + chunk] = ii[:, 0], ii[:, 1]
        d1[s:s + chunk], d2[s:s + chunk] = ddo[:, 0], ddo[:, 1]
        rer += ((o[:, 0] != 0) | (o[:, 1] != 1)).sum()
        low += ((v[:, kk - 1] - v[:, 1]) < GAP_WARN).sum()
    return dict(l1=l1, d1=d1, l2=l2, d2=d2, F=float(d1.sum()) / n, reranked=int(rer), low_gap=int(low))


@torch.no_grad()
def full64(x, c, chunk=2048):
    """Nearest and second nearest by a float64 assignment of every row (the resolution check)."""
    c64 = c.double(); cn = (c64 * c64).sum(1)
    n = x.shape[0]
    l1 = torch.empty(n, dtype=torch.int64, device=x.device); l2 = torch.empty_like(l1)
    d1 = torch.empty(n, dtype=torch.float64, device=x.device); d2 = torch.empty_like(d1)
    for s in range(0, n, chunk):
        xs = x[s:s + chunk].double()
        p = torch.addmm(cn[None, :], xs, c64.t(), beta=1, alpha=-2)
        _, i = p.topk(3, dim=1, largest=False)
        diff = xs[:, None, :] - c64[i]
        dd = (diff * diff).sum(2)
        o = torch.sort(dd, dim=1, stable=True).indices
        ii = i.gather(1, o); ddo = dd.gather(1, o)
        l1[s:s + chunk], l2[s:s + chunk] = ii[:, 0], ii[:, 1]
        d1[s:s + chunk], d2[s:s + chunk] = ddo[:, 0], ddo[:, 1]
    return dict(l1=l1, d1=d1, l2=l2, d2=d2, F=float(d1.sum()) / n)


def deltas(A, k, n):
    return (torch.zeros(k, dtype=torch.float64, device=A['l1'].device).index_add_(0, A['l1'], A['d2'] - A['d1']) / n)


# ------------------------------------------------------------------------------------------------ split gains (audit)
@torch.no_grad()
def split_children(x, c, l1, lloyd_iters=10, eig_batch=1024, cov_chunk=8192):
    """The split gain and the two children of every cluster, as in gpu_driver.audit (same computation), plus for each
    child the reduction of the donor's rows' loss when the child is inserted and the donor kept. Gains over n."""
    n, d = x.shape
    k = c.shape[0]
    dev = x.device
    cnt = torch.bincount(l1, minlength=k)
    sums = torch.zeros((k, d), dtype=torch.float64, device=dev).index_add_(0, l1, x.double())
    mu = (sums / cnt.clamp_min(1)[:, None].double()).float()
    cov = torch.zeros((k, d * d), dtype=torch.float32, device=dev)
    for s in range(0, n, cov_chunk):
        xc = x[s:s + cov_chunk] - mu[l1[s:s + cov_chunk]]
        cov.index_add_(0, l1[s:s + cov_chunk], torch.einsum('ni,nj->nij', xc, xc).reshape(-1, d * d))
    cov = cov.view(k, d, d) / cnt.clamp_min(1)[:, None, None].float()
    lam1 = torch.zeros(k, dtype=torch.float32, device=dev)
    u1 = torch.zeros((k, d), dtype=torch.float32, device=dev)
    for s in range(0, k, eig_batch):
        ev, evec = torch.linalg.eigh(cov[s:s + eig_batch].double())
        lam1[s:s + eig_batch] = ev[:, -1].float()
        u1[s:s + eig_batch] = evec[:, :, -1].float()
    del cov
    off = torch.sqrt(2 * lam1.clamp_min(0) / math.pi)[:, None] * u1
    cp, cm = c + off, c - off
    d0 = torch.empty(n, dtype=torch.float32, device=dev)
    for s in range(0, n, 65536):
        d0[s:s + 65536] = ((x[s:s + 65536] - c[l1[s:s + 65536]]) ** 2).sum(1)
    for it in range(lloyd_iters + 1):
        side = torch.empty(n, dtype=torch.bool, device=dev)
        dmin = torch.empty(n, dtype=torch.float32, device=dev)
        dpl = torch.empty(n, dtype=torch.float32, device=dev); dml = torch.empty(n, dtype=torch.float32, device=dev)
        for s in range(0, n, 65536):
            xs, ls = x[s:s + 65536], l1[s:s + 65536]
            dp = ((xs - cp[ls]) ** 2).sum(1); dm = ((xs - cm[ls]) ** 2).sum(1)
            side[s:s + 65536] = dp < dm
            dmin[s:s + 65536] = torch.minimum(dp, dm)
            dpl[s:s + 65536], dml[s:s + 65536] = dp, dm
        if it == lloyd_iters:
            break
        grp = l1 * 2 + side.long()
        gs = torch.zeros((2 * k, d), dtype=torch.float64, device=dev).index_add_(0, grp, x.double())
        gc = torch.bincount(grp, minlength=2 * k).double()
        newc = (gs / gc.clamp_min(1)[:, None]).float().view(k, 2, d)
        has = (gc > 0).view(k, 2)
        cp = torch.where(has[:, 1:2], newc[:, 1], cp)
        cm = torch.where(has[:, 0:1], newc[:, 0], cm)
    z = torch.zeros(k, dtype=torch.float64, device=dev)
    sse_j = z.clone().index_add_(0, l1, d0.double())
    sse2_j = z.clone().index_add_(0, l1, dmin.double())
    gain = torch.where(cnt >= 2, sse_j - sse2_j, torch.zeros_like(sse_j)) / n
    rp = z.clone().index_add_(0, l1, (d0 - dpl).clamp_min(0).double())
    rm = z.clone().index_add_(0, l1, (d0 - dml).clamp_min(0).double())
    child = torch.where((rp >= rm)[:, None], cp, cm)
    return gain.cpu().numpy(), child, cnt.cpu().numpy()


class Rows:
    """Rows of every cluster and the second nearest of those rows, on the CPU."""
    def __init__(self, A, k):
        self.l1 = A['l1'].cpu().numpy(); self.l2 = A['l2'].cpu().numpy()
        self.order = np.argsort(self.l1, kind='stable')
        self.bounds = np.concatenate([[0], np.cumsum(np.bincount(self.l1, minlength=k))])
        self._sec = {}

    def rows(self, j):
        return self.order[self.bounds[j]:self.bounds[j + 1]]

    def sec(self, j):
        if j not in self._sec:
            self._sec[j] = np.unique(self.l2[self.rows(j)])
        return self._sec[j]

    def adjacent(self, j, g):
        return bool((self.sec(j) == g).any() or (self.sec(g) == j).any())


def analyse(x, C, A):
    k, n = C.shape[0], x.shape[0]
    t0 = time.perf_counter()
    delta = deltas(A, k, n).cpu().numpy()
    gain, child, cnt = split_children(x, C, A['l1'])
    torch.cuda.synchronize()
    return dict(delta=delta, gain=gain, child=child, cnt=cnt, rows=Rows(A, k), seconds=time.perf_counter() - t0)


def pick_pairs(R, theta_abs):
    delta, gain, rows = R['delta'], R['gain'], R['rows']
    k = len(delta)
    cand = np.nonzero(delta <= theta_abs)[0]
    cand = cand[np.argsort(delta[cand], kind='stable')]
    blocked = np.zeros(k, bool); inS = np.zeros(k, bool)
    pairs = []; ci = 0
    for g in np.argsort(-gain, kind='stable').tolist():
        if blocked[g] or gain[g] <= 0:
            continue
        while ci < len(cand):
            t = int(cand[ci])
            if blocked[t] or t == g or inS[rows.sec(t)].any():
                ci += 1
                continue
            break
        if ci >= len(cand) or gain[g] <= delta[cand[ci]]:
            break
        t = int(cand[ci])
        if rows.adjacent(t, g):
            continue
        ci += 1
        pairs.append((t, g)); inS[t] = True
        blocked[t] = blocked[g] = True
        blocked[rows.sec(t)] = True
    return pairs


@torch.no_grad()
def dist64(x, q, chunk=131072):
    out = torch.empty(x.shape[0], dtype=torch.float64, device=x.device)
    q64 = q.double()
    for s in range(0, x.shape[0], chunk):
        df = x[s:s + chunk].double() - q64[None, :]
        out[s:s + chunk] = (df * df).sum(1)
    return out


@torch.no_grad()
def sequential_moves(x, A, R, pairs, C, chunk=2048):
    """Moves the pairs one at a time, in acceptance order; returns the moved codebook, the level of every move (exact
    loss of the configuration without the moving centroid, the earlier moves done) and the exact loss after all moves,
    all by L3. Batched over the moves: for a row x and move i, the loss is min(base_i(x), min_{m < i} |x - q_m|^2),
    base_i(x) = second nearest distance if the row's cluster is among t_1..t_i, else nearest; the distances to the
    inserted children in float64 (expanded form, rounding about 1e-16 per row)."""
    n, k = x.shape[0], C.shape[0]
    dev = x.device
    P_ = len(pairs)
    pos = torch.full((k,), P_, dtype=torch.int64, device=dev)
    pos[torch.tensor([t for t, _ in pairs], device=dev)] = torch.arange(P_, device=dev)
    Q = torch.stack([R['child'][g] for _, g in pairs]).double()
    qn = (Q * Q).sum(1)
    steps = torch.arange(P_, device=dev)[None, :]
    lev = torch.zeros(P_, dtype=torch.float64, device=dev)
    fin = torch.zeros((), dtype=torch.float64, device=dev)
    inf = torch.full((1,), float('inf'), dtype=torch.float64, device=dev)
    for s in range(0, n, chunk):
        xs = x[s:s + chunk].double()
        D = torch.addmm(qn[None, :], xs, Q.t(), beta=1, alpha=-2).add_((xs * xs).sum(1)[:, None]).clamp_min_(0)
        Qc = torch.cummin(D, dim=1).values
        Qprev = torch.cat([inf.expand(xs.shape[0], 1), Qc[:, :-1]], 1)
        rp = pos[A['l1'][s:s + chunk]][:, None]
        d1, d2 = A['d1'][s:s + chunk][:, None], A['d2'][s:s + chunk][:, None]
        base = torch.where(steps >= rp, d2, d1)
        lev += torch.minimum(base, Qprev).sum(0)
        fin += torch.minimum(torch.where(rp < P_, d2, d1)[:, 0], Qc[:, -1]).sum()
    Cn = C.clone()
    for (t, g) in pairs:
        Cn[t] = R['child'][g]
    return Cn, (lev / n).tolist(), float(fin) / n


@torch.no_grad()
def lloyd_exact(x, C, l1):
    k = C.shape[0]
    buf = gd.stats(x, l1, k)
    cnt = buf[:, -1]
    return torch.where((cnt > 0)[:, None], buf[:, :-1] / cnt.clamp_min(1)[:, None], C)


def try_round(x, C, A, R, pairs, tol, check_mid=True):
    t0 = time.perf_counter()
    k = C.shape[0]
    S = [t for t, _ in pairs]
    sum_delta = float(R['delta'][S].sum())
    Fs = A['F']
    keep = torch.from_numpy(np.setdiff1d(np.arange(k), S)).to(x.device)
    F_del = exact2(x, C[keep])['F']
    assert abs(F_del - (Fs + sum_delta)) <= tol, f'L3 violated: F(C \\ S) = {F_del!r}, F + sum delta = {Fs + sum_delta!r}'
    Cn, levels, F_incr = sequential_moves(x, A, R, pairs, C)
    Am = exact2(x, Cn)
    assert abs(Am['F'] - F_incr) <= tol, f'incremental loss {F_incr!r} != exact {Am["F"]!r}'
    assert Am['F'] <= Fs + sum_delta + tol, 'L1-L2 violated'
    assert max(levels) <= Fs + sum_delta + tol, 'b_seq above b'
    Fl = [Am['F']]; Fmid = None; Acur = Am; Ccur = Cn
    for it in range(2):
        Cl = lloyd_exact(x, Ccur, Acur['l1'])
        if it == 0 and check_mid:
            Fmid = exact2(x, 0.5 * (Ccur + Cl))['F']
            assert Fmid <= Fl[-1] + tol, f'L4 violated at the midpoint: {Fmid!r} > {Fl[-1]!r}'
        Acur = exact2(x, Cl)
        assert Acur['F'] <= Fl[-1] + tol, f'L4 violated: {Acur["F"]!r} > {Fl[-1]!r}'
        Fl.append(Acur['F']); Ccur = Cl
    info = dict(pairs=len(pairs), sum_delta=sum_delta, F_start=Fs, F_del=F_del, F_moved=Am['F'], F_moved_incr=F_incr,
                level_sum=Fs + sum_delta, level_seq=max(levels), F_mid=Fmid, F_lloyd=Fl, F_end=Fl[-1],
                deleted_sizes_q=[int(np.quantile(R['cnt'][S], z)) for z in (0, 0.5, 1)],
                seconds=round(time.perf_counter() - t0, 2))
    return Ccur, Acur, info


def q1(x, C, A, R, tol):
    """The first certified move (see the docstring, b)."""
    n = x.shape[0]
    F0 = A['F']
    delta, gain, rows = R['delta'], R['gain'], R['rows']
    donors = np.argsort(-gain, kind='stable')
    tried = []
    for j in np.argsort(delta, kind='stable')[:Q1_TRIES].tolist():
        g = next((int(g) for g in donors[:200].tolist() if g != j and gain[g] > 0 and not rows.adjacent(j, g)), None)
        if g is None:
            continue
        q = R['child'][g]
        Cn = C.clone(); Cn[j] = q
        Fm = exact2(x, Cn)['F']
        assert Fm <= F0 + delta[j] + tol, 'L1-L2 violated in Q1'
        tried.append(dict(j=j, donor=g, delta=float(delta[j]), F_after=Fm))
        if Fm < F0:
            # L2 along the straight path: incremental exact formula at 17 points, and a full assignment at the midpoint
            rj = torch.from_numpy(rows.rows(j)).to(x.device)
            base = A['d1'].clone(); base[rj] = A['d2'][rj]
            top = -np.inf
            for s in np.linspace(0, 1, 17):
                z = (1 - s) * C[j] + s * q
                top = max(top, float(torch.minimum(base, dist64(x, z)).sum()) / n)
            Cm = C.clone(); Cm[j] = 0.5 * (C[j] + q)
            Fmid = exact2(x, Cm)['F']
            assert top <= F0 + delta[j] + tol and Fmid <= F0 + delta[j] + tol, 'L2 violated on the path'
            sizes = R['cnt']
            return dict(P_ub=float(delta[j]), P_ub_rel=float(delta[j] / F0), j=j, donor=g, size=int(sizes[j]),
                        size_rank=int((sizes < sizes[j]).sum()), size_quantile=float((sizes < sizes[j]).mean()),
                        F_after=Fm, gain_donor=float(gain[g]), path_max=top, F_mid=Fmid, tries=len(tried))
    return dict(P_ub=None, tries=len(tried), tried=tried[:5])


def chain(x, C0, A0, tol, log):
    F0 = A0['F']
    C, A, R = C0.clone(), A0, None
    rounds, curve = [], []
    top_sum = top_seq = F0
    lloyd_iters = 0
    t_an = 0.0
    for th in THETAS:
        for r in range(ROUNDS):
            if R is None:
                R = analyse(x, C, A); t_an += R['seconds']
            if not (R['delta'] <= th * F0).any():
                break
            pairs = pick_pairs(R, th * F0)
            accepted = False
            while pairs:
                Cn, An, info = try_round(x, C, A, R, pairs, tol)
                info.update(theta=th, round=r, analysis_seconds=round(R['seconds'], 2))
                if info['F_end'] < info['F_start']:
                    C, A, R = Cn, An, None
                    top_sum = max(top_sum, info['level_sum']); top_seq = max(top_seq, info['level_seq'])
                    lloyd_iters += 2
                    rounds.append(info); accepted = True
                    log(f"    theta {th:.0e} round {r}: {info['pairs']} pairs, sum delta / F0 {info['sum_delta'] / F0:.3e}, "
                        f"F {info['F_start']:.6f} -> {info['F_end']:.6f} ({info['seconds']:.0f} s + analysis {info['analysis_seconds']:.0f} s)")
                    break
                info['undone'] = True
                rounds.append(info)
                log(f"    theta {th:.0e} round {r}: {info['pairs']} pairs undone (F_end {info['F_end']:.6f} >= {info['F_start']:.6f})")
                pairs = pairs[:len(pairs) // 2]
            if not accepted:
                break
        curve.append(dict(theta=th, b=(top_sum - F0) / F0, b_seq=(top_seq - F0) / F0, d=(F0 - A['F']) / F0,
                          accepted_rounds=sum(1 for q in rounds if not q.get('undone'))))
    return C, A, rounds, curve, lloyd_iters, t_an


def resolution(x, xn, C):
    t0 = time.perf_counter()
    k, n = C.shape[0], x.shape[0]
    A1, A2 = exact2(x, C), exact2(x, C)
    same = bool(torch.equal(A1['l1'], A2['l1']) and torch.equal(A1['l2'], A2['l2']) and torch.equal(A1['d1'], A2['d1']))
    lab, _ = gd.assign(x, C, xn)
    F32 = gd.mse64(x, C, lab)
    B = full64(x, C)
    dA, dB = deltas(A1, k, n), deltas(B, k, n)
    C1, C1b = gd.lloyd(x, xn, C, 1), gd.lloyd(x, xn, C, 1)
    out = dict(F_exact2=A1['F'], exact2_repeat_identical=same, exact2_reranked_rows=A1['reranked'],
               exact2_low_gap_rows=A1['low_gap'], F_float32_assign=F32, rel_F32_minus_exact2=(F32 - A1['F']) / A1['F'],
               rows_float32_nearest_differs=int((lab != A1['l1']).sum()),
               F_full64=B['F'], rel_full64_minus_exact2=(B['F'] - A1['F']) / A1['F'],
               rows_l1_differs_full64=int((B['l1'] != A1['l1']).sum()), rows_l2_differs_full64=int((B['l2'] != A1['l2']).sum()),
               max_abs_delta_diff_over_F=float((dA - dB).abs().max()) / A1['F'],
               lloyd_step_repeat_max_abs_diff=float((C1 - C1b).abs().max()),
               lloyd_step_repeat_rel_F_diff=(exact2(x, C1)['F'] - exact2(x, C1b)['F']) / A1['F'],
               one_row_delta_median_over_F=float(np.median((A1['d2'] - A1['d1']).cpu().numpy())) / n / A1['F'],
               seconds=round(time.perf_counter() - t0, 1))
    return out


def main():
    arms = args.arms or (MAIN_ARMS + (['hmeans'] if 'hmeans' in SRC else []))
    versions = args.versions or ['lloyd20', 'raw']
    seeds = args.seeds or SEEDS
    jobs = [(v, a, s) for v in versions for a in arms if a != 'hmeans' for s in seeds]
    jobs += [(v, 'hmeans', s) for v in versions for s in seeds if 'hmeans' in arms]
    name = f"{datetime.date.today().isoformat()}_landscape_certificate"
    out = args.out or os.path.join(ROOT, 'results', name)
    out = out if os.path.isabs(out) else os.path.join(ROOT, out)
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(os.path.normpath(out)))
    runs_path, meta_path, res_path = (os.path.join(out, f) for f in ('runs.jsonl', 'meta.json', 'resolution.json'))
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f'{out} exists: stored results are not overwritten (use --resume)')
        if os.path.exists(runs_path):
            done = {(r['version'], r['arm'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True); os.makedirs(cdir, exist_ok=True)
    logf = open(os.path.join(out, 'log.txt'), 'a')

    def log(s):
        print(s, flush=True); logf.write(s + '\n'); logf.flush()
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load(N, verify=False)
    Xaux = deep_data.load_aux()
    dev = torch.device('cuda')
    x = torch.from_numpy(X.copy()).to(dev); xn = (x * x).sum(1)
    sets = {}
    for nm, arr in (('paper', Xte), ('aux', Xaux)):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev); sets[nm] = (t, (t * t).sum(1))
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/landscape_certificate.py', profile=args.profile, n=N, k=K, seeds=seeds, arms=arms,
                versions=versions, sources={a: SRC[a][0] for a in arms}, thetas=THETAS, rounds=ROUNDS, tol_rel=TOL_REL,
                q1_tries=Q1_TRIES, kcand=KCAND, started=datetime.datetime.now().isoformat(timespec='seconds'),
                host=platform.node(), gpu=f'{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB',
                versions_sw=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=check, aux_sha256=deep_data.AUX_SHA256),
                centroids_folder=os.path.relpath(cdir, ROOT))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    log(f"start {meta['started']}; {len(jobs)} jobs, {len(done)} done; git {meta['git_commit']} dirty {meta['git_dirty']}")
    for version, arm, seed in jobs:
        if (version, arm, seed) in done:
            continue
        t0 = time.perf_counter()
        path = os.path.join(ROOT, SRC[arm][0].format(s=seed))
        C = torch.from_numpy(np.load(path)).to(dev)
        assert C.shape == (K, 96) and C.dtype == torch.float32 and bool(torch.isfinite(C).all())
        rec = stored_record(arm, seed)
        sc_raw = gd.score_sets(x, xn, sets, C)
        rel = (sc_raw['train_mse'] - rec['train_mse']) / rec['train_mse']
        assert abs(rel) < 1e-5, f'{path}: train MSE {sc_raw["train_mse"]} against stored {rec["train_mse"]}: wrong file?'
        fp = dict(stored_train=rec['train_mse'], rel_diff=rel)
        if version == 'lloyd20':
            C = gd.lloyd(x, xn, C, 20)
            sc0 = gd.score_sets(x, xn, sets, C)
            if 'after20' in rec:
                fp.update(stored_train_after20=rec['after20']['train_mse'],
                          rel_diff_after20=(sc0['train_mse'] - rec['after20']['train_mse']) / rec['after20']['train_mse'])
            cpath = os.path.join(cdir, f'{arm}_seed{seed}_lloyd20.npy')
            if os.path.exists(cpath):
                sys.exit(f'{cpath} exists and is not overwritten')
            np.save(cpath, C.cpu().numpy().astype(np.float32))
        else:
            sc0 = sc_raw
        if not os.path.exists(res_path):
            r = resolution(x, xn, C)
            r.update(codebook=f'{arm} seed {seed} {version}')
            with open(res_path, 'x') as f:
                json.dump(r, f, indent=1)
            log(f"resolution ({r['codebook']}): {json.dumps(r)}")
        A0 = exact2(x, C)
        F0 = A0['F']
        tol = TOL_REL * F0
        log(f"{version} {arm} seed {seed}: F0 {F0:.6f} (score_sets {sc0['train_mse']:.6f}; stored train {rec['train_mse']:.6f}, rel {rel:+.1e}); "
            f"re-ranked rows {A0['reranked']}, low-gap rows {A0['low_gap']}")
        R0 = analyse(x, C, A0)
        Q = q1(x, C, A0, R0, tol)
        log(f"  Q1: P_ub / F0 {Q.get('P_ub_rel')}, deleted cluster of {Q.get('size')} rows (rank {Q.get('size_rank')}), tries {Q['tries']}")
        Cf, Af, rounds, curve, n_ll, t_an = chain(x, C, A0, tol, log)
        # control: plain Lloyd from C_0 with as many iterations as the chain ran
        Fc = exact2(x, gd.lloyd(x, xn, C, n_ll))['F'] if n_ll else F0
        scf = gd.score_sets(x, xn, sets, Cf)
        epath = os.path.join(cdir, f'{arm}_seed{seed}_{version}_chainend.npy')
        if os.path.exists(epath):
            sys.exit(f'{epath} exists and is not overwritten')
        np.save(epath, Cf.cpu().numpy().astype(np.float32))
        line = dict(version=version, arm=arm, seed=seed, source=os.path.relpath(path, ROOT), fingerprint=fp,
                    F0=F0, reranked_rows=A0['reranked'], low_gap_rows=A0['low_gap'], start=sc0, q1=Q,
                    analysis0_seconds=round(R0['seconds'], 1), rounds=rounds, curve=curve, lloyd_iters_in_chain=n_ll,
                    control_F_lloyd=Fc, d_L=(F0 - Fc) / F0, F_final=Af['F'], end=scf, chain_end=os.path.relpath(epath, ROOT),
                    seconds=round(time.perf_counter() - t0, 1))
        with open(runs_path, 'a') as f:
            f.write(json.dumps(line) + '\n')
        c = curve[-1]
        log(f"  end: d {c['d']:.3e} b {c['b']:.3e} b_seq {c['b_seq']:.3e} (over F0); d_L {line['d_L']:.3e}; "
            f"test paper {sc0['test_mse_paper']:.6f} -> {scf['test_mse_paper']:.6f}, aux {sc0['test_mse_aux']:.6f} -> "
            f"{scf['test_mse_aux']:.6f}; {line['seconds']:.0f} s")
        del C, Cf, A0, Af, R0
        torch.cuda.empty_cache()
    log(f"end {datetime.datetime.now().isoformat(timespec='seconds')}")


if __name__ == '__main__':
    main()
