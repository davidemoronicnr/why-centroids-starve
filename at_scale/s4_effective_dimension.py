"""S4 of AT_SCALE_PLAN.md (measurement part): the effective dimension D of DEEP*'s clusters.

Settings and the rule that chooses the estimator were written on 21 Nov 2026, while S1 was running and before S1b,
S1's analysis and S4 were run. Part 2 needs the GPU; part 1 runs on the CPU.

What D is for
-------------
Section 7.1 of EXPLAINING_EMEANS.md: two centroids on one cluster cannot coexist under the e-means update when the
window per centroid is below about D/pi to pi D/2 points, D = (tr Sigma)^2 / tr(Sigma^2) the participation ratio of
the cluster's covariance (D = d for a round cluster). P7 of at_scale/s1_starvation.py and A5 of
at_scale/s1b_cold_start.py predict a critical window W_c between D and 2 D, with D "measured in S4, on the clusters
of the lloyd25 solution of seed 1 that hold at least 20 rows, with a participation-ratio estimator validated in S4
on synthetic clusters of known participation ratio before it is applied to DEEP". This script does that, and the
plan's measurement at coarser k.

Part 1: which estimator (synthetic clusters of known D, CPU)
-----------------------------------------------------------
d = 96. Covariance spectra lambda_i = i^(-beta), i = 1..96, beta set by bisection so that D = 2, 4, 8, 16, 32, 64.
Three distributions with that covariance: Gaussian; uniform in a box (light tails); multivariate Student t with 5
degrees of freedom (heavy tails). Sample sizes m = 20, 30, 61, 100, 200; 300 samples for each setting; seed 4.
Three estimators of D from m rows:
  plugin     (tr S)^2 / tr(S^2), S the sample covariance
  gauss      tr(Sigma^2) and (tr Sigma)^2 estimated without bias under a Gaussian model:
             t2 = nu (nu tr S^2 - (tr S)^2) / ((nu + 2)(nu - 1)), t1sq = (tr S)^2 - 2 t2 / nu, nu = m - 1; D = t1sq / t2
  ustat      both traces estimated without bias for any distribution, by U-statistics over distinct quadruples:
             tr(Sigma^2) = mean of ((x_i - x_j).(x_k - x_l))^2 / 4, (tr Sigma)^2 = mean of |x_i - x_j|^2 |x_k - x_l|^2 / 4,
             computed in O(m^2 d) from the Gram matrix; D = ratio of the two
Rule (fixed now): the estimator used for D is ustat if its median ratio estimate / true D lies in [0.9, 1.1] in
every Gaussian and box setting with m >= 20; otherwise gauss if it passes the same test; otherwise plugin, and then
D is taken from clusters with at least 200 rows only. The t5 settings are reported, not used by the rule.

Part 2: DEEP* (GPU)
-------------------
DEEP* 1M (at_scale/deep_data.py), n = 10^6. Lloyd's algorithm, 25 iterations, float32 assignment, empty clusters keep
their centroid, from the first k rows of torch.randperm(n) drawn by a CUDA generator seeded with 1 (for k = 16,384
these are the starting centroids of seed 1 in S1 and S1b; Lloyd's float32 sums use atomic additions, so the solution
equals S1's lloyd25 of seed 1 up to rounding).
  D        k = 16,384: the median over the clusters holding at least 20 rows of the chosen estimator; quartiles, and
           the other two estimators, reported
  scale    k = 1,024 and 4,096 (and 16,384): the same over the clusters holding at least 200 rows
Every cluster's estimate is computed from its rows in float64.

Note added on 22 Nov after the run (results/2026-11-22_s4_effective_dimension/): the rule chose plugin, because
ustat and gauss missed the band [0.9, 1.1] at m = 20 only (1.11 for D = 4). The rule then takes D "from clusters
with at least 200 rows only", but the last line of the code printed the plugin median over the clusters with at
least 20 rows (23.38): the code did not implement that clause of the rule. By the rule as written D is the plugin
median over the 20 clusters of the k = 16,384 solution that hold at least 200 rows, 31.23, printed on the line above
in analysis.txt. FINDINGS_s1_starvation_2026-11-21.md, section 4, reports both and the validated estimates.

Not predicted: D itself. What is predicted is in S1 (P7) and S1b (A5): W_c and W_c' between D and 2 D.

Output: results/<date>_s4_effective_dimension/validation.json, deep.json, meta.json; analysis printed and stored
in analysis.txt. Never written over an existing folder.

Run:  python at_scale/s4_effective_dimension.py
"""
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '4'

import numpy as np                                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

D_TARGETS = [2, 4, 8, 16, 32, 64]
MS = [20, 30, 61, 100, 200]
DISTS = ['gauss', 'box', 't5']
REPS = 300
DIM = 96
ESTIMATORS = ['plugin', 'gauss', 'ustat']


def pr(lam):
    lam = np.asarray(lam, dtype=np.float64)
    return lam.sum() ** 2 / (lam ** 2).sum()


def spectrum(target, d=DIM):
    i = np.arange(1, d + 1, dtype=np.float64)
    lo, hi = 0.0, 20.0                                  # pr decreases from d (beta = 0) towards 1
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if pr(i ** -mid) > target:
            lo = mid
        else:
            hi = mid
    return i ** -(0.5 * (lo + hi))


def estimates(x):
    """The three estimates of D from the rows of x (m x d, float64)."""
    m = x.shape[0]
    xc = x - x.mean(0)
    S = xc.T @ xc / (m - 1)
    trS, trS2 = float(np.trace(S)), float((S * S).sum())
    nu = m - 1
    t2g = nu * (nu * trS2 - trS ** 2) / ((nu + 2) * (nu - 1))
    t1g = trS ** 2 - 2 * t2g / nu
    G = xc @ xc.T                                       # U-statistics are translation invariant: centring is free
    g = np.diag(G).copy()
    off = G - np.diag(g)
    s1 = off.sum()                                      # sum over i != j of G_ij
    s2 = (off * off).sum()                              # sum over i != j of G_ij^2
    r = off.sum(1)                                      # sum over j != i of G_ij
    s3 = float((r * r).sum() - s2)                      # sum over distinct i, j, k of G_ij G_jk (j the shared index)
    p2, p3, p4 = m * (m - 1), m * (m - 1) * (m - 2), m * (m - 1) * (m - 2) * (m - 3)
    y1, y2, y3 = s2 / p2, s3 / p3, (s1 * s1 - 4 * s3 - 2 * s2) / p4
    t2u = y1 - 2 * y2 + y3
    # (tr Sigma)^2: mean over distinct (i, j) of g_i g_j - 2 mean over distinct (i, j, k) of g_i G_jk + y3
    sg, sgg = g.sum(), (g * g).sum()
    z1 = (sg * sg - sgg) / p2
    # sum over distinct i, j, k of g_i G_jk = sum_i g_i (s1 - 2 r_i)   (pairs j != k, both different from i)
    z2 = float((g * (s1 - 2 * r)).sum()) / p3
    t1u = z1 - 2 * z2 + y3
    return dict(plugin=trS ** 2 / trS2, gauss=t1g / t2g if t2g > 0 else float('nan'),
                ustat=t1u / t2u if t2u > 0 else float('nan'))


def sample(dist, lam, m, rng):
    sd = np.sqrt(lam)
    if dist == 'gauss':
        return rng.standard_normal((m, lam.size)) * sd
    if dist == 'box':
        return rng.uniform(-1, 1, (m, lam.size)) * np.sqrt(3.0) * sd
    w = rng.chisquare(5, (m, 1)) / 5.0                  # t5: covariance 5/3 of the scale matrix
    return rng.standard_normal((m, lam.size)) * sd * np.sqrt(3.0 / 5.0) / np.sqrt(w)


def part1():
    rng = np.random.default_rng(4)
    rows = []
    for target in D_TARGETS:
        lam = spectrum(target)
        true = pr(lam)
        for dist in DISTS:
            for m in MS:
                est = {e: [] for e in ESTIMATORS}
                for _ in range(REPS):
                    for e, v in estimates(sample(dist, lam, m, rng)).items():
                        est[e].append(v)
                row = dict(D=true, dist=dist, m=m)
                for e in ESTIMATORS:
                    v = np.array(est[e]) / true
                    ok = np.isfinite(v)
                    row[e] = dict(median=float(np.median(v[ok])) if ok.any() else float('nan'),
                                  q1=float(np.quantile(v[ok], 0.25)) if ok.any() else float('nan'),
                                  q3=float(np.quantile(v[ok], 0.75)) if ok.any() else float('nan'),
                                  undefined=int((~ok).sum()))
                rows.append(row)
    choice = None
    for e in ('ustat', 'gauss'):
        if all(0.9 <= r[e]['median'] <= 1.1 for r in rows if r['dist'] in ('gauss', 'box')):
            choice = e
            break
    return rows, choice or 'plugin'


def part2(choice):
    import torch
    import deep_data
    torch.backends.cuda.matmul.allow_tf32 = False
    X, _ = deep_data.load(1_000_000)
    dev = torch.device('cuda')
    xg = torch.from_numpy(X.copy()).to(dev)
    n, d = xg.shape
    xn = (xg * xg).sum(1)
    perm = torch.randperm(n, generator=torch.Generator(device=dev).manual_seed(1), device=dev)

    @torch.no_grad()
    def assign(c, chunk=4096):
        cn = (c * c).sum(1)
        lab = torch.empty(n, dtype=torch.int64, device=dev)
        for s in range(0, n, chunk):
            lab[s:s + chunk] = torch.addmm(cn[None, :], xg[s:s + chunk], c.t(), beta=1, alpha=-2).argmin(1)
        return lab

    out = {}
    for k, min_rows in ((16_384, 20), (16_384, 200), (4_096, 200), (1_024, 200)):
        key = f"k{k}_min{min_rows}"
        t0 = time.perf_counter()
        C = xg[perm[:k]].clone()
        lab = assign(C)
        for _ in range(25):
            buf = torch.zeros((k, d + 1), dtype=torch.float32, device=dev)
            buf[:, :-1].index_add_(0, lab, xg)
            buf[:, -1].index_add_(0, lab, torch.ones(n, dtype=torch.float32, device=dev))
            C = torch.where((buf[:, -1] > 0)[:, None], buf[:, :-1] / buf[:, -1].clamp_min(1)[:, None], C)
            lab = assign(C)
        sizes = torch.bincount(lab, minlength=k).cpu().numpy()
        labn = lab.cpu().numpy()
        order = np.argsort(labn, kind='stable')
        starts = np.concatenate([[0], np.cumsum(sizes)])
        est = {e: [] for e in ESTIMATORS}
        used = np.flatnonzero(sizes >= min_rows)
        for j in used:
            rows = X[order[starts[j]:starts[j + 1]]].astype(np.float64)
            for e, v in estimates(rows).items():
                est[e].append(v)
        res = dict(k=k, min_rows=min_rows, clusters_used=int(used.size), clusters=int(k),
                   rows_per_cluster_median=float(np.median(sizes[used])) if used.size else float('nan'),
                   seconds=round(time.perf_counter() - t0, 1))
        for e in ESTIMATORS:
            v = np.array(est[e])
            ok = np.isfinite(v)
            res[e] = dict(median=float(np.median(v[ok])), q1=float(np.quantile(v[ok], 0.25)),
                          q3=float(np.quantile(v[ok], 0.75)), undefined=int((~ok).sum()))
        out[key] = res
        print(f"  {key}: {used.size} clusters, median rows {res['rows_per_cluster_median']:.0f}; D by {choice}: "
              f"{res[choice]['median']:.2f} (quartiles {res[choice]['q1']:.2f} to {res[choice]['q3']:.2f})", flush=True)
    return out


def main():
    folder = os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_s4_effective_dimension")
    if os.path.exists(folder):
        sys.exit(f"{folder} exists and is not overwritten")
    os.makedirs(folder)
    lines = []

    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); lines.append(s)

    git = subprocess.run(('git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'), capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(('git', '-C', ROOT, 'status', '--porcelain', '--untracked-files=no'),
                                capture_output=True, text=True).stdout.strip())
    meta = dict(script='at_scale/s4_effective_dimension.py', started=datetime.datetime.now().isoformat(timespec='seconds'),
                host=platform.node(), numpy=np.__version__, git_commit=git, git_dirty=dirty, d_targets=D_TARGETS,
                ms=MS, dists=DISTS, reps=REPS)
    with open(os.path.join(folder, 'meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    P(f"S4, run {meta['started']} on {meta['host']}; code at git {git}{' + uncommitted changes' if dirty else ''}")
    P()
    P("Part 1: estimate / true D, median over 300 samples (quartiles) [undefined estimates]")
    rows, choice = part1()
    with open(os.path.join(folder, 'validation.json'), 'x') as f:
        json.dump(dict(rows=rows, choice=choice), f, indent=1)
    for dist in DISTS:
        P(f"  {dist}")
        P(f"    {'D':>5} {'m':>4} " + ' '.join(f"{e:>26}" for e in ESTIMATORS))
        for r in [r for r in rows if r['dist'] == dist]:
            P(f"    {r['D']:>5.1f} {r['m']:>4} " + ' '.join(
                f"{r[e]['median']:>7.3f} ({r[e]['q1']:.2f}-{r[e]['q3']:.2f}) [{r[e]['undefined']}]".rjust(26) for e in ESTIMATORS))
    P(f"Rule: the estimator chosen for D is {choice}")
    P()
    P("Part 2: DEEP*, Lloyd 25 from the seed-1 starts")
    deep = part2(choice)
    with open(os.path.join(folder, 'deep.json'), 'x') as f:
        json.dump(dict(choice=choice, results=deep), f, indent=1)
    for key, r in deep.items():
        P(f"  k = {r['k']:>6,}, clusters with at least {r['min_rows']} rows: {r['clusters_used']:>6,} of {r['clusters']:,} "
          f"(median {r['rows_per_cluster_median']:.0f} rows)   " +
          '   '.join(f"{e}: {r[e]['median']:.2f} ({r[e]['q1']:.2f}-{r[e]['q3']:.2f})" for e in ESTIMATORS))
    r = deep['k16384_min20']
    P()
    P(f"D (k = 16,384, clusters with at least 20 rows, estimator {choice}) = {r[choice]['median']:.2f}; "
      f"D to 2 D = {r[choice]['median']:.1f} to {2 * r[choice]['median']:.1f} rows per cluster")
    open(os.path.join(folder, 'analysis.txt'), 'x').write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
