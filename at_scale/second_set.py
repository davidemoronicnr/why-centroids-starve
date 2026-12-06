"""Block 3 of the session of 24 Nov 2026: the central comparison on a second embedding data set (and a third).

Settings and predictions written on 24 Nov 2026 before 16:58 (commit 1ea7894), before the measurement of D and before
the code test. [Corrected on 24 Nov, 17:27, after the spacev run and as the sift1m run started, docstring only: this
line said "about 17:10"; the commit times show the times given here. Nothing else was changed.]
They may be refined before the code test, never after (rule 1). What was added later is marked with its time.

Data (at_scale/second_data.py, where the sources, SHA-256 and the choice of rows are recorded)
  spacev   SPACEV-1M, a data set of the e-means paper (Table 3, 1M row): Microsoft SPACEV1B web-search embeddings,
           d = 100, int8 values as float32 (no rescaling, as the paper). Training rows: the paper's first 10^6 rows
           (the authors' fingerprint matches). Held-out: rows 1,010,000-1,109,999 of the same file.
  sift1m   SIFT1M of the texmex corpus (the optional second set): training on sift_base (10^6 rows, d = 128),
           held-out sift_learn (100,000 rows); integer values 0-218 as float32, no rescaling.
  Why spacev first: the brief's order puts a set of the e-means paper whose rows are public first. Of those at 1M rows
  (DINO10B, SPACEV, SimSearchNet++, ImageNet-CLIP), SPACEV is a learned embedding of another modality than DEEP (text
  rather than images), at a dimension close to DEEP's 96, so the laptop runs it at DEEP's cost. ImageNet-CLIP's file
  is 2.63 GB, above the 2 GB allowed without asking; DINO10B (d = 1,024) does not fit the laptop GPU. The comparison is
  in ratios, so no rescaling is matched.

Setting: k = 16,384, T = 3, the laws' recipe (batch_law "throughput": B = 65,536, alpha0 0.360899, 48 updates, as on
DEEP at n = 10^6); the GPU path of S-H and block 2 of 22-23 Nov: at_scale/gpu_driver.py, mode 'epoch_own', the
authors' QuantizedEmeans of faiss 1.16.0 in FP32 (installed release, not the pinned copy of block 1). Laptop GPU.
Seeds 1-5. Start of seed s: the rows torch.randperm(n, generator=torch.Generator('cuda').manual_seed(s))[:k], the same
for every arm of a seed (the convention of S-H, block 2 and the baselines).

Arms (S-H's):
  lloyd25  Lloyd, 25 iterations from the start
  L_rev    nearest centroid, the library's mass-based revival at 0.1 (e-means on our code path)
  L_norev  the same without revival
  H_norev  Hartigan-Kish (w_j = m_j / (m_j + 1), m_j the Kish size) without revival
  H_rev    the same with revival at 0.1
Measurements 'light' (as D2 of the DGX steps): starved fraction (clusters below 5 % of the mean size, at most 3 rows
here, in an exact assignment of the training rows) at the checkpoints of gpu_driver.CHECK and at the end; revivals;
train MSE; held-out MSE on the 100,000 rows. Final centroids as float32 .npy in centroids/<results folder>/.

Step 0, before any run of the arms: D. Lloyd 25 at k = 16,384 from the start of seed 1. The participation ratio
D = (tr S)^2 / tr(S^2) of every cluster, with the two estimators of results/2026-11-22_s4_effective_dimension that
the paper quotes for DEEP: the plug-in on the clusters of at least 200 rows (31.2 on DEEP) and the U-statistic on the
clusters of at least 20 rows (43.6 on DEEP); medians over the clusters. The other combinations are printed too.
Output: results/2026-11-24_second_set_<data>_dimension/.

Predictions. Medians over the five seeds, per data set. Which of E1-E3 applies is fixed by D before the code test.
  From the chat (brief of 24 Nov):
  E1  If D >= 30 by both estimators: L_norev ends with at least 15 % of the clusters starved and H_norev with at most
      0.5 %; H_norev is at or below L_rev in training error (median of the per-seed differences <= 0); H_rev revives
      fewer than 1 % of the clusters that L_rev revives (ratio of the median revival counts).
  E2  If D <= 10 by both: L_norev starves at most 3 % of k more than lloyd25; no prediction on the errors.
  E3  Otherwise: no prediction on the level of starvation; H_norev starves at most a fifth of what L_norev does.
  Decision for the paper. "Confirms" (E1 applies and holds): the limitation "one embedding data set" is replaced by a
  short table. "Boundary" (E2 or E3 applies and holds): the paper reports the set and its D as a point between DEEP
  and the tabular sets. "Contradiction" (D >= 30 by both and L_norev starves under 5 %, or H_norev starves over 2 %):
  stop and report; the general statement of the abstract is then wrong as written. If spacev gives "Contradiction",
  sift1m is not run before Davide has seen it.
  Added by Claude Code (same time, before D):
  E4  Across DEEP (L_norev 28.66 % and lloyd25 0.45 % starved, results/2026-11-22_sh_paper/analysis.txt; D 31.2 and
      43.6) and the new sets, the excess starvation of L_norev over lloyd25 (difference of the median final starved
      fractions) is ordered as D by the U-statistic: the window per centroid is the same on every set (same n, k, T),
      so by the account the set with the larger D starves more.
  E5  On each set where L_norev's excess starvation over lloyd25 exceeds 3 % of k, H_norev ends below L_norev in
      training error in every seed.
  E6  From the e-means paper's Table 3 (e-means reaches Lloyd's loss within 1.4-2.6 passes at 1M, SPACEV included):
      on spacev, L_rev ends below lloyd25 in median training error. No such prediction for sift1m, which is not a set
      of the paper at this size.

D measured on 24 Nov, 16:58 and 17:00 (step 0; analysis.txt of results/2026-11-24_second_set_<data>_dimension/),
before the code test. Nothing above was changed after it.
  spacev   plug-in (>= 200 rows, 103 clusters) 50.97; U-statistic (>= 20 rows, 15,050 clusters) 63.83  ->  E1 applies.
  sift1m   plug-in (>= 200 rows, 38 clusters) 23.38; U-statistic (>= 20 rows, 15,830 clusters) 30.88  ->  E3 applies.
  E4 therefore predicts the excess starvation of L_norev over lloyd25 in the order spacev > DEEP (28.2 points) >
  sift1m. Lloyd 25 of seed 1 starves 0.38 % (spacev) and 0.35 % (sift1m) of the clusters.

Code test: seed 99 at the reduced configuration on the new data (n = 250,000, the first training rows; k = 4,096;
the same held-out rows), the five arms, into results/2026-11-24_second_set_<data>_codetest_seed99/.
Outcome [measured], 24 Nov 17:01 (spacev) and 17:02 (sift1m), code at 4981ee4 and a3a8a30 [the sift1m time was
given as 17:08 until 24 Nov, 17:27; corrected from its meta.json]. Nothing was
changed after it.
  - All ten runs ended, finite; 3.0-4.8 s per run; the analysis (at_scale/second_set_analyse.py) reads them.
  - spacev: L_norev ends with 38.4 % starved, H_norev 0, lloyd25 0.15 %; H_rev 2 revivals against L_rev's 2,478.
  - sift1m: L_norev 13.75 %, H_norev 0, lloyd25 0.24 %; H_rev 4 revivals against 1,313.
  Single seed at the reduced size: not evidence for the predictions.
Registered runs: started from logs/chain_2026-11-24_second_sets.sh (spacev, its analysis, then sift1m unless
spacev's decision is "Contradiction"), logs in logs/2026-11-24_second_set_<data>.log.

Run:  python at_scale/second_set.py --data spacev --profile dimension
      python at_scale/second_set.py --data spacev --profile codetest
      python at_scale/second_set.py --data spacev --profile main [--resume]
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--data', required=True, choices=['spacev', 'sift1m'])
ap.add_argument('--profile', required=True, choices=['dimension', 'codetest', 'main'])
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
ap.add_argument('--arms', nargs='*', default=None)
ap.add_argument('--threads', type=int, default=4)
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = str(args.threads)

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import second_data                                                            # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(args.threads)
faiss.omp_set_num_threads(args.threads)
T = 3
ARMS = {'L_rev': ('epoch_own', 'nearest', 0.1), 'L_norev': ('epoch_own', 'nearest', 0.0),
        'H_norev': ('epoch_own', 'hartigan_kish', 0.0), 'H_rev': ('epoch_own', 'hartigan_kish', 0.1), 'lloyd25': None}
FIVE = ['lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev']
PROFILES = {
    'dimension': dict(n=1_000_000, k=16_384, seeds=[1], arms=[]),
    'codetest': dict(n=250_000, k=4_096, seeds=[99], arms=FIVE),
    'main': dict(n=1_000_000, k=16_384, seeds=[1, 2, 3, 4, 5], arms=FIVE),
}
P = PROFILES[args.profile]
N, K = P['n'], P['k']
SUFFIX = {'dimension': '_dimension', 'codetest': '_codetest_seed99', 'main': ''}[args.profile]


def git(*a):
    return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()


def start_rows(seed, dev):
    return torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:K]


def dimension(xg, xn, X, dev, out):
    """Step 0: D of the clusters of Lloyd 25 at k = 16,384 from the seed-1 start."""
    from s4_effective_dimension import estimates, ESTIMATORS
    t0 = time.perf_counter()
    C = gd.lloyd(xg, xn, xg[start_rows(1, dev)].clone(), 25)
    lab, _ = gd.assign(xg, C, xn)
    sizes = torch.bincount(lab, minlength=K).cpu().numpy()
    labn = lab.cpu().numpy()
    order = np.argsort(labn, kind='stable')
    bounds = np.concatenate([[0], np.cumsum(sizes)])
    res = dict(lloyd_seconds=round(time.perf_counter() - t0, 1), train_mse=gd.mse64(xg, C, lab),
               starved=int((sizes < 0.05 * N / K).sum()))
    for min_rows in (20, 200):
        used = np.flatnonzero(sizes >= min_rows)
        est = {e: [] for e in ESTIMATORS}
        for j in used:
            for e, v in estimates(X[order[bounds[j]:bounds[j + 1]]].astype(np.float64)).items():
                est[e].append(v)
        r = dict(clusters_used=int(used.size), rows_median=float(np.median(sizes[used])) if used.size else None)
        for e in ESTIMATORS:
            v = np.array(est[e])
            ok = np.isfinite(v)
            r[e] = (dict(median=float(np.median(v[ok])), q1=float(np.quantile(v[ok], 0.25)),
                         q3=float(np.quantile(v[ok], 0.75)), undefined=int((~ok).sum())) if ok.any() else None)
        res[f'min{min_rows}'] = r
    d_plug, d_u = res['min200']['plugin']['median'], res['min20']['ustat']['median']
    res['D_plugin_min200'], res['D_ustat_min20'] = d_plug, d_u
    res['applies'] = 'E1' if min(d_plug, d_u) >= 30 else 'E2' if max(d_plug, d_u) <= 10 else 'E3'
    with open(os.path.join(out, 'dimension.json'), 'x') as f:
        json.dump(res, f, indent=1)
    lines = [f"D of {args.data}: Lloyd 25 at k = {K:,} from the seed-1 start; train MSE {res['train_mse']:.6g}; "
             f"starved {res['starved']} ({100 * res['starved'] / K:.2f} %); {res['lloyd_seconds']} s"]
    for min_rows in (20, 200):
        r = res[f'min{min_rows}']
        lines.append(f"  clusters with at least {min_rows} rows: {r['clusters_used']:,} (median {r['rows_median']} rows)   " +
                     '   '.join(f"{e}: {r[e]['median']:.2f} ({r[e]['q1']:.2f}-{r[e]['q3']:.2f})" for e in ESTIMATORS
                                if r[e] is not None))
    lines.append(f"D by the two estimators of the paper: plug-in (>= 200 rows) {d_plug:.2f}, U-statistic (>= 20 rows) "
                 f"{d_u:.2f}  ->  {res['applies']} applies")
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(out, 'analysis.txt'), 'x') as f:
        f.write(text)
    print(text, flush=True)


def main():
    seeds = args.seeds if args.seeds is not None else P['seeds']
    arms = args.arms if args.arms is not None else P['arms']
    assert set(arms) <= set(ARMS), arms
    out = args.out or os.path.join(ROOT, 'results', f"2026-11-24_second_set_{args.data}{SUFFIX}")
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(os.path.normpath(out)))
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out) and os.listdir(out):
        if not args.resume or args.profile == 'dimension':
            sys.exit(f"{out} exists: stored results are not overwritten (rule 4; --resume continues a main run)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    check = second_data.check(args.data)
    assert all(check.values()), check
    X, H = second_data.load(args.data, N, verify=False)
    dev = torch.device('cuda')
    xg = torch.from_numpy(X).to(dev)
    xn = (xg * xg).sum(1)
    ht = torch.from_numpy(H).to(dev)
    sets = {'aux': (ht, (ht * ht).sum(1))}
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/second_set.py', data=args.data, profile=args.profile, n=N, k=K, T=T, seeds=seeds,
                arms=arms, n_heldout=int(len(H)), centroids_folder=os.path.relpath(cdir, ROOT),
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, torch_cuda=torch.version.cuda, triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')), data_check=check)
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta), flush=True)
    if args.profile == 'dimension':
        return dimension(xg, xn, X, dev, out)
    del X
    os.makedirs(cdir, exist_ok=True)
    for seed in seeds:
        idx = start_rows(seed, dev)
        for name in arms:
            if (name, seed) in done:
                continue
            c0 = xg[idx].clone()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if name == 'lloyd25':
                C = gd.lloyd(xg, xn, c0, 25)
                rec = dict(updates=25)
            else:
                mode, rule, tau = ARMS[name]
                C, rec = gd.run(xg, xn, c0, seed, T, mode=mode, rule=rule, tau=tau, check=gd.CHECK)
            torch.cuda.synchronize()
            t_run = time.perf_counter() - t0
            path = os.path.join(cdir, f"{name}_seed{seed}.npy")
            if os.path.exists(path):
                sys.exit(f"{path} exists and is not overwritten")
            np.save(path, C.cpu().numpy().astype(np.float32))
            sc = gd.score_sets(xg, xn, sets, C)
            line = dict(variant=name, seed=seed, **rec, **sc, seconds_run=round(t_run, 2),
                        seconds_total=round(time.perf_counter() - t0, 1), centroids=os.path.relpath(path, ROOT),
                        start_rows_head=[int(v) for v in idx[:4].cpu()], finite=bool(torch.isfinite(C).all()),
                        gpu_memory_peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(line) + '\n')
            print(f"seed {seed:>2} {name:<8} starved {sc['final']['starved']:>6}; revivals "
                  f"{rec.get('revivals', {}).get('total', 0):>6}; train {sc['train_mse']:.6g} aux {sc['test_mse_aux']:.6g}; "
                  f"run {t_run:6.1f}s", flush=True)
            del C
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
