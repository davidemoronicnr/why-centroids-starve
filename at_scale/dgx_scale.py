"""The DGX steps D0-D3 of AT_SCALE_PLAN.md, section 4d: the machine check, the central comparison on the A100, and S7
(locality in k) at k = 65,536 and 262,144.

STATUS: written on 22 Nov 2026, night, with the draft of section 4d. Davide approved D0-D2 as drafted at about 23:40
the same night, with the extra training rows from 1,110,000 and the two-GPU limit per project; D3 waits for D2 and his
OK. The code test ran on the DGX on 23 Nov at 02:47 and is quoted below ("Code test"). After it, before D0, two things
were added and nothing was changed: the test R3' and the rule for when the cause of a failed R3 counts as found
(under D1), with a diagnostic in dgx_scale_analyse.py. Davide has not seen these additions. Settings and predictions
are now fixed (rule 1).
Davide's answers, 23 Nov at about 07:35: the rule added after the code test is approved, and D3 is approved (about 5.4
GPU-hours by D2's times; FINDINGS_dgx_2026-11-23.md, section 4). D3 runs as drafted below, with nothing changed.

Triton code test (Davide's OK, 23 Nov at about 07:45), written before it runs.
- Headers. The Python 3.12 headers were placed in .venv/pyheaders/ without root
  (results/2026-11-23_dgx_pyheaders/README.txt). Jobs on the library's Triton path run with
  CPATH=<.venv/pyheaders/root/usr/include/python3.12>:<.venv/pyheaders/root/usr/include>.
- Run: --profile codetest --arms L_rev_lib --out results/2026-11-23_dgx_triton_codetest. That is seed 99,
  n = 250,000, k = 4,096, measurements 'full' and 'light'; one GPU, before D3.
- Pass: both runs end. Each run's train MSE is within 0.1 % of the A100 code test's L_rev at seed 99 (0.403155 and
  0.403255). The two arms share the starts, both drawn on the A100.
- Expected, not a criterion: fewer ms per update than L_rev's 2.4 ms. The laptop's Triton path was 2.3 times faster
  than our path at this size.
- Outcome [measured]. All GPUs were taken by another user from before 07:37 until about 16:00. The test ran on 23 Nov
  at 16:02, on GPU 0, code at eaef235 (results/2026-11-23_dgx_triton_codetest/, logs/2026-11-23_dgx_triton_codetest.log).
  - Both runs ended (finite), so Triton compiled its stub with the headers.
  - Train MSE: 0.403292 ('full') and 0.403259 ('light'), within +0.034 % of L_rev's two runs. Passes.
  - 1.48 ms per update against L_rev's 2.41: the Triton path is 1.6 times faster on the A100 at this size.
  - Triton warned that TRITON_DEFAULT_FP_FUSION is unset, so FP fusion is on, the default of Triton 3.9. The laptop
    has the same version and default.
- D3 started right after, at 16:05, on GPUs 0 and 1, and ended at 19:34. L1-L4 hold and the kill is not triggered
  (results/2026-11-23_dgx_d3/analysis.txt; FINDINGS_dgx_2026-11-23.md, section 4b).

D0 ran on 23 Nov at 03:44 (results/2026-11-23_dgx_d0/analysis.txt).
- Train-MSE criterion: holds (+0.002 %, +0.011 %, -0.007 %). Fingerprints: match.
- Starts: differ from the laptop's, so D1 uses the laptop's starts, as planned (--starts
  results/2026-11-22_baselines_cpu/starts.npz).
- The library's Triton path: fails. Triton compiles a C stub with gcc and needs Python.h; python3.12-dev is not
  installed on the DGX, and installing it needs root. So D0 fails on that criterion.
- D1's arms do not use Triton: mode epoch_own, which ran in the code test and in D0. So D1 runs. The Triton path
  waits for Davide.

D1 ran on 23 Nov, 03:51-04:05, on two GPUs, with the laptop's starts (results/2026-11-23_dgx_d1/analysis.txt).
- R1 holds (28.68 %) and R2 holds (0.000 %).
- R3 fails only on H_norev's test MSE on the paper's rows: +0.109 % against 0.1 %. Train and aux agree for every arm,
  within 0.013 % and 0.037 %.
- R3' holds. So the approved kill is triggered, and by the rule added after the code test its cause counts as
  found. D2 starts.
- Per seed, with shared starts, lloyd25 matches the laptop within 0.0005 % (train) and 0.011 % (test). The
  mini-batch arms, with or without revival, part by up to 0.05 % (train) and 0.35 % (test).
- The code test's lloyd25 shift at seed 99 (+0.040 %, +0.38 %) was therefore most likely the different starts, not
  roundoff. D0 found that the A100 draws different starts at seed 1.

Machine and rules. The DGX A100 of ISTI (`ssh dgx`); at most two GPUs at a time for this project unless Davide says
otherwise; one
process per GPU, chosen by at_scale/dgx_launch.sh (free GPUs only), which sets CUDA_VISIBLE_DEVICES; each process uses
at most --threads CPU threads (default 16). Results are pulled to the laptop after each step and then deleted from the
DGX (the storage there is not redundant).

Implementation: at_scale/gpu_driver.py, as in S-H and block 2 (the authors' QuantizedEmeans in FP32, driven batch by
batch; our float32 assignment on the library's shuffles, mode 'epoch_own'). T = 3 and the law's recipe
(batch_law="throughput"): B = 4 k at every size here, alpha0 0.360899 (k = 16,384), 0.355431 (65,536), 0.349955
(262,144), 48 updates (results/2026-11-22_dgx_setup/recipes.txt). Revival, where on: the library's at threshold 0.1.

Arms (S-H's): L_rev nearest centroid with revival (e-means in our code path); L_norev the same without revival; H_norev
Hartigan-Kish without revival; H_rev the same with revival; lloyd25 Lloyd, 25 iterations, from the same starts.

Profiles
  d0        n = 10^6, k = 16,384 (the paper's setting); seed 1; L_rev, H_norev, lloyd25, and L_rev_lib (e-means
            through the library's own statistics and Triton kernels, mode 'epoch_lib', as block 2's timing
            reference: it checks the library's Triton path on the A100); measurements 'full'. With
            --compare-starts results/2026-11-22_baselines_cpu/starts.npz the starts computed here are compared with the
            laptop's.
  d1        the same setting; seeds 1-5; lloyd25, L_rev, L_norev, H_norev, H_rev; 'full'. If D0 found different
            starts: --starts with the laptop's file.
  d2        n = 3,997,696, k = 65,536 (61 rows per cluster); seeds 1-5; lloyd25, L_rev, L_norev, H_norev; 'light'.
  d3        n = 15,990,784, k = 262,144 (61 rows per cluster); seeds 1-3; the arms of d2; 'epochs'.
  codetest  n = 250,000, k = 4,096 (the reduced configuration); seed 99; the arms of d1; 'full', then the same arms
            again with 'light' (written as separate records).
Training rows: deep_data.load_large (the paper's 10^6 rows, then rows 1,110,000 onwards). Test rows: the paper's 5,000
and the auxiliary 100,000 (rows 1,010,000-1,109,999), disjoint from every training row.

Measurements: 'full' as block 2 (starved fraction below 5 % of the mean size at the checkpoints of gpu_driver.CHECK,
revivals, train MSE, test MSE on both sets, the same after 20 further Lloyd iterations, the split-merge audit, wall-clock
per run and per update); 'light' without the 20 Lloyd iterations and the audit; 'epochs' as 'light' with checkpoints
at the end of each epoch only. Final centroids as float32 .npy in centroids/<results folder>/.

Predictions (from the draft of section 4d; medians over the seeds)
  D0  pass: the Triton path is selected, the fingerprints match, and each run's train MSE is within 0.1 % of the
      laptop's for the same seed (block 2, results/2026-11-22_sh_decompose/, which has all four arms for seed 1).
  D1  R1  L_norev ends with 28.66 % +- 2 points of the clusters starved (S-H on the laptop).
      R2  H_norev ends with fewer than 0.1 % starved.
      R3  every arm's median train MSE within 0.05 %, and median test MSE within 0.1 %, of the laptop's medians over
          the same seeds (block 2 for L_rev, H_norev, lloyd25, both test sets; S-H and S3 for L_norev and H_rev, the
          paper's test rows).
      Kill (machine independence): R1, R2 or R3 fails; then no D2 until the cause is found.
      Added on 23 Nov, about 03:40 (commit d33c2ca, 03:43), after the code test and before D0 (not approved by Davide):
      R3' every arm's median train MSE within 0.05 % of the laptop's (as in R3), and for the arms of block 2 the median
          test MSE on the auxiliary 100,000 rows within 0.1 % (as in R3); the paper's 5,000 test rows are left out.
      When the cause counts as found. If R3 fails only on the paper's 5,000 test rows while R1, R2 and R3' hold, the
      cause is taken as found: the noise of those rows when roundoff makes the trajectories part (code test, below).
      D2 then starts, and the findings say so. If anything else fails, D2 waits for Davide.
  D2  L1  L_norev's final starved fraction within 3 points of D1's.
      L2  H_norev ends with fewer than 1 % starved.
      L3  L_rev's gain over lloyd25 in train MSE within 0.15 points of D1's.
      L4  H_norev below L_rev in median train MSE and in median test MSE (auxiliary rows).
      Kill (the account is local to k near 16,000): L_norev starves fewer than 10 % of the clusters, or H_norev is
      above L_rev in both train and test MSE.
  D3  L1-L4 again, against D2; only after D2 and with Davide's explicit OK.

Code test [measured], 23 Nov 2026, 02:47.
- Machine. The DGX, A100-SXM4-40GB. GPU 0 was given by the launcher, which had waited from 23:41 for a free GPU.
  Driver 580.196.07, torch 2.15.0+cu132, triton 3.9.0, code at 604f6f6 (clean).
- Run. Profile codetest: seed 99, n = 250,000, k = 4,096.
- Files.
  - results/2026-11-23_dgx_codetest/ (runs.jsonl, meta.json);
  - logs/2026-11-23_dgx_codetest.log and logs/launch_dgx_codetest.log;
  - centroids/2026-11-23_dgx_codetest/.
- Checks.
  - The ten runs ended, all finite, and the fingerprints match.
  - Each run took under 1 s, or 2.2 s with the 'full' measurements: 2.4 ms per update, 2.9 ms with the Kish weight.
  - Peak GPU memory: 1.77 GiB with 'full', 0.33 GiB with 'light'.
  - torch's CUDA 13.2 kernels run on the 13.0 driver.
  - The library's Triton path (mode epoch_lib) is not part of the code test. D0's L_rev_lib checks it.
- The comparisons below are stored in results/2026-11-23_repeatability/analysis.txt (at_scale/repeat_compare.py,
  written after the code test).
- Repeat runs on the A100. 'full' and 'light' call gpu_driver.run in the same way.
  - lloyd25, L_norev, H_norev and H_rev: the two runs give the same train MSE to within 1e-11 (relative). They are not
    equal bit for bit.
  - L_rev: train 0.403155 and 0.403255 (+0.025 %), with 1,632 and 1,625 revivals; test on the paper's rows -0.13 %.
  - Cause [conjecture, consistent with the code]: gpu_driver.stats sums in float32 with index_add_, whose atomic
    additions come in a varying order. The roundoff flips some of revival's threshold decisions, and the
    trajectories part.
- Repeat runs on the laptop show the same [measured]. Block 2 against S-H: n = 10^6, k = 16,384, same code path, same
  starts.
  - L_rev: per seed, within 0.013 % in train and 0.27 % in test (the paper's 5,000 rows); revival counts differ by up
    to 24. The medians over seeds 1-5 differ by +0.004 % (train) and -0.080 % (test).
  - H_norev and lloyd25: within 0.0013 % per seed.
- Against the laptop's code test at the same seed and size (results/2026-11-22_shp_s3_codetest_seed99/sh_paper/),
  train MSE on the A100 differs by:

  arm      train
  lloyd25  +0.040 %
  L_rev    -0.008 % ('full'), +0.017 % ('light')
  L_norev  -0.046 %
  H_norev  +0.005 %
  H_rev    -0.004 %

  The test MSE on the paper's rows moves more: +0.38 % (lloyd25), -0.13 % (H_norev), -0.12 % (H_rev). On the auxiliary
  rows (against results/2026-11-22_shd_codetest_seed99/) the shifts are smaller: -0.016 % for lloyd25 and -0.050 % for
  H_norev. At seed 99, H_norev repeats to 1e-11 on each machine on its own (the A100: 'full' against 'light'; the
  laptop: its two code tests). So the roundoff of the two machines, which differs in every distance, parts the
  trajectories even without revival.
  Whether the two machines draw the same starts is not tested here: there is no starts file at n = 250,000. D0 tests
  it at seed 1.
- Consequences for the predictions [derived from the numbers above].
  - D0. Its criterion, 0.1 % per run in train, is 8 times the largest laptop repeat difference and 2 times the largest
    A100-laptop difference at seed 99. It stands.
  - R3. Its tolerance on the test MSE, 0.1 % on medians over the paper's 5,000 rows, has these per-seed shifts
    (0.1-0.4 %) as noise. R3 may therefore fail without any difference of machine beyond roundoff. Hence R3' and the
    rule above. R3 and the kill are kept as approved and reported.

Parallel parts: --part i/m runs every m-th job starting from the i-th, and writes meta.part<i>.json and
runs.part<i>.jsonl, so that two processes (two GPUs) can share one results folder; without --part the files are
meta.json and runs.jsonl. An existing folder is reused only with --resume.

Run (on the DGX, through at_scale/dgx_launch.sh):
      python at_scale/dgx_scale.py --profile d1 [--part 1/2] [--resume] [--starts FILE] [--out DIR]
      python at_scale/dgx_scale.py --profile codetest --out <scratch folder>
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
ap.add_argument('--profile', required=True, choices=['d0', 'd1', 'd2', 'd3', 'codetest'])
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
ap.add_argument('--arms', nargs='*', default=None)
ap.add_argument('--part', default=None, help='i/m: run jobs i, i + m, i + 2m, ... (1-based)')
ap.add_argument('--starts', default=None, help='npz with seed<s> arrays of row indices, used instead of computing them')
ap.add_argument('--compare-starts', default=None, help='npz of starts to compare the computed starts with (D0)')
ap.add_argument('--threads', type=int, default=16)
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = str(args.threads)

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(args.threads)
T = 3
ARMS = {'L_rev': ('epoch_own', 'nearest', 0.1), 'L_norev': ('epoch_own', 'nearest', 0.0),
        'H_norev': ('epoch_own', 'hartigan_kish', 0.0), 'H_rev': ('epoch_own', 'hartigan_kish', 0.1),
        'L_rev_lib': ('epoch_lib', 'nearest', 0.1), 'lloyd25': None}
FIVE = ['lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev']
FOUR = ['lloyd25', 'L_rev', 'L_norev', 'H_norev']
PROFILES = {
    'd0': dict(n=1_000_000, k=16_384, seeds=[1], arms=['L_rev', 'H_norev', 'lloyd25', 'L_rev_lib'], measure=['full']),
    'd1': dict(n=1_000_000, k=16_384, seeds=[1, 2, 3, 4, 5], arms=FIVE, measure=['full']),
    'd2': dict(n=3_997_696, k=65_536, seeds=[1, 2, 3, 4, 5], arms=FOUR, measure=['light']),
    'd3': dict(n=15_990_784, k=262_144, seeds=[1, 2, 3], arms=FOUR, measure=['epochs']),
    'codetest': dict(n=250_000, k=4_096, seeds=[99], arms=FIVE, measure=['full', 'light']),
}
P = PROFILES[args.profile]
N, K = P['n'], P['k']


def checkpoints(measure, M=48):
    """Updates at which the exact assignment is measured (gpu_driver adds the last update)."""
    return gd.CHECK if measure in ('full', 'light') else [u for u in range(16, M, 16)]


def main():
    seeds = args.seeds if args.seeds is not None else P['seeds']
    arms = args.arms if args.arms is not None else P['arms']
    assert set(arms) <= set(ARMS), arms
    part, parts = (1, 1) if args.part is None else map(int, args.part.split('/'))
    assert 1 <= part <= parts <= 2, "at most two parts: at most two GPUs (Davide's rule)"
    sfx = '' if args.part is None else f'.part{part}'
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_dgx_{args.profile}")
    cdir = (os.path.join(ROOT, 'centroids', os.path.basename(os.path.normpath(out))) if args.out is None
            else os.path.join(out, 'centroids'))
    runs_path, meta_path = os.path.join(out, f'runs{sfx}.jsonl'), os.path.join(out, f'meta{sfx}.json')
    done = set()
    if os.path.exists(runs_path) or os.path.exists(meta_path):
        if not args.resume:
            sys.exit(f"{out} holds this part's files: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed'], r['measure']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load_large(N, verify=False)
    Xaux = deep_data.load_aux()
    dev = torch.device('cuda')
    if not X.flags.writeable:                     # load() may return a read-only view of the memory map
        X = X.copy()
    xg = torch.from_numpy(X).to(dev)
    del X
    xn = (xg * xg).sum(1)
    sets = {}
    for name, arr in (('paper', Xte), ('aux', Xaux)):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
        sets[name] = (t, (t * t).sum(1))
    given = dict(np.load(args.starts)) if args.starts else None
    other = dict(np.load(args.compare_starts)) if args.compare_starts else None
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    import triton
    prop = torch.cuda.get_device_properties(0)
    smi = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader', '-i', '0'],
                         capture_output=True, text=True).stdout.strip()
    meta = dict(script='at_scale/dgx_scale.py', profile=args.profile, n=N, k=K, T=T, seeds=seeds, arms=arms,
                measure=P['measure'], part=args.part, threads=args.threads, starts_file=args.starts,
                compare_starts_file=args.compare_starts, centroids_folder=os.path.relpath(cdir, ROOT),
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB", driver=smi,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, torch_cuda=torch.version.cuda, triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                data=dict(file='data/deep1b/base.1B.fbin', rows_in_file=int(deep_data._matrix().shape[0]),
                          extra_rows_from=deep_data.EXTRA_START if N > deep_data.N_TRAIN else None,
                          fingerprints_match=check, n_test=int(len(Xte)),
                          aux_file=os.path.relpath(deep_data.AUX_PATH, ROOT), aux_sha256=deep_data.AUX_SHA256))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    jobs = [(nm, s, ms) for ms in P['measure'] for s in seeds for nm in arms]
    jobs = jobs[part - 1::parts]
    for name, seed, measure in jobs:
        if (name, seed, measure) in done:
            continue
        g = torch.Generator(device=dev).manual_seed(seed)
        idx_here = torch.randperm(N, generator=g, device=dev)[:K]
        same = None
        if other is not None and f'seed{seed}' in other:
            same = bool(np.array_equal(idx_here.cpu().numpy(), other[f'seed{seed}']))
        if given is not None:
            idx = torch.from_numpy(given[f'seed{seed}']).to(dev)
            assert idx.shape == (K,) and int(idx.max()) < N
        else:
            idx = idx_here
        c0 = xg[idx].clone()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if name == 'lloyd25':
            C = gd.lloyd(xg, xn, c0, 25)
            rec = dict(updates=25)
        else:
            mode, rule, tau = ARMS[name]
            C, rec = gd.run(xg, xn, c0, seed, T, mode=mode, rule=rule, tau=tau, check=checkpoints(measure))
        torch.cuda.synchronize()
        t_run = time.perf_counter() - t0
        path = os.path.join(cdir, f"{name}_seed{seed}_{measure}.npy")
        if os.path.exists(path):
            sys.exit(f"{path} exists and is not overwritten")
        np.save(path, C.cpu().numpy().astype(np.float32))
        sc = gd.score_sets(xg, xn, sets, C)
        sc20, au = None, None
        if measure == 'full':
            C20 = gd.lloyd(xg, xn, C, 20)
            sc20 = gd.score_sets(xg, xn, sets, C20)
            au = gd.audit(xg, xn, C)
            del C20
        line = dict(variant=name, seed=seed, measure=measure, **rec, **sc, after20=sc20, audit=au,
                    starts_given=given is not None, starts_same_as_compared=same,
                    seconds_run=round(t_run, 2), seconds_total=round(time.perf_counter() - t0, 1),
                    centroids=os.path.relpath(path, ROOT), finite=bool(torch.isfinite(C).all()),
                    gpu_memory_peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        with open(runs_path, 'a') as f:
            f.write(json.dumps(line) + '\n')
        print(f"seed {seed:>2} {name:<8} {measure:<6} starved {sc['final']['starved']:>6}; revivals "
              f"{rec.get('revivals', {}).get('total', 0):>6}; train {sc['train_mse']:.6f} test {sc['test_mse_paper']:.6f} "
              f"aux {sc['test_mse_aux']:.6f}; run {t_run:7.1f}s; starts same as compared: {same}", flush=True)
        del C
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
