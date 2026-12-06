"""Block 2 of the session of 24 Nov 2026, option A: the library's cost-based revival at the paper's setting.

Davide chose option A on 24 Nov, about 18:15: "the GPU class at the pinned commit on the laptop; the control would be
the run without revival" (FINDINGS_preprint_checks_2026-11-24.md, section 2). Settings and predictions written on
24 Nov, about 18:20, before the code test. They may be refined before the code test, never after (rule 1).

Question. Is the published mass-based rule still the one to compare with? The library's default is now cost-based
revival (Faiss pull request 5915, merged 22 Nov; block 1).

Code
- Pinned: third_party/faiss_e_means_6074b69e/e_means, imported as `e_means` (head of Faiss's main, 6074b69e), files
  checked against MANIFEST.sha256. Class `Emeans` (torch), the full-precision class whose default the paper's
  sentence is about.
- Release: faiss.contrib.e_means.Emeans of the installed faiss 1.16.0, for the same-path controls (R_* below).
- Both are called the same way: Emeans(96, 16384, nepochs=3, batch_law="throughput", seed=s[, unused_threshold=u])
  .train(x, init_centroids=start).
  - x: the training rows as a float32 CUDA tensor.
  - The assignment backend is the library's automatic choice (Triton on the laptop).
  - The update, shuffles, revival and closing are the library's own; nothing is wrapped or replaced. A spy on
    _choose_splits would change the pinned code's path: its fused revival check tests that _choose_splits is the
    class's own (e_means_torch.py:440-445).
- Revivals: the library's counter `n_splits` at the end of train(), for both versions.

Setting: DEEP1M (at_scale/deep_data.py, fingerprints checked), n = 10^6, k = 16,384, T = 3, the laws' recipe
(B = 65,536, alpha0 0.360899, 48 updates). Seeds 1-5, with the starts of results/2026-11-22_baselines_cpu/starts.npz
(the starts of S-H, block 2 and the baselines). Laptop GPU.

Arms
  C_cost  pinned Emeans, unused_threshold omitted: cost-based revival (block 1: resolves to None)
  C_mass  pinned Emeans, unused_threshold 0.1: mass-based revival with the new split along the running axis
  C_none  pinned Emeans, unused_threshold 0: no revival
  R_mass  release Emeans, 0.1: the published rule, on the same code path (the library's train(), Triton)
  R_none  release Emeans, 0: no revival, same path

Measurements, per run:
- train MSE (10^6 rows), test MSE on the paper's 5,000 rows and on the 100,000 auxiliary rows (gpu_driver.score_sets:
  nearest centroid in float32, distances by difference in float64);
- starved clusters at the end (below 5 % of the mean size in an exact assignment of the training rows, gpu_driver.sizes);
- revivals (n_splits); the resolved recipe; wall-clock.
- r_P of the split-merge audit (gpu_driver.audit) on the three C arms, only if the rule below admits it.

Rule for the audit, fixed now. The brief admits r_P if it costs under 10 minutes in all. The code test times one audit
at the reduced size; the estimate at this size is 16 times that (n and k each 4 times larger) for each of the 15 C runs.
The audit runs only if 16 x t_codetest x 15 < 600 s. The decision is written below after the code test.

Stored references, same starts, seeds 1-5:
  lloyd25, H_norev   results/2026-11-22_sh_decompose/runs.jsonl (train, paper, aux; our float32 path)
  L_rev_lib          the same file: release QuantizedEmeans FP32 on the library's own path (train, paper, aux, revivals)
  L_norev            results/2026-11-22_sh_paper/runs.jsonl (train, paper, starved; our float32 path)
  pisces             results/2026-11-22_baselines_cpu/runs.jsonl (CPU; train, paper, aux)

Control (the gate; Davide's choice: "the run without revival"). Tolerances are those of the L_norev line of
at_scale/reproduce_central.py: twice the largest A100-laptop difference over seeds 1-5. That is 0.11 % in train MSE and
210 clusters in the starved count, per seed.
  G1  C_none against R_none (same path; only the version differs): within the tolerances in every seed.
  G2  C_none against the stored L_norev (the approved comparison): within the tolerances in every seed.
  Reading.
  - G1 and G2 hold: nothing else changed; C_cost is read.
  - G1 holds and G2 fails: the cause counts as the code path (the library's assignment against ours) and C_cost is
    read, but only if R_none fails G2 in the same direction (median difference of the same sign).
  - G1 fails: something changed between the versions in the run without revival; C_cost is not read until it is
    found.

Predictions from the chat (brief of 24 Nov), unchanged. Block 1 found no change to the cold start, so K1 stands.
  K1  C_none ends with 28.7 +- 2 % of the clusters starved (median): the mechanism does not depend on the revival rule.
  K2  C_cost revives more than 3,000 clusters per run (median) and ends with under 0.5 % starved (median): with
      nearest-centroid assignment the first update leaves single-row centroids whose removal costs almost nothing.
  K3  C_cost ends between the published e-means and PISCES: against lloyd25 (paired by seed), training error between
      -0.9 and -0.4 %, auxiliary rows between -0.8 and -0.4 % (medians).
  K4  H_norev against C_cost, paired by start: training error within 0.2 % either way (median); on the auxiliary rows
      C_cost is lower by 0 to 0.3 % (median of C_cost - H_norev in [-0.3, 0] %).
  Decision for the paper.
  - "Stands": K1 and K2 hold, whatever K3 and K4 give. C_cost becomes a row of Table 5, and the sentence "not the best
    on held-out error; needs no revival" covers it.
  - "Rewrite": C_cost is below H_norev by more than 0.3 % in training error and on the auxiliary rows in every seed.
  - "Premise weakened": C_cost revives fewer than 500 clusters per run and nothing starves; report at once.
Added by Claude Code (same time, before the code test):
  K5  C_mass ends below R_mass in training error in every seed. The new split places the copies at the Gaussian
      half-means along a running axis, as PISCES's principal-axis split does, which PISCES found better than a small
      perturbation.
  K6  C_none and R_none agree in train MSE to within 1e-6 (relative) in every seed. The run without revival is
      expected to be unchanged by the version, except for float roundoff of a changed kernel.

Code test: seed 99 at the reduced configuration (n = 250,000, k = 4,096; start = the first k rows of
torch.randperm(n) from a CUDA generator seeded 99), the five arms, the audit timed on C_cost, into
results/2026-11-24_cost_revival_codetest_seed99/.

Code test [measured], 24 Nov 18:33, code at 15c98ba (results/2026-11-24_cost_revival_codetest_seed99/). Nothing above
was changed after it.
  - All five arms ran on the Triton backend; finite; fits 0.1-6.2 s.
  - The resolved thresholds are as intended: None for C_cost, 0.1 and 0 for the others.
  - C_none and R_none are identical (0.0000 % in every error, 1,114 starved each).
  - C_cost: 2,121 revivals, 0 starved, train 0.401377 against C_mass 0.402832 and R_mass 0.403068.
  - One audit took 2.6 s. By the rule, 16 x 2.6 s x 15 = 624 s > 600 s, so **the registered run has no audit** (no
    --audit) and r_P is not measured.
  - The analysis (at_scale/cost_revival_analyse.py) reads every prediction. K2's 3,000 is meant for k = 16,384 and is
    not informative at k = 4,096.

Run:  python at_scale/cost_revival.py --profile codetest
      python at_scale/cost_revival.py --profile main [--audit]
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', required=True, choices=['codetest', 'main'])
ap.add_argument('--audit', action='store_true', help='run the audit on the C arms (main; see the rule)')
ap.add_argument('--out', default=None)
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
import deep_data                                                              # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

PIN = '6074b69e98a736f5be370c69043b346370a1b3be'
COPY = os.path.join(ROOT, 'third_party', 'faiss_e_means_' + PIN[:8])
torch.backends.cuda.matmul.allow_tf32 = False
T = 3
PROFILES = dict(codetest=dict(n=250_000, k=4_096, seeds=[99]), main=dict(n=1_000_000, k=16_384, seeds=[1, 2, 3, 4, 5]))
P = PROFILES[args.profile]
N, K = P['n'], P['k']
ARMS = [('C_cost', 'pinned', None), ('C_mass', 'pinned', 0.1), ('C_none', 'pinned', 0.0),
        ('R_mass', 'release', 0.1), ('R_none', 'release', 0.0)]


def check_copy():
    bad = []
    for line in open(os.path.join(COPY, 'MANIFEST.sha256')):
        h, rel = line.split(None, 1)
        if hashlib.sha256(open(os.path.join(COPY, rel.strip()), 'rb').read()).hexdigest() != h:
            bad.append(rel.strip())
    assert not bad, f"files of the pinned copy changed: {bad}"


def git(*a):
    return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()


def main():
    out = args.out or os.path.join(ROOT, 'results', '2026-11-24_cost_revival' +
                                   ('_codetest_seed99' if args.profile == 'codetest' else ''))
    if os.path.exists(out):
        sys.exit(f"{out} exists: stored results are not overwritten (rule 4)")
    check_copy()
    sys.path.insert(0, COPY)
    import e_means as pinned                                                  # noqa: E402
    assert os.path.dirname(pinned.__file__) == os.path.join(COPY, 'e_means')
    from faiss.contrib.e_means import Emeans as RelEmeans                     # noqa: E402
    classes = dict(pinned=pinned.Emeans, release=RelEmeans)
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load(N, verify=False)
    Xaux = deep_data.load_aux()
    dev = torch.device('cuda')
    xg = torch.from_numpy(np.array(X, dtype=np.float32)).to(dev)
    xn = (xg * xg).sum(1)
    sets = {}
    for name, arr in (('paper', Xte), ('aux', Xaux)):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
        sets[name] = (t, (t * t).sum(1))
    if args.profile == 'main':
        st = np.load(os.path.join(ROOT, 'results', '2026-11-22_baselines_cpu', 'starts.npz'))
        starts = {s: torch.from_numpy(st[f'seed{s}']).to(dev) for s in P['seeds']}
    else:
        starts = {s: torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(s), device=dev)[:K]
                  for s in P['seeds']}
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(out))
    os.makedirs(out)
    os.makedirs(cdir, exist_ok=True)
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/cost_revival.py', profile=args.profile, n=N, k=K, T=T, seeds=P['seeds'],
                arms=[a[0] for a in ARMS], audit=args.audit or args.profile == 'codetest', pinned_commit=PIN,
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB", fingerprints=check,
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, torch_cuda=torch.version.cuda, triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')))
    with open(os.path.join(out, 'meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), flush=True)
    for seed in P['seeds']:
        for name, which, tau in ARMS:
            kw = dict(nepochs=T, batch_law='throughput', seed=seed)
            if tau is not None:
                kw['unused_threshold'] = tau
            m = classes[which](xg.shape[1], K, **kw)
            c0 = xg[starts[seed]].clone()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            C, _ = m.train(xg, init_centroids=c0)
            torch.cuda.synchronize()
            t_fit = time.perf_counter() - t0
            C = C.detach().float().contiguous()
            r = m.recipe
            rec = dict(variant=name, code=which, seed=seed, unused_threshold_requested=tau,
                       unused_threshold_resolved=r.get('unused_threshold'), batch_size=r.get('batch_size'),
                       alpha0=r.get('alpha0'), total_steps=r.get('total_steps'),
                       assignment_backend=r.get('assignment_backend'), closing_handover=r.get('closing_handover'),
                       revivals=int(m.n_splits), fit_s=round(t_fit, 2))
            assert rec['batch_size'] == (65_536 if args.profile == 'main' else rec['batch_size'])
            assert (tau is None) == (rec['unused_threshold_resolved'] is None), rec
            t1 = time.perf_counter()
            sc = gd.score_sets(xg, xn, sets, C)
            rec.update(train_mse=sc['train_mse'], test_mse_paper=sc['test_mse_paper'],
                       test_mse_aux=sc['test_mse_aux'], final=sc['final'], score_s=round(time.perf_counter() - t1, 1),
                       finite=bool(torch.isfinite(C).all()))
            do_audit = (name.startswith('C_') and args.audit) or (args.profile == 'codetest' and name == 'C_cost')
            if do_audit:
                t2 = time.perf_counter()
                au = gd.audit(xg, xn, C)
                rec['audit'] = dict(r=au['r'], r_P=au['r_P'], seconds=round(time.perf_counter() - t2, 1))
            path = os.path.join(cdir, f"{name}_seed{seed}.npy")
            if os.path.exists(path):
                sys.exit(f"{path} exists and is not overwritten")
            np.save(path, C.cpu().numpy())
            rec['centroids'] = os.path.relpath(path, ROOT)
            with open(os.path.join(out, 'runs.jsonl'), 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f"seed {seed} {name:<7} tau {str(rec['unused_threshold_resolved']):<5} revivals {rec['revivals']:>6} "
                  f"starved {sc['final']['starved']:>5} train {sc['train_mse']:.6f} paper {sc['test_mse_paper']:.6f} "
                  f"aux {sc['test_mse_aux']:.6f} fit {t_fit:5.1f}s backend {rec['assignment_backend']}"
                  + (f" audit r_P {rec['audit']['r_P']} ({rec['audit']['seconds']} s)" if do_audit else ''), flush=True)
            del m, C
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
