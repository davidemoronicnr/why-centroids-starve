"""Block 2 of the brief of 29 Nov 2026: the library's cost-based revival on the low-dimensional tabular sets.

Settings and predictions written on 29 Nov 2026 before 10:40 (commit ea25bc0), before the code test. [Time corrected
on 29 Nov at 11:30 from the commit, text only: it said "about 11:20".] The predictions are Davide's
(brief of 29 Nov, block 2); points made precise here before the code test are marked "precised".

Why. Section 4.8 of the paper shows mass-based revival raising held-out error on Covertype, KDD Cup 99 and Shuttle,
says cost-based revival was not run there, and its discussion suggests that a removal-cost estimate should not delete
small isolated groups.

Protocol: that of at_scale/sn_negative.py (S-N).
- Data: at_scale/uci_data.py, with the same preprocessing and the same held-out test rows.
- Configurations: Shuttle k = 256, 1,024; KDD Cup 99 and Covertype k = 256, 1,024, 4,096. T = 2. Seeds 1-5.
- Starts: as S-N, the first k rows of torch.randperm(n) from a CUDA generator seeded s, the same for every arm. They
  are regenerated on the laptop GPU.
- Step 0 checks, for each data set, that seed 1 of L_norev at k = 256, rerun through gpu_driver.run (mode
  epoch_own, nearest, tau 0: the stored code path), gives the stored train MSE, test MSE and starved count. "The
  stored" means within 0.0013 % and the same count (precised). The row indices of the starts are stored in
  starts.npz.
- Arms, each through the library's own train() (nothing wrapped), with batch_law="throughput" given explicitly:
  C_cost  pinned Emeans (third_party/faiss_e_means_6074b69e), unused_threshold omitted: cost-based revival
  C_mass  pinned, 0.1
  C_none  pinned, 0
  R_mass  release Emeans of faiss 1.16.0, 0.1
  R_none  release, 0
  The resolved recipe of every run is recorded: at d <= 16 the library's defaults differ (the quality batch law and,
  at d <= 2, no mass-based revival), which is why the batch law and every numeric threshold are given explicitly.
  Shuttle has d = 9.
Measured per run:
- train MSE and test MSE (the 10,000 test rows; field test_mse_test, as S-N);
- starved clusters at the end (gpu_driver.sizes);
- revivals (n_splits); the recipe; wall-clock.
Stored references: lloyd25, L_rev, L_norev, H_norev of results/2026-11-23_sn_negative/runs.jsonl (same starts).

Predictions (Davide's):
  T1  the gate.
      - C_none and R_none agree as in S1 of block 1. Precised: in train MSE to 1e-6 relative in every seed and
        configuration, and both are within 0.11 % in train MSE and 210 starved clusters of the stored L_norev in every
        seed and configuration.
      - In every configuration where the stored L_rev is more than 5 % above the stored L_norev in test MSE (median of
        the paired differences), R_mass is above R_none too (median of the paired differences > 0). Call these the
        damaged configurations.
  T2  in each damaged configuration, C_cost is closer to C_none than to C_mass in test MSE on the log scale: the median
      over the seeds of |log(C_cost / C_none)| is below that of |log(C_cost / C_mass)|.
  No prediction on the training error or on the starved fraction; both are reported.
  Decision. "Spares" (T2 holds in every damaged configuration) or "Also hurts" (it fails in at least one; they are
  listed). Precised: if T1 fails, the outcome is reported first and T2 is read only in the configurations where T1's
  first clause holds.

Code test: seed 99 at k = 256 on the three data sets, the five arms (no step 0), into
results/2026-11-29_cost_revival_tabular_codetest_seed99/.

Code test [measured], 29 Nov 10:40, code at ea25bc0 (results/2026-11-29_cost_revival_tabular_codetest_seed99/).
Nothing above was changed after it.
  - All 15 runs ended on the Triton backend, finite; the batch law resolved to throughput everywhere.
  - C_none and R_none are identical.
  - At this single seed, cost-based revival lowers the test MSE against no revival on Shuttle (0.397 against 0.949)
    and KDD (1.68 against 8.71), and raises it on Covertype (22.2 against 3.28). Not evidence: one seed.

Run:  python at_scale/cost_revival_tabular.py --profile codetest
      python at_scale/cost_revival_tabular.py --profile main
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
import uci_data                                                               # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

PIN = '6074b69e98a736f5be370c69043b346370a1b3be'
COPY = os.path.join(ROOT, 'third_party', 'faiss_e_means_' + PIN[:8])
torch.backends.cuda.matmul.allow_tf32 = False
T = 2
CONFIGS = dict(main=dict(shuttle=(256, 1024), kddcup99=(256, 1024, 4096), covertype=(256, 1024, 4096)),
               codetest=dict(shuttle=(256,), kddcup99=(256,), covertype=(256,)))[args.profile]
SEEDS = [1, 2, 3, 4, 5] if args.profile == 'main' else [99]
ARMS = [('C_cost', 'pinned', None), ('C_mass', 'pinned', 0.1), ('C_none', 'pinned', 0.0),
        ('R_mass', 'release', 0.1), ('R_none', 'release', 0.0)]
REPEAT_TOL = 0.0013


def git(*a):
    return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()


def main():
    out = os.path.join(ROOT, 'results', '2026-11-29_cost_revival_tabular' +
                       ('_codetest_seed99' if args.profile == 'codetest' else ''))
    if os.path.exists(out):
        sys.exit(f"{out} exists (rule 4)")
    for line in open(os.path.join(COPY, 'MANIFEST.sha256')):
        h, rel = line.split(None, 1)
        assert hashlib.sha256(open(os.path.join(COPY, rel.strip()), 'rb').read()).hexdigest() == h, rel
    sys.path.insert(0, COPY)
    import e_means as pinned                                                  # noqa: E402
    from faiss.contrib.e_means import Emeans as RelEmeans                     # noqa: E402
    classes = dict(pinned=pinned.Emeans, release=RelEmeans)
    stored = {}
    for line in open(os.path.join(ROOT, 'results', '2026-11-23_sn_negative', 'runs.jsonl')):
        r = json.loads(line)
        stored[(r['dataset'], r['k'], r['arm'], r['seed'])] = r
    data = {nm: uci_data.load(nm) for nm in CONFIGS}
    dev = torch.device('cuda')
    os.makedirs(out)
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(out))
    os.makedirs(cdir, exist_ok=True)
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/cost_revival_tabular.py', profile=args.profile, T=T, seeds=SEEDS,
                configs={k: list(v) for k, v in CONFIGS.items()}, arms=[a[0] for a in ARMS], pinned_commit=PIN,
                data={nm: d['info'] for nm, d in data.items()},
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, torch_cuda=torch.version.cuda, triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')))
    with open(os.path.join(out, 'meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k != 'data'}), flush=True)
    starts_all, step0 = {}, {}
    for nm, ks in CONFIGS.items():
        x = torch.from_numpy(data[nm]['train']).to(dev)
        xn = (x * x).sum(1)
        te = torch.from_numpy(data[nm]['test']).to(dev)
        sets = {'test': (te, (te * te).sum(1))}
        N, d = x.shape
        for K in ks:
            starts = {s: torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(s), device=dev)[:K]
                      for s in SEEDS}
            for s in SEEDS:
                starts_all[f'{nm}_k{K}_seed{s}'] = starts[s].cpu().numpy()
            if args.profile == 'main' and K == ks[0]:
                C, _ = gd.run(x, xn, x[starts[1]].clone(), 1, T, mode='epoch_own', rule='nearest', tau=0.0,
                              check=gd.CHECK)
                sc = gd.score_sets(x, xn, sets, C)
                r = stored[(nm, K, 'L_norev', 1)]
                dt = 100 * (sc['train_mse'] / r['train_mse'] - 1)
                dte = 100 * (sc['test_mse_test'] / r['test_mse_test'] - 1)
                ok = abs(dt) <= REPEAT_TOL and abs(dte) <= REPEAT_TOL and sc['final']['starved'] == r['final']['starved']
                step0[nm] = dict(k=K, diff_train_pct=dt, diff_test_pct=dte, starved=sc['final']['starved'],
                                 stored_starved=r['final']['starved'], passed=ok)
                print(f"step 0 {nm} k={K}: L_norev seed 1 rerun train {dt:+.6f} %, test {dte:+.6f} %, starved "
                      f"{sc['final']['starved']} vs {r['final']['starved']} -> {'PASS' if ok else 'FAIL'}", flush=True)
                if not ok:
                    with open(os.path.join(out, 'step0_starts.json'), 'x') as f:
                        json.dump(step0, f, indent=1)
                    sys.exit(f"step 0 failed on {nm}: nothing else is run")
            for seed in SEEDS:
                for name, which, tau in ARMS:
                    kw = dict(nepochs=T, batch_law='throughput', seed=seed)
                    if tau is not None:
                        kw['unused_threshold'] = tau
                    m = classes[which](d, K, **kw)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    C, _ = m.train(x, init_centroids=x[starts[seed]].clone())
                    torch.cuda.synchronize()
                    t_fit = time.perf_counter() - t0
                    C = C.detach().float().contiguous()
                    rc = m.recipe
                    rec = dict(dataset=nm, k=K, variant=name, code=which, seed=seed, n=N, d=d,
                               unused_threshold_requested=tau, unused_threshold_resolved=rc.get('unused_threshold'),
                               batch_law=rc.get('batch_law'), batch_size=rc.get('batch_size'), alpha0=rc.get('alpha0'),
                               total_steps=rc.get('total_steps'), assignment_backend=rc.get('assignment_backend'),
                               closing_handover=rc.get('closing_handover'), revivals=int(m.n_splits),
                               fit_s=round(t_fit, 2))
                    assert (tau is None) == (rec['unused_threshold_resolved'] is None), rec
                    assert rec['batch_law'] == 'throughput', rec
                    sc = gd.score_sets(x, xn, sets, C)
                    rec.update(train_mse=sc['train_mse'], test_mse_test=sc['test_mse_test'], final=sc['final'],
                               finite=bool(torch.isfinite(C).all()))
                    np.save(os.path.join(cdir, f"{nm}_k{K}_{name}_seed{seed}.npy"), C.cpu().numpy())
                    with open(os.path.join(out, 'runs.jsonl'), 'a') as f:
                        f.write(json.dumps(rec) + '\n')
                    print(f"{nm:<9} k={K:<5} seed {seed} {name:<7} tau {str(rec['unused_threshold_resolved']):<5} "
                          f"revivals {rec['revivals']:>6} starved {sc['final']['starved']:>5} train {sc['train_mse']:.5f} "
                          f"test {sc['test_mse_test']:.5f} fit {t_fit:4.1f}s {rec['assignment_backend']}", flush=True)
                    del m, C
        del x, xn, te, sets
        torch.cuda.empty_cache()
    np.savez(os.path.join(out, 'starts.npz'), **starts_all)
    if step0:
        with open(os.path.join(out, 'step0_starts.json'), 'x') as f:
            json.dump(step0, f, indent=1)


if __name__ == '__main__':
    main()
