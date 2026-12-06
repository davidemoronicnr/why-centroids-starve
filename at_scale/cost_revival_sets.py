"""Block 1 of the brief of 29 Nov 2026: the library's cost-based revival on SPACEV-1M and SIFT1M.

Settings and predictions written on 29 Nov 2026 before 10:30 (commit 3c4d0f6), before the code test. [Time corrected
on 29 Nov at 11:30 from the commit, text only: it said "about 10:45".] The predictions are Davide's
(brief of 29 Nov, block 1). Two points were made precise here before the code test (marked "precised").

Why. The paper compares the weighted rule with the library's new default on DEEP1M only (Section 4.7, Table 6).

Protocol: that of at_scale/cost_revival.py (block 2 of 24 Nov), on the further sets of at_scale/second_data.py.
- Arms, each through the library's own train(), with nothing wrapped or replaced:
  C_cost  the pinned Emeans (third_party/faiss_e_means_6074b69e, checked against MANIFEST.sha256), unused_threshold
          omitted: cost-based revival
  C_mass  pinned, 0.1
  C_none  pinned, 0
  R_mass  faiss.contrib.e_means.Emeans of the installed release 1.16.0, 0.1
  R_none  release, 0
- Each is Emeans(d, 16384, nepochs=3, batch_law="throughput", seed=s[, unused_threshold=u])
  .train(x, init_centroids=start), with x a float32 CUDA tensor. Laptop GPU; seeds 1-5.
- The pinned copy stays at 6074b69e (the brief). Block 0 records that Faiss's main changed cost-based revival on
  25 Nov (pull request 5975); these runs are of the earlier rule, as on DEEP1M.

Starts. results/2026-11-24_second_set_<data>/ stored only the first four row indices of each start
(start_rows_head). Those starts were drawn as torch.randperm(10^6, generator=CUDA generator seeded s)[:16384] on this
GPU, so they are regenerated the same way. Step 0 of the script checks, before any arm runs:
- for every seed, that the first four indices equal the stored start_rows_head;
- that seed 1 of L_norev, rerun through gpu_driver.run (mode epoch_own, nearest, tau 0: the code path of the stored
  run), gives the stored train MSE, held-out MSE and starved count. Precised: "as stored" means within the
  same-machine repeatability of a run without revival, 0.0013 % (results/2026-11-23_repeatability) and the same
  starved count.
The row indices are stored in starts.npz of the new folder. If step 0 fails, the script stops before the arms.

Measured per run:
- train MSE (10^6 rows) and held-out MSE (the 100,000 rows of second_data), by gpu_driver.score_sets;
- starved clusters at the end (gpu_driver.sizes);
- revivals (n_splits); the resolved recipe; wall-clock.

Stored references, same starts: lloyd25, L_rev, L_norev, H_norev of results/2026-11-24_second_set_<data>/runs.jsonl.

Predictions (Davide's; medians over the five seeds, per set):
  S1  the gate.
      - C_none and R_none agree in train MSE to 1e-6 relative in every seed.
      - Both are within 0.11 % in train MSE and 210 starved clusters of the stored L_norev in every seed.
      These are DEEP's tolerances, taken over because no second machine ran these sets; the analysis says so.
  S2  C_cost revives more than 3,000 clusters per run and ends with under 0.5 % starved.
  S3  C_cost ends below R_mass and below the stored L_rev in training error in every seed.
  S4  against the stored H_norev, paired by start, C_cost is lower by 0 to 0.3 % in training error and by 0 to 0.3 %
      on the held-out rows (DEEP1M gave 0.15 and 0.20). Read as: the median of the per-seed differences
      C_cost / H_norev - 1 lies in [-0.3, 0] %, for each of the two errors.
  Decision for the paper.
  - "Stop": S1 fails on a set. C_cost is not read on that set; reported first.
  - "Extends": S2 and S4 hold on both sets.
  - "Mixed": on a set, H_norev is at or below C_cost on the held-out rows in the median. The paper names the set.
  - Precised: if S1 holds and neither "Extends" nor "Mixed" applies, the outcome is "neither", with the predictions
    that failed listed.

Code test: seed 99 at the reduced configuration (n = 250,000, the first training rows; k = 4,096; start =
torch.randperm(n) of a CUDA generator seeded 99, first k rows), the five arms, on both sets, into
results/2026-11-29_cost_revival_sets_codetest_seed99/. Step 0 is not run there (no stored reference at that size).

Code test [measured], 29 Nov at about 10:30 (between commits 3c4d0f6 and da7ff50; it said "about 10:55" until 11:30),
code at 3c4d0f6. Analysis of both sets in
results/2026-11-29_cost_revival_spacev_codetest_seed99/analysis_both_sets.txt. Nothing above was changed after it.
  - All ten runs ended on the Triton backend, finite. Fits took 0.1-9.7 s (the first fit compiles kernels).
  - C_none and R_none are identical on both sets.
  - C_cost has the lowest training error of the five arms on both sets (spacev 7596.73, sift1m 43315.3).

Run:  python at_scale/cost_revival_sets.py --profile codetest
      python at_scale/cost_revival_sets.py --profile main       (both sets, one folder per set)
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
ap.add_argument('--data', nargs='*', default=['spacev', 'sift1m'])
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

PIN = '6074b69e98a736f5be370c69043b346370a1b3be'
COPY = os.path.join(ROOT, 'third_party', 'faiss_e_means_' + PIN[:8])
torch.backends.cuda.matmul.allow_tf32 = False
T = 3
PROFILES = dict(codetest=dict(n=250_000, k=4_096, seeds=[99]), main=dict(n=1_000_000, k=16_384, seeds=[1, 2, 3, 4, 5]))
P = PROFILES[args.profile]
N, K = P['n'], P['k']
ARMS = [('C_cost', 'pinned', None), ('C_mass', 'pinned', 0.1), ('C_none', 'pinned', 0.0),
        ('R_mass', 'release', 0.1), ('R_none', 'release', 0.0)]
REPEAT_TOL = 0.0013     # %, same-machine repeatability of a run without revival


def check_copy():
    bad = []
    for line in open(os.path.join(COPY, 'MANIFEST.sha256')):
        h, rel = line.split(None, 1)
        if hashlib.sha256(open(os.path.join(COPY, rel.strip()), 'rb').read()).hexdigest() != h:
            bad.append(rel.strip())
    assert not bad, f"files of the pinned copy changed: {bad}"


def git(*a):
    return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()


def stored(data):
    out = {}
    for line in open(os.path.join(ROOT, 'results', f'2026-11-24_second_set_{data}', 'runs.jsonl')):
        r = json.loads(line)
        out[(r['variant'], r['seed'])] = r
    return out


def step0(data, xg, xn, sets, starts, out):
    """The regenerated starts against the stored ones; seed 1 of L_norev rerun on its stored code path."""
    ref = stored(data)
    heads = {s: [int(v) for v in starts[s][:4].cpu()] for s in P['seeds']}
    head_ok = {s: heads[s] == ref[('L_norev', s)]['start_rows_head'] for s in P['seeds']}
    C, rec = gd.run(xg, xn, xg[starts[1]].clone(), 1, T, mode='epoch_own', rule='nearest', tau=0.0, check=gd.CHECK)
    sc = gd.score_sets(xg, xn, sets, C)
    r = ref[('L_norev', 1)]
    d_train = 100 * (sc['train_mse'] / r['train_mse'] - 1)
    d_aux = 100 * (sc['test_mse_aux'] / r['test_mse_aux'] - 1)
    res = dict(heads=heads, head_matches=head_ok, rerun=dict(train=sc['train_mse'], aux=sc['test_mse_aux'],
               starved=sc['final']['starved']), stored=dict(train=r['train_mse'], aux=r['test_mse_aux'],
               starved=r['final']['starved']), diff_train_pct=d_train, diff_aux_pct=d_aux)
    res['pass'] = (all(head_ok.values()) and abs(d_train) <= REPEAT_TOL and abs(d_aux) <= REPEAT_TOL
                   and sc['final']['starved'] == r['final']['starved'])
    with open(os.path.join(out, 'step0_starts.json'), 'x') as f:
        json.dump(res, f, indent=1)
    print(f"step 0 {data}: heads match {all(head_ok.values())}; L_norev seed 1 rerun train {d_train:+.6f} %, "
          f"aux {d_aux:+.6f} %, starved {sc['final']['starved']} vs {r['final']['starved']} -> "
          f"{'PASS' if res['pass'] else 'FAIL'}", flush=True)
    return res['pass']


def run_set(data, classes):
    out = os.path.join(ROOT, 'results', f"2026-11-29_cost_revival_{data}" +
                       ('_codetest_seed99' if args.profile == 'codetest' else ''))
    if os.path.exists(out):
        sys.exit(f"{out} exists: stored results are not overwritten (rule 4)")
    check = second_data.check(data)
    assert all(check.values()), check
    X, H = second_data.load(data, N, verify=False)
    dev = torch.device('cuda')
    xg = torch.from_numpy(X).to(dev)
    xn = (xg * xg).sum(1)
    ht = torch.from_numpy(H).to(dev)
    sets = {'aux': (ht, (ht * ht).sum(1))}
    starts = {s: torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(s), device=dev)[:K]
              for s in P['seeds']}
    os.makedirs(out)
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(out))
    os.makedirs(cdir, exist_ok=True)
    np.savez(os.path.join(out, 'starts.npz'), **{f'seed{s}': starts[s].cpu().numpy() for s in P['seeds']})
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/cost_revival_sets.py', data=data, profile=args.profile, n=N, k=K, T=T,
                seeds=P['seeds'], arms=[a[0] for a in ARMS], pinned_commit=PIN, n_heldout=int(len(H)),
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB", data_check=check,
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, torch_cuda=torch.version.cuda, triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')))
    with open(os.path.join(out, 'meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), flush=True)
    if args.profile == 'main' and not step0(data, xg, xn, sets, starts, out):
        sys.exit(f"step 0 failed on {data}: the starts or the stored run do not reproduce; nothing else is run")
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
                       alpha0=r.get('alpha0'), total_steps=r.get('total_steps'), batch_law=r.get('batch_law'),
                       assignment_backend=r.get('assignment_backend'), closing_handover=r.get('closing_handover'),
                       revivals=int(m.n_splits), fit_s=round(t_fit, 2))
            assert (tau is None) == (rec['unused_threshold_resolved'] is None), rec
            sc = gd.score_sets(xg, xn, sets, C)
            rec.update(train_mse=sc['train_mse'], test_mse_aux=sc['test_mse_aux'], final=sc['final'],
                       finite=bool(torch.isfinite(C).all()))
            path = os.path.join(cdir, f"{name}_seed{seed}.npy")
            if os.path.exists(path):
                sys.exit(f"{path} exists and is not overwritten")
            np.save(path, C.cpu().numpy())
            rec['centroids'] = os.path.relpath(path, ROOT)
            with open(os.path.join(out, 'runs.jsonl'), 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f"{data} seed {seed} {name:<7} tau {str(rec['unused_threshold_resolved']):<5} revivals "
                  f"{rec['revivals']:>6} starved {sc['final']['starved']:>5} train {sc['train_mse']:.6g} "
                  f"aux {sc['test_mse_aux']:.6g} fit {t_fit:5.1f}s", flush=True)
            del m, C
            torch.cuda.empty_cache()
    del xg, xn, ht, sets
    torch.cuda.empty_cache()


def main():
    check_copy()
    sys.path.insert(0, COPY)
    import e_means as pinned                                                  # noqa: E402
    assert os.path.dirname(pinned.__file__) == os.path.join(COPY, 'e_means')
    from faiss.contrib.e_means import Emeans as RelEmeans                     # noqa: E402
    classes = dict(pinned=pinned.Emeans, release=RelEmeans)
    for data in args.data:
        run_set(data, classes)


if __name__ == '__main__':
    main()
