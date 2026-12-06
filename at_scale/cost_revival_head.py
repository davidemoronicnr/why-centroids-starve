"""Step 3 of the brief of 29 Nov 2026, afternoon (Davide: "head rule yes"): cost-based revival with the rule of
Faiss pull request 5975, at the head of Faiss's main branch (b14b3d69), on the starts of the earlier runs.

Settings and predictions written on 29 Nov 2026, begun at 16:32 CET by the clock, and committed before the code test
(the commit records the time). The predictions and the decision are Davide's (the brief pasted in the session, step 3). Points made precise here before the code test are marked "precised";
additions by Claude Code are marked "added".

Why. All our runs of cost-based revival use the rule of commit 6074b69e: every candidate whose removal cost is below
0.3 times the median moves, cheapest first. On 25 Nov the main branch added a condition (pull request 5975, commit
0c0f2036): a pair (donor, candidate) moves only if the donor's split gain (2/pi)|U| exceeds the candidate's removal
cost (a cost <= 0 always pays), and the cost-ordered list moves up to the first pair that does not pay. The pull
request reports that on real data the results are identical in most runs and never more than 0.19 % away.

Code
- Head: third_party/faiss_e_means_b14b3d69/e_means, commit b14b3d693161c7b1cbc5f2e398c8234b42b04c8b (25 Nov), checked
  against its MANIFEST.sha256. Between 6074b69e and b14b3d69 three commits touch contrib/e_means: #5958 (assignment
  under ambient autocast; there is none here), #5975 (the rule) and #5987 (closing with input of non-unit inner
  stride; our tensors are contiguous). Only #5975 is expected to change these runs.
- Pinned: third_party/faiss_e_means_6074b69e/e_means, as in at_scale/cost_revival.py, cost_revival_sets.py and
  cost_revival_tabular.py, checked against its manifest.
- The two copies are loaded side by side as packages e_means_b14b3d69 and e_means_6074b69e (load_copy: importlib,
  from their folders; the relative imports inside a copy resolve to that copy).
- Every run, as in the three earlier scripts: Emeans(d, k, nepochs=T, batch_law="throughput", seed=s
  [, unused_threshold=0]).train(x, init_centroids=start), x a float32 CUDA tensor, nothing wrapped or replaced.

Arms
  C_cost_head  head, unused_threshold omitted: cost-based revival with the rule of 5975
  C_none_head  head, unused_threshold 0: no revival
  C_cost_rep   pinned 6074b69e, unused_threshold omitted: the stored arm C_cost run again. Added: the same-code
               repeatability of cost-based revival, so that a difference from C_cost can be told from run-to-run
               noise. It enters no prediction and no decision.

Configurations, starts and stored references (those of the runs that gave C_cost and C_none). Seeds 1-5, laptop GPU.
  DEEP1M     n = 10^6, k = 16,384, T = 3. Starts results/2026-11-22_baselines_cpu/starts.npz. Errors: train, paper
             (5,000 rows), aux (100,000 rows). C_cost, C_none: results/2026-11-24_cost_revival/runs.jsonl; H_norev:
             results/2026-11-22_sh_decompose/runs.jsonl.
  SPACEV-1M, SIFT1M  n = 10^6, k = 16,384, T = 3. Starts results/2026-11-29_cost_revival_<set>/starts.npz. Errors:
             train, held-out (100,000 rows; field test_mse_aux). C_cost, C_none: the runs.jsonl of the same folder;
             H_norev: results/2026-11-24_second_set_<set>/runs.jsonl.
  tabular    Shuttle k = 256, 1,024; KDD Cup 99 and Covertype k = 256, 1,024, 4,096; T = 2. Starts
             results/2026-11-29_cost_revival_tabular/starts.npz. Errors: train, test (field test_mse_test). C_cost,
             C_none: the runs.jsonl of the same folder.
  Precised: "held-out error" on DEEP1M means the auxiliary rows (as K4 of 24 Nov and Table 6); the paper's 5,000 rows
  are reported. Scores by gpu_driver.score_sets, starved counts by its sizes, revivals = n_splits.

Predictions (Davide's)
  G   The gate: C_none_head equals the stored C_none in train MSE to 1e-6 relative. Precised: in every seed and
      configuration; where it fails, C_cost_head is not read in that configuration and the failure is reported first.
  P1  On DEEP1M, SPACEV-1M and SIFT1M, C_cost_head is within 0.19 % of the stored C_cost in train and held-out error
      in every seed: |C_cost_head / C_cost - 1| <= 0.19 %, per seed, for both errors.
  On the tabular sets no direction is predicted.
Reported per configuration (median over the seeds of the paired differences, and their range): C_cost_head against
C_none_head, against C_cost, and on the embedding sets against the stored H_norev; revivals and starved counts;
C_cost_rep against C_cost.
Decision for the paper
  - "Same": P1 holds on the three embedding sets, and on each of them the median difference against H_norev has the
    same sign for C_cost_head as for C_cost (precised: in train and in held-out error).
  - Otherwise the outcome names what changes: the sets and errors where P1 fails, and the signs that flip.
  - Tabular: for each data set and k, whether C_cost_head's test error rises or falls against C_none_head (median of
    the paired differences), beside the direction of the stored C_cost against C_none.

Code test: seed 99 at the reduced configuration (embedding sets: the first 250,000 training rows, k = 4,096; tabular:
k = 256), the three arms, start = the first k rows of torch.randperm(n) of a CUDA generator seeded 99 (checked
against the starts.npz of the stored code tests where they exist), against the stored code tests
results/2026-11-24_cost_revival_codetest_seed99, results/2026-11-29_cost_revival_<set>_codetest_seed99 and
results/2026-11-29_cost_revival_tabular_codetest_seed99 (gate and C_cost_rep; nothing is predicted there), into
results/2026-11-29_cost_revival_head_codetest_seed99/.

Code test [measured], 29 Nov 2026, code at d7b7f0d (results/2026-11-29_cost_revival_head_codetest_seed99/, analysis.txt
by at_scale/cost_revival_head_analyse.py, written after it). Nothing above was changed after it.
  - All 18 runs ended on the Triton backend, finite; the regenerated starts equal the stored ones.
  - G: C_none_head equals the stored C_none exactly (0.0e+00) in all six configurations.
  - C_cost_rep equals the stored C_cost exactly (errors and revival counts) in all six: cost-based revival through
    train() repeats bit for bit on this GPU.
  - C_cost_head equals C_cost exactly on DEEP1M, SPACEV-1M, SIFT1M, Shuttle and Covertype; on KDD Cup 99 it makes 352
    moves instead of 395, +0.28 % in train and +9.9 % in test error. One seed at the reduced size: not evidence.

Run:  python at_scale/cost_revival_head.py --profile codetest
      python at_scale/cost_revival_head.py --profile main
"""
import argparse
import datetime
import hashlib
import importlib.util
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
import deep_data                                                              # noqa: E402
import second_data                                                            # noqa: E402
import uci_data                                                               # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

HEAD = 'b14b3d693161c7b1cbc5f2e398c8234b42b04c8b'
PIN = '6074b69e98a736f5be370c69043b346370a1b3be'
torch.backends.cuda.matmul.allow_tf32 = False
MAIN = args.profile == 'main'
SEEDS = [1, 2, 3, 4, 5] if MAIN else [99]
ARMS = [('C_none_head', 'head', 0.0), ('C_cost_head', 'head', None), ('C_cost_rep', 'pinned', None)]
TABULAR = (dict(shuttle=(256, 1024), kddcup99=(256, 1024, 4096), covertype=(256, 1024, 4096)) if MAIN
           else dict(shuttle=(256,), kddcup99=(256,), covertype=(256,)))
N_EMB, K_EMB = (1_000_000, 16_384) if MAIN else (250_000, 4_096)
SUFFIX = '' if MAIN else '_codetest_seed99'


def git(*a):
    return subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()


def load_copy(commit):
    """The copy of contrib/e_means at `commit` as a package named e_means_<commit[:8]>, after its manifest check."""
    folder = os.path.join(ROOT, 'third_party', 'faiss_e_means_' + commit[:8])
    for line in open(os.path.join(folder, 'MANIFEST.sha256')):
        h, rel = line.split(None, 1)
        assert hashlib.sha256(open(os.path.join(folder, rel.strip()), 'rb').read()).hexdigest() == h, rel
    name = 'e_means_' + commit[:8]
    pkg = os.path.join(folder, 'e_means')
    spec = importlib.util.spec_from_file_location(name, os.path.join(pkg, '__init__.py'),
                                                  submodule_search_locations=[pkg])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    assert os.path.dirname(mod.__file__) == pkg
    return mod


def jsonl(path, key):
    return {key(r): r for r in map(json.loads, open(os.path.join(ROOT, path)))}


def cuda_starts(n, k, seeds, dev):
    return {s: torch.randperm(n, generator=torch.Generator(device=dev).manual_seed(s), device=dev)[:k] for s in seeds}


def families(dev):
    """Yield (dataset, k, T, x, sets, starts, stored) one configuration at a time; stored[(variant, seed)] -> record."""
    # DEEP1M
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load(N_EMB, verify=False)
    x = torch.from_numpy(np.array(X, dtype=np.float32)).to(dev)
    sets = {}
    for nm, arr in (('paper', Xte), ('aux', deep_data.load_aux())):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
        sets[nm] = (t, (t * t).sum(1))
    if MAIN:
        st = np.load(os.path.join(ROOT, 'results', '2026-11-22_baselines_cpu', 'starts.npz'))
        starts = {s: torch.from_numpy(st[f'seed{s}']).to(dev) for s in SEEDS}
        stored = jsonl('results/2026-11-24_cost_revival/runs.jsonl', lambda r: (r['variant'], r['seed']))
    else:
        starts = cuda_starts(N_EMB, K_EMB, SEEDS, dev)
        stored = jsonl('results/2026-11-24_cost_revival_codetest_seed99/runs.jsonl', lambda r: (r['variant'], r['seed']))
    yield 'deep1m', K_EMB, 3, x, sets, starts, stored
    del x, sets
    torch.cuda.empty_cache()
    # SPACEV-1M, SIFT1M
    for data in ('spacev', 'sift1m'):
        check = second_data.check(data)
        assert all(check.values()), check
        X, H = second_data.load(data, N_EMB, verify=False)
        x = torch.from_numpy(X).to(dev)
        ht = torch.from_numpy(H).to(dev)
        sets = {'aux': (ht, (ht * ht).sum(1))}
        folder = f'results/2026-11-29_cost_revival_{data}{SUFFIX}'
        st = np.load(os.path.join(ROOT, folder, 'starts.npz'))
        if MAIN:
            starts = {s: torch.from_numpy(st[f'seed{s}']).to(dev) for s in SEEDS}
        else:
            starts = cuda_starts(N_EMB, K_EMB, SEEDS, dev)
            assert all(np.array_equal(starts[s].cpu().numpy(), st[f'seed{s}']) for s in SEEDS), data
        stored = jsonl(f'{folder}/runs.jsonl', lambda r: (r['variant'], r['seed']))
        yield data, K_EMB, 3, x, sets, starts, stored
        del x, ht, sets
        torch.cuda.empty_cache()
    # tabular
    folder = f'results/2026-11-29_cost_revival_tabular{SUFFIX}'
    st = np.load(os.path.join(ROOT, folder, 'starts.npz'))
    allrec = jsonl(f'{folder}/runs.jsonl', lambda r: (r['dataset'], r['k'], r['variant'], r['seed']))
    for nm, ks in TABULAR.items():
        d = uci_data.load(nm)
        x = torch.from_numpy(d['train']).to(dev)
        te = torch.from_numpy(d['test']).to(dev)
        sets = {'test': (te, (te * te).sum(1))}
        for K in ks:
            starts = {s: torch.from_numpy(st[f'{nm}_k{K}_seed{s}']).to(dev) for s in SEEDS}
            if not MAIN:
                regen = cuda_starts(x.shape[0], K, SEEDS, dev)
                assert all(torch.equal(regen[s], starts[s]) for s in SEEDS), (nm, K)
            stored = {(v, s): r for (dn, k, v, s), r in allrec.items() if dn == nm and k == K}
            yield nm, K, 2, x, sets, starts, stored
        del x, te, sets
        torch.cuda.empty_cache()


def main():
    out = os.path.join(ROOT, 'results', '2026-11-29_cost_revival_head' + SUFFIX)
    if os.path.exists(out):
        sys.exit(f"{out} exists: stored results are not overwritten (rule 4)")
    classes = dict(head=load_copy(HEAD).Emeans, pinned=load_copy(PIN).Emeans)
    dev = torch.device('cuda')
    os.makedirs(out)
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(out))
    os.makedirs(cdir, exist_ok=True)
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/cost_revival_head.py', profile=args.profile, seeds=SEEDS,
                arms=[a[0] for a in ARMS], head_commit=HEAD, pinned_commit=PIN,
                embedding=dict(n=N_EMB, k=K_EMB, T=3), tabular={k: list(v) for k, v in TABULAR.items()}, tabular_T=2,
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, torch_cuda=torch.version.cuda, triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')))
    with open(os.path.join(out, 'meta.json'), 'x') as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta), flush=True)
    for data, K, T, x, sets, starts, stored in families(dev):
        xn = (x * x).sum(1)
        n, d = x.shape
        for seed in SEEDS:
            for name, which, tau in ARMS:
                kw = dict(nepochs=T, batch_law='throughput', seed=seed)
                if tau is not None:
                    kw['unused_threshold'] = tau
                m = classes[which](d, K, **kw)
                c0 = x[starts[seed]].clone()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                C, _ = m.train(x, init_centroids=c0)
                torch.cuda.synchronize()
                t_fit = time.perf_counter() - t0
                C = C.detach().float().contiguous()
                rc = m.recipe
                rec = dict(dataset=data, k=K, T=T, variant=name, code=which, seed=seed, n=n, d=d,
                           unused_threshold_requested=tau, unused_threshold_resolved=rc.get('unused_threshold'),
                           batch_law=rc.get('batch_law'), batch_size=rc.get('batch_size'), alpha0=rc.get('alpha0'),
                           total_steps=rc.get('total_steps'), assignment_backend=rc.get('assignment_backend'),
                           closing_handover=rc.get('closing_handover'), revivals=int(m.n_splits),
                           fit_s=round(t_fit, 2))
                assert (tau is None) == (rec['unused_threshold_resolved'] is None), rec
                assert rec['batch_law'] == 'throughput', rec
                ref = stored.get(('C_cost' if name == 'C_cost_rep' else name.replace('_head', ''), seed))
                assert ref is None or (ref['batch_size'], ref['total_steps']) == (rec['batch_size'], rec['total_steps'])
                sc = gd.score_sets(x, xn, sets, C)
                rec.update({k: v for k, v in sc.items()}, finite=bool(torch.isfinite(C).all()))
                path = os.path.join(cdir, f"{data}_k{K}_{name}_seed{seed}.npy")
                if os.path.exists(path):
                    sys.exit(f"{path} exists and is not overwritten")
                np.save(path, C.cpu().numpy())
                rec['centroids'] = os.path.relpath(path, ROOT)
                with open(os.path.join(out, 'runs.jsonl'), 'a') as f:
                    f.write(json.dumps(rec) + '\n')
                errs = ' '.join(f"{k[9:] if k.startswith('test_mse_') else 'train'} {v:.6g}"
                                for k, v in sc.items() if 'mse' in k)
                print(f"{data:<9} k={K:<5} seed {seed} {name:<11} revivals {rec['revivals']:>6} "
                      f"starved {sc['final']['starved']:>5} {errs} fit {t_fit:5.1f}s {rec['assignment_backend']}",
                      flush=True)
                del m, C
                torch.cuda.empty_cache()
        del xn


if __name__ == '__main__':
    main()
