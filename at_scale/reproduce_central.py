"""Independent check of the central comparison, for a colleague (block 5 of the session of 24 Nov 2026).

Runs seed 1 of three arms at the paper's setting and compares them with the stored runs. Written on 24 Nov 2026.
Started by ./reproduce_central.sh, which checks the environment and the data first.

Setting (as S-H, block 2 and D1). DEEP1M: the first 10^6 rows of Deep1B (at_scale/deep_data.py checks the authors'
fingerprints). k = 16,384, T = 3, the laws' recipe (batch_law "throughput": B = 65,536, alpha0 0.360899, 48 updates).
The authors' QuantizedEmeans of faiss 1.16.0 in FP32, driven batch by batch by at_scale/gpu_driver.py in mode
'epoch_own'. The start of seed 1 is read from results/2026-11-22_baselines_cpu/starts.npz: the rows the laptop's GPU
drew, so another GPU uses the same start. Another GPU draws different rows from the same seed; D0 found this on the
A100.

Arms:
  lloyd25  Lloyd's algorithm, 25 iterations (gpu_driver.lloyd)
  L_norev  nearest-centroid assignment, the e-means update, revival off (unused_threshold 0)
  H_norev  the weighted rule w_j = m_j / (m_j + 1), m_j the Kish effective size, revival off
Measured: train MSE (10^6 rows), test MSE on the paper's 5,000 rows and on the 100,000 auxiliary rows, and the number
of starved clusters (below 5 % of the mean size, at most 3 rows) in an exact assignment of the training rows.

References: the stored runs of seed 1 with the same start.
  laptop  RTX 3050 Ti: lloyd25 and H_norev from results/2026-11-22_sh_decompose/runs.jsonl; L_norev from
          results/2026-11-22_sh_paper/runs.jsonl, which has no auxiliary rows.
  A100    results/2026-11-23_dgx_d1/runs.part*.jsonl, laptop starts, all three test sets.
The script reads them from those files.

Tolerances: twice the largest per-seed difference between the A100 and the laptop over seeds 1-5 (D1 against S-H and
block 2, same starts), rounded up. They were computed on 24 Nov from the same files. The largest differences:
  lloyd25   train 0.0005 %, paper 0.0108 %, aux 0.0041 %, starved 1 cluster
  L_norev   train 0.0521 %, paper 0.1202 %, starved 102 clusters (aux: no laptop value; H_norev's 0.0822 % is used)
  H_norev   train 0.0177 %, paper 0.2522 %, aux 0.0822 %, starved 0
On the same machine the arms repeat far closer: within 0.0013 % per seed (results/2026-11-23_repeatability/).
Between machines, roundoff parts the mini-batch trajectories; the paper's 5,000 test rows are the noisiest measure.
A result within tolerance of the laptop's run counts as PASS. The A100 difference is printed beside it.

The central claims, which do not depend on the machine (a run of any GPU should meet them):
  C1  L_norev ends with at least 25 % of the clusters starved (seed 1: 28.26 % on the laptop, 28.56 % on the A100).
  C2  H_norev ends with fewer than 0.1 % starved (both machines: 0).
  C3  H_norev's train MSE is at least 0.6 % below lloyd25's (laptop: -0.717 %).
  C4  L_norev's train MSE is at least 2 % above lloyd25's (laptop: +2.56 %).

Run:  python at_scale/reproduce_central.py [--out DIR]     (DIR must not exist; default results/<date>_reproduce_central)
Time: about 5 minutes on the laptop's RTX 3050 Ti (lloyd25 about 95 s, each other arm about 60 s, plus scoring).
"""
import argparse
import datetime
import glob
import json
import os
import platform
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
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

torch.backends.cuda.matmul.allow_tf32 = False
N, K, T, SEED = 1_000_000, 16_384, 3, 1
ARMS = {'lloyd25': None, 'L_norev': ('nearest', 0.0), 'H_norev': ('hartigan_kish', 0.0)}
TOL = {  # percent for the errors, clusters for starved
    'lloyd25': dict(train=0.002, paper=0.03, aux=0.01, starved=5),
    'L_norev': dict(train=0.11, paper=0.25, aux=0.17, starved=210),
    'H_norev': dict(train=0.04, paper=0.51, aux=0.17, starved=16),
}


def stored(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        for line in open(f):
            r = json.loads(line)
            out[(r['variant'], r['seed'])] = (r, os.path.relpath(f, ROOT))
    return out


def references():
    shd, shp = stored('results/2026-11-22_sh_decompose/runs.jsonl'), stored('results/2026-11-22_sh_paper/runs.jsonl')
    d1 = stored('results/2026-11-23_dgx_d1/runs.part*.jsonl')
    ref = {}
    for arm in ARMS:
        if (arm, SEED) in shd:
            r, f = shd[(arm, SEED)]
            lap = dict(train=r['train_mse'], paper=r['test_mse_paper'], aux=r['test_mse_aux'], starved=r['final']['starved'])
        else:
            r, f = shp[(arm, SEED)]
            lap = dict(train=r['train_mse'], paper=r['test_mse'], aux=None, starved=r['final']['starved'])
        a, fa = d1[(arm, SEED)]
        ref[arm] = dict(laptop=lap, laptop_file=f, a100=dict(train=a['train_mse'], paper=a['test_mse_paper'],
                        aux=a['test_mse_aux'], starved=a['final']['starved']), a100_file=fa)
    return ref


def main():
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_reproduce_central")
    if os.path.exists(out):
        sys.exit(f"{out} exists: choose another --out (stored results are never overwritten)")
    check = deep_data.check()
    assert all(check.values()), f"DEEP1M does not match the paper's fingerprints: {check}"
    X, Xte = deep_data.load(N, verify=False)
    Xaux = deep_data.load_aux()
    starts = np.load(os.path.join(ROOT, 'results', '2026-11-22_baselines_cpu', 'starts.npz'))[f'seed{SEED}']
    assert starts.shape == (K,)
    ref = references()
    dev = torch.device('cuda')
    xg = torch.from_numpy(np.ascontiguousarray(X)).to(dev)
    xn = (xg * xg).sum(1)
    sets = {}
    for name, arr in (('paper', Xte), ('aux', Xaux)):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
        sets[name] = (t, (t * t).sum(1))
    c0 = xg[torch.from_numpy(starts).to(dev)].clone()
    os.makedirs(out)
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/reproduce_central.py', started=datetime.datetime.now().isoformat(timespec='seconds'),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB", fingerprints=check,
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              torch=torch.__version__, torch_cuda=torch.version.cuda), tolerances=TOL)
    res = {}
    for arm, spec in ARMS.items():
        t0 = time.perf_counter()
        if spec is None:
            C = gd.lloyd(xg, xn, c0, 25)
        else:
            C, _ = gd.run(xg, xn, c0, SEED, T, mode='epoch_own', rule=spec[0], tau=spec[1], check=gd.CHECK)
        sc = gd.score_sets(xg, xn, sets, C)
        res[arm] = dict(train=sc['train_mse'], paper=sc['test_mse_paper'], aux=sc['test_mse_aux'],
                        starved=sc['final']['starved'], seconds=round(time.perf_counter() - t0, 1))
        print(f"{arm:<8} train {res[arm]['train']:.6f}  paper {res[arm]['paper']:.6f}  aux {res[arm]['aux']:.6f}  "
              f"starved {res[arm]['starved']:>5}  ({res[arm]['seconds']} s)", flush=True)
        del C
        torch.cuda.empty_cache()
    lines, ok_all = [], True
    lines.append(f"Reproduction of seed 1 on {meta['gpu']} (faiss {faiss.__version__}, torch {torch.__version__})")
    lines.append(f"{'arm':<8} {'measure':<8} {'this run':>10} {'laptop':>10} {'diff':>9} {'tol':>7} {'':>4}  {'A100':>10} {'diff':>9}")
    for arm in ARMS:
        for m in ('train', 'paper', 'aux', 'starved'):
            v, lap, a = res[arm][m], ref[arm]['laptop'][m], ref[arm]['a100'][m]
            base = lap if lap is not None else a
            if m == 'starved':
                d, da, unit = v - base, v - a, ''
            else:
                d, da, unit = 100 * (v / base - 1), 100 * (v / a - 1), '%'
            ok = abs(d) <= TOL[arm][m]
            ok_all &= ok
            fmt = (lambda x: f"{x:>10d}") if m == 'starved' else (lambda x: f"{x:>10.6f}")
            lines.append(f"{arm:<8} {m:<8} {fmt(v)} {fmt(base)}{'*' if lap is None else ' '}{d:>+8.4f}{unit} "
                         f"{TOL[arm][m]:>6}{unit} {'ok' if ok else 'OUT':>4}  {fmt(a)} {da:>+8.4f}{unit}")
    lines.append("(* no laptop value: compared with the A100's run)")
    c = {
        'C1 L_norev starves >= 25 %': 100 * res['L_norev']['starved'] / K >= 25,
        'C2 H_norev starves < 0.1 %': 100 * res['H_norev']['starved'] / K < 0.1,
        'C3 H_norev train >= 0.6 % below lloyd25': 100 * (res['H_norev']['train'] / res['lloyd25']['train'] - 1) <= -0.6,
        'C4 L_norev train >= 2 % above lloyd25': 100 * (res['L_norev']['train'] / res['lloyd25']['train'] - 1) >= 2,
    }
    for name, ok in c.items():
        lines.append(f"{name}: {'HOLDS' if ok else 'FAILS'}")
    lines.append(f"Numbers within tolerance of the laptop's runs: {'PASS' if ok_all else 'FAIL'}; "
                 f"central claims: {'PASS' if all(c.values()) else 'FAIL'}")
    text = '\n'.join(lines) + '\n'
    print(text)
    with open(os.path.join(out, 'result.json'), 'x') as f:
        json.dump(dict(meta=meta, results=res, references=ref, claims=c, within_tolerance=ok_all), f, indent=1)
    with open(os.path.join(out, 'report.txt'), 'x') as f:
        f.write(text)
    sys.exit(0 if all(c.values()) else 1)


if __name__ == '__main__':
    main()
