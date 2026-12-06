"""The two optional modes of tier 3 of verify.py: all five seeds on DEEP1M, and the further sets (29 Nov 2026).

Written before its first run. reproduce_central.py (seed 1 on DEEP1M) is left as it is; this file reruns the same
three arms (lloyd25, L_norev, H_norev) through at_scale/gpu_driver.py, mode epoch_own, k = 16,384, T = 3, the laws'
recipe, for other seeds or data sets, and compares them with the stored laptop runs of the same starts.

  --data deep    seeds 1-5; starts results/2026-11-22_baselines_cpu/starts.npz; references as in reproduce_central.py:
                 lloyd25 and H_norev of results/2026-11-22_sh_decompose, L_norev of results/2026-11-22_sh_paper (its
                 auxiliary-row error from the A100's results/2026-11-23_dgx_d1, as there). Test sets: the paper's 5,000
                 rows and the 100,000 auxiliary rows.
  --data spacev, sift1m
                 seeds 1-5; starts results/2026-11-29_cost_revival_<data>/starts.npz (regenerated on 29 Nov and checked
                 against the stored runs: step0_starts.json there); references lloyd25, L_norev, H_norev of
                 results/2026-11-24_second_set_<data>. Test set: the 100,000 held-out rows of at_scale/second_data.py.
Tolerances: those of reproduce_central.py (twice the largest A100-laptop difference over seeds 1-5 on DEEP1M), for
every set: no second machine ran the further sets.

Claims. DEEP1M: C1-C4 of reproduce_central.py. The further sets starve less, so for them, written before the first
run:
  F1  L_norev ends with at least 10 % of the clusters starved (stored medians: SIFT1M 13.65 %, SPACEV-1M 36.46 %);
  F2  H_norev ends with fewer than 0.1 % starved;
  F3  H_norev's train MSE is below lloyd25's;
  F4  L_norev's train MSE is above lloyd25's.

Run:  python at_scale/reproduce_more.py --data deep spacev sift1m --seeds 1 2 3 4 5 --out DIR   (DIR must not exist)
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
ap.add_argument('--data', nargs='+', default=['deep'], choices=['deep', 'spacev', 'sift1m'])
ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2, 3, 4, 5])
ap.add_argument('--out', required=True)
ap.add_argument('--threads', type=int, default=4)
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = str(args.threads)

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gpu_driver as gd                                                       # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
K, T = 16_384, 3
ARMS = {'lloyd25': None, 'L_norev': ('nearest', 0.0), 'H_norev': ('hartigan_kish', 0.0)}
TOL = {'lloyd25': dict(train=0.002, paper=0.03, aux=0.01, starved=5),
       'L_norev': dict(train=0.11, paper=0.25, aux=0.17, starved=210),
       'H_norev': dict(train=0.04, paper=0.51, aux=0.17, starved=16)}


def stored(pattern):
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, pattern))):
        for line in open(f):
            r = json.loads(line)
            out[(r['variant'], r['seed'])] = r
    return out


def setup(data, dev):
    """Training rows on the GPU, test sets, starts and references for one data set."""
    if data == 'deep':
        import deep_data
        assert all(deep_data.check().values())
        X, Xte = deep_data.load(1_000_000, verify=False)
        tests = {'paper': Xte, 'aux': deep_data.load_aux()}
        st = np.load(os.path.join(ROOT, 'results', '2026-11-22_baselines_cpu', 'starts.npz'))
        shd, shp = stored('results/2026-11-22_sh_decompose/runs.jsonl'), stored('results/2026-11-22_sh_paper/runs.jsonl')
        d1 = stored('results/2026-11-23_dgx_d1/runs.part*.jsonl')

        def ref(arm, s):
            if arm == 'L_norev':
                r = shp[(arm, s)]
                return dict(train=r['train_mse'], paper=r['test_mse'], aux=d1[(arm, s)]['test_mse_aux'],
                            starved=r['final']['starved'])
            r = shd[(arm, s)]
            return dict(train=r['train_mse'], paper=r['test_mse_paper'], aux=r['test_mse_aux'],
                        starved=r['final']['starved'])
    else:
        import second_data
        assert all(second_data.check(data).values())
        X, H = second_data.load(data, verify=False)
        tests = {'aux': H}
        st = np.load(os.path.join(ROOT, 'results', f'2026-11-29_cost_revival_{data}', 'starts.npz'))
        ss = stored(f'results/2026-11-24_second_set_{data}/runs.jsonl')

        def ref(arm, s):
            r = ss[(arm, s)]
            return dict(train=r['train_mse'], aux=r['test_mse_aux'], starved=r['final']['starved'])
    xg = torch.from_numpy(np.array(X, dtype=np.float32)).to(dev)
    sets = {}
    for name, arr in tests.items():
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev)
        sets[name] = (t, (t * t).sum(1))
    return xg, sets, st, ref


def claims(data, res):
    n, lt, ht, ls = res['L_norev'], res['lloyd25']['train'], res['H_norev']['train'], res['lloyd25']
    if data == 'deep':
        return {'C1 L_norev starves >= 25 %': 100 * n['starved'] / K >= 25,
                'C2 H_norev starves < 0.1 %': 100 * res['H_norev']['starved'] / K < 0.1,
                'C3 H_norev train >= 0.6 % below lloyd25': 100 * (ht / lt - 1) <= -0.6,
                'C4 L_norev train >= 2 % above lloyd25': 100 * (n['train'] / lt - 1) >= 2}
    return {'F1 L_norev starves >= 10 %': 100 * n['starved'] / K >= 10,
            'F2 H_norev starves < 0.1 %': 100 * res['H_norev']['starved'] / K < 0.1,
            'F3 H_norev train below lloyd25': ht < ls['train'],
            'F4 L_norev train above lloyd25': n['train'] > ls['train']}


def main():
    out = args.out
    if os.path.exists(out):
        sys.exit(f"{out} exists: choose another --out")
    os.makedirs(out)
    dev = torch.device('cuda')
    prop = torch.cuda.get_device_properties(0)
    records, lines, all_ok, all_claims = [], [], True, True
    lines.append(f"Tier 3 options: {args.data}, seeds {args.seeds}; {prop.name}; torch {torch.__version__}")
    for data in args.data:
        xg, sets, st, ref = setup(data, dev)
        xn = (xg * xg).sum(1)
        for s in args.seeds:
            c0 = xg[torch.from_numpy(st[f'seed{s}']).to(dev)].clone()
            res = {}
            for arm, spec in ARMS.items():
                t0 = time.perf_counter()
                C = gd.lloyd(xg, xn, c0, 25) if spec is None else gd.run(
                    xg, xn, c0, s, T, mode='epoch_own', rule=spec[0], tau=spec[1], check=gd.CHECK)[0]
                sc = gd.score_sets(xg, xn, sets, C)
                res[arm] = dict(train=sc['train_mse'], starved=sc['final']['starved'],
                                **{m: sc[f'test_mse_{m}'] for m in sets}, seconds=round(time.perf_counter() - t0, 1))
                del C
                torch.cuda.empty_cache()
            for arm in ARMS:
                r0 = ref(arm, s)
                for m in [x for x in ('train', 'paper', 'aux', 'starved') if x in r0]:
                    v, b = res[arm][m], r0[m]
                    d = v - b if m == 'starved' else 100 * (v / b - 1)
                    ok = abs(d) <= TOL[arm][m]
                    all_ok &= ok
                    records.append(dict(data=data, seed=s, arm=arm, measure=m, value=v, stored=b, diff=d,
                                        tol=TOL[arm][m], ok=ok))
                    lines.append(f"{data:<7} seed {s} {arm:<8} {m:<8} {v:>12.6g} stored {b:>12.6g} diff "
                                 f"{d:+9.4f}{'' if m == 'starved' else ' %'} tol {TOL[arm][m]} {'ok' if ok else 'OUT'}")
            c = claims(data, res)
            all_claims &= all(c.values())
            records.append(dict(data=data, seed=s, claims=c))
            lines += [f"{data:<7} seed {s} {k}: {'HOLDS' if v else 'FAILS'}" for k, v in c.items()]
        del xg, sets
        torch.cuda.empty_cache()
    lines.append(f"Numbers within tolerance of the stored laptop runs: {'PASS' if all_ok else 'FAIL'}; claims: "
                 f"{'PASS' if all_claims else 'FAIL'}")
    text = '\n'.join(lines) + '\n'
    print(text)
    with open(os.path.join(out, 'report.txt'), 'x') as f:
        f.write(text)
    with open(os.path.join(out, 'result.json'), 'x') as f:
        json.dump(dict(started=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                       gpu=prop.name, python=platform.python_version(), records=records,
                       within_tolerance=all_ok, claims=all_claims), f, indent=1)
    sys.exit(0 if all_claims else 1)


if __name__ == '__main__':
    main()
