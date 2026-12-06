"""Does gpu_driver.py, with the Kish lines factored into functions, still give the stored H_norev? (brief of 29 Nov,
block 4, item 1)

Written on 29 Nov 2026 before 10:55 (commit 02944f5), before its run. [Time corrected on 29 Nov at 11:30 from the
commit, text only: it said "about 12:00".] The refactor (kish_start, kish_weight, kish_update, kish_split)
moves the same expressions into functions; no arithmetic is changed.

Setting. DEEP1M, n = 10^6, k = 16,384, T = 3, the laws' recipe; seed 1; start = seed1 of
results/2026-11-22_baselines_cpu/starts.npz. gpu_driver.run(mode='epoch_own', rule='hartigan_kish', tau=0,
check=gpu_driver.CHECK), the call of block 2 of 22-23 Nov (at_scale/sh_decompose.py). Scored with
gpu_driver.score_sets on the paper's 5,000 test rows and the 100,000 auxiliary rows.

Reference: H_norev, seed 1, of results/2026-11-22_sh_decompose/runs.jsonl.
Pass mark (the brief): train, paper and aux MSE within the same-machine repeatability of a run without revival,
0.0013 % (results/2026-11-23_repeatability), and the same starved count. Prediction: equal to that precision; very
likely bit for bit in the starved count and to 1e-9 in the errors.

Output: results/2026-11-29_kish_refactor_check/result.json.
Run:  python at_scale/kish_refactor_check.py
"""
import json
import os
import subprocess
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import gpu_driver as gd                                                       # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False


def main():
    out = os.path.join(ROOT, 'results', '2026-11-29_kish_refactor_check')
    if os.path.exists(out):
        sys.exit(f"{out} exists (rule 4)")
    assert all(deep_data.check().values())
    X, Xte = deep_data.load(1_000_000, verify=False)
    Xaux = deep_data.load_aux()
    dev = torch.device('cuda')
    xg = torch.from_numpy(np.array(X, dtype=np.float32)).to(dev)
    xn = (xg * xg).sum(1)
    sets = {}
    for name, arr in (('paper', Xte), ('aux', Xaux)):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
        sets[name] = (t, (t * t).sum(1))
    start = np.load(os.path.join(ROOT, 'results', '2026-11-22_baselines_cpu', 'starts.npz'))['seed1']
    C, rec = gd.run(xg, xn, xg[torch.from_numpy(start).to(dev)].clone(), 1, 3, mode='epoch_own',
                    rule='hartigan_kish', tau=0.0, check=gd.CHECK)
    sc = gd.score_sets(xg, xn, sets, C)
    ref = [json.loads(l) for l in open(os.path.join(ROOT, 'results', '2026-11-22_sh_decompose', 'runs.jsonl'))]
    ref = [r for r in ref if r['variant'] == 'H_norev' and r['seed'] == 1][0]
    diff = {m: 100 * (sc[m] / ref[m] - 1) for m in ('train_mse', 'test_mse_paper', 'test_mse_aux')}
    res = dict(run=dict(train_mse=sc['train_mse'], test_mse_paper=sc['test_mse_paper'], test_mse_aux=sc['test_mse_aux'],
                        starved=sc['final']['starved'], kish_m_median=rec['kish_m_median']),
               stored=dict(train_mse=ref['train_mse'], test_mse_paper=ref['test_mse_paper'],
                           test_mse_aux=ref['test_mse_aux'], starved=ref['final']['starved'],
                           kish_m_median=ref['kish_m_median']),
               diff_pct=diff, git_commit=subprocess.run(['git', '-C', ROOT, 'rev-parse', '--short', 'HEAD'],
                                                        capture_output=True, text=True).stdout.strip())
    res['pass'] = all(abs(v) <= 0.0013 for v in diff.values()) and sc['final']['starved'] == ref['final']['starved']
    os.makedirs(out)
    with open(os.path.join(out, 'result.json'), 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
