"""Diagnosis after the failed pass mark of at_scale/kish_refactor_check.py (written on 29 Nov 2026 before 10:56,
commit c8b7f2c, after that check and before this run; the time said "about 12:10" until 11:30, corrected from the commit).

The check. The refactored gpu_driver gave seed 1 of H_norev on DEEP1M within 0.00015 % of the stored run in train
MSE, but 0.0016 % (paper's test rows) and 0.0013 % (auxiliary rows) away. The brief's mark was 0.0013 %, so the check
failed by a hair. The stored record of repeat runs of the old driver shows the same seed varying by 0.0016 % on the
test rows (results/2026-11-23_repeatability/analysis.txt, H_norev seed 1). gpu_driver.stats sums with float32
index_add_, whose atomic additions come in a varying order.

The question. Is the difference the refactor, or roundoff that differs between any two runs?

Setting. DEEP1M at the reduced size (the first 250,000 rows, k = 4,096, T = 3), seed 99, start = the first k rows of
torch.randperm(n) from a CUDA generator seeded 99. H_norev (epoch_own, hartigan_kish, tau 0) and H_rev (tau 0.1, so
that kish_split is exercised). Four runs per arm, with torch.use_deterministic_algorithms(True) and
CUBLAS_WORKSPACE_CONFIG=:4096:8:
- old driver, twice (gpu_driver.py at commit 4456062, before the refactor, loaded from git into a temporary module);
- new driver, twice (the working tree).

Prediction:
- In deterministic mode, both drivers repeat themselves bit for bit, and old equals new bit for bit (torch.equal of
  the final centroids, and identical train MSE).
- If deterministic mode is not available for an operation, the error is recorded and the diagnosis says so.

Output: results/2026-11-29_kish_refactor_diagnosis/result.json.
Run:  python at_scale/kish_refactor_diagnosis.py
"""
import importlib.util
import json
import os
import subprocess
import sys

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402
import gpu_driver as new_gd                                                   # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
OLD_COMMIT = '4456062'


def old_driver(tmp):
    src = subprocess.run(['git', '-C', ROOT, 'show', f'{OLD_COMMIT}:at_scale/gpu_driver.py'], capture_output=True,
                         text=True, check=True).stdout
    assert 'def kish_weight' not in src
    path = os.path.join(tmp, 'gpu_driver_old.py')
    with open(path, 'w') as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location('gpu_driver_old', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    out = os.path.join(ROOT, 'results', '2026-11-29_kish_refactor_diagnosis')
    if os.path.exists(out):
        sys.exit(f"{out} exists (rule 4)")
    os.makedirs(out)
    old_gd = old_driver(out)
    os.remove(os.path.join(out, 'gpu_driver_old.py'))
    X, _ = deep_data.load(250_000)
    dev = torch.device('cuda')
    x = torch.from_numpy(np.array(X, dtype=np.float32)).to(dev)
    xn = (x * x).sum(1)
    start = torch.randperm(len(x), generator=torch.Generator(device=dev).manual_seed(99), device=dev)[:4096]
    res = dict(error=None, runs={})
    try:
        torch.use_deterministic_algorithms(True)
        for arm, tau in (('H_norev', 0.0), ('H_rev', 0.1)):
            cs = {}
            for label, mod in (('old_1', old_gd), ('old_2', old_gd), ('new_1', new_gd), ('new_2', new_gd)):
                C, rec = mod.run(x, xn, x[start].clone(), 99, 3, mode='epoch_own', rule='hartigan_kish', tau=tau,
                                 check=mod.CHECK)
                cs[label] = C
                lab, _ = new_gd.assign(x, C, xn)
                res['runs'][f'{arm}_{label}'] = dict(train_mse=new_gd.mse64(x, C, lab),
                                                     revivals=rec['revivals']['total'])
            res[f'{arm}_old_repeat_identical'] = bool(torch.equal(cs['old_1'], cs['old_2']))
            res[f'{arm}_new_repeat_identical'] = bool(torch.equal(cs['new_1'], cs['new_2']))
            res[f'{arm}_old_equals_new'] = bool(torch.equal(cs['old_1'], cs['new_1']))
            res[f'{arm}_max_abs_old_new'] = float((cs['old_1'] - cs['new_1']).abs().max())
    except Exception as e:                                                    # noqa: BLE001
        res['error'] = f"{type(e).__name__}: {e}"
    with open(os.path.join(out, 'result.json'), 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
