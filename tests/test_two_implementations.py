"""The two implementations of the weighted rule on the same start and seed (brief of 29 Nov, block 4, item 2).

at_scale/emeans_np.py (NumPy, CPU; used at the reduced size in S2) and at_scale/gpu_driver.py (the authors' class
driven on the GPU; used for every reported run) have never been run on the same start. They run here with the
weighted rule and no revival on DEEP1M at the reduced size: the first 250,000 rows, k = 4,096, T = 3, seed 99. The start
is the first k rows of torch.randperm(n) from a CUDA generator seeded 99.
- gpu_driver.run: mode epoch_own, rule hartigan_kish, tau 0, the library's recipe (B, alpha0) and shuffles.
- emeans_np.emeans: the same B and alpha0 and the same start; assign_rule hartigan_kish, revive False, and the
  switches that reproduce the library's choices (tail 'keep', init_mass 2**-16, reset_last False, draws 'faiss').
  Its shuffles are NumPy's, not the library's torch shuffles, so the batch orders differ.
Both final codebooks are scored the same way (gpu_driver: nearest centroid in float32, distances by difference in
float64; starved = below 5 % of the mean size). No pass mark is set (the brief): the numbers are the result. The test
only requires both runs to end with finite centroids. Needs CUDA and the DEEP1M file; skipped otherwise.
"""
import numpy as np

from _helpers import Skip, need

N, K, T, SEED = 250_000, 4_096, 3, 99


def compare():
    torch = need('torch')
    if not torch.cuda.is_available():
        raise Skip('needs an NVIDIA GPU (CUDA)')
    import deep_data
    try:
        X, _ = deep_data.load(N)
    except (OSError, AssertionError) as e:
        raise Skip(f'needs data/deep1b/base.1B.fbin ({e})')
    import gpu_driver as gd
    import emeans_np
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device('cuda')
    x = torch.from_numpy(np.array(X, dtype=np.float32)).to(dev)
    xn = (x * x).sum(1)
    start = torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(SEED), device=dev)[:K]
    Cg, rec = gd.run(x, xn, x[start].clone(), SEED, T, mode='epoch_own', rule='hartigan_kish', tau=0.0, check=[])
    Cn = emeans_np.emeans(np.array(X, dtype=np.float32), K, T, B=rec['B'], alpha0=rec['alpha0'], seed=SEED,
                          C0=np.array(X)[start.cpu().numpy()], revive=False, assign_rule='hartigan_kish', tail='keep',
                          init_mass=2.0 ** -16, reset_last=False, draws='faiss')
    out = {}
    for name, C in (('gpu_driver', Cg), ('emeans_np', torch.from_numpy(np.asarray(Cn, np.float32)).to(dev))):
        lab, _ = gd.assign(x, C, xn)
        out[name] = dict(train_mse=gd.mse64(x, C, lab), starved=gd.sizes(lab, K, N)['starved'],
                         finite=bool(torch.isfinite(C).all()))
    out['diff_train_pct'] = 100 * (out['emeans_np']['train_mse'] / out['gpu_driver']['train_mse'] - 1)
    out['diff_starved'] = out['emeans_np']['starved'] - out['gpu_driver']['starved']
    out['setting'] = dict(n=N, k=K, T=T, seed=SEED, B=rec['B'], alpha0=rec['alpha0'])
    return out


def test_two_implementations():
    r = compare()
    print(f"gpu_driver train {r['gpu_driver']['train_mse']:.6f}, starved {r['gpu_driver']['starved']}; emeans_np train "
          f"{r['emeans_np']['train_mse']:.6f}, starved {r['emeans_np']['starved']}; difference {r['diff_train_pct']:+.4f} % "
          f"and {r['diff_starved']:+d} clusters (no pass mark)")
    assert r['gpu_driver']['finite'] and r['emeans_np']['finite']
