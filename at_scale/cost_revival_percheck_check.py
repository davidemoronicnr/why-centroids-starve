"""Can the revivals per check of cost-based revival be recorded? (brief of 29 Nov, block 1, the DEEP1M sub-item)

Written on 29 Nov 2026 before 10:38 (commit 582e207), before its run. [Time corrected on 29 Nov at 11:30 from the
commit, text only: it said "about 11:10".]

The question. at_scale/cost_revival.py could not wrap _choose_splits: the pinned Emeans (6074b69e) takes its fused
revival path only when _choose_splits is the class's own. The brief allows another route: drive the pinned class
through its public loop (begin / accumulate / update / end_epoch / finalize), read n_splits after each update, and use
it only if a run of seed 99 through that loop is bit-identical to train().

Setting. DEEP1M at the reduced configuration: the first 250,000 training rows, k = 4,096, T = 3,
batch_law="throughput", seed 99. Start: the first k rows of torch.randperm(n) from a CUDA generator seeded 99. Arm
C_cost, the default cost-based revival. Two runs from the same start:
  train()  the library's own routine;
  loop     begin(n, start); for each epoch, the library's own shuffle (randperm with
           _torch_generator(device, _epoch_seed(seed, epoch))), then accumulate(x[batch]) and update(stats) per batch,
           reading n_splits after each update; end_epoch(); finalize().
Pass mark: the final centroids are equal bit for bit (torch.equal), and so are the totals of n_splits.

Prediction: not bit-identical. With cost-based revival, train() applies a closing handover that the caller-driven loop
does not: the rows of a centroid moved during the last pass go to their second-nearest centroid. The README of the
pinned commit says that caller-driven loops "retain final-pass labels without local train closing handover", and
moves continue through the last pass. If the run is not bit-identical, the revivals per check are not recorded for
seeds 1-5, and the findings say why in one sentence.

Output: results/2026-11-29_cost_revival_percheck_check/result.json.
Run:  python at_scale/cost_revival_percheck_check.py
"""
import hashlib
import json
import os
import sys
import time

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402

PIN = '6074b69e98a736f5be370c69043b346370a1b3be'
COPY = os.path.join(ROOT, 'third_party', 'faiss_e_means_' + PIN[:8])
torch.backends.cuda.matmul.allow_tf32 = False
N, K, T, SEED = 250_000, 4_096, 3, 99


def main():
    out = os.path.join(ROOT, 'results', '2026-11-29_cost_revival_percheck_check')
    if os.path.exists(out):
        sys.exit(f"{out} exists (rule 4)")
    for line in open(os.path.join(COPY, 'MANIFEST.sha256')):
        h, rel = line.split(None, 1)
        assert hashlib.sha256(open(os.path.join(COPY, rel.strip()), 'rb').read()).hexdigest() == h, rel
    sys.path.insert(0, COPY)
    import e_means as pinned                                                  # noqa: E402
    from e_means.base import _epoch_seed                                      # noqa: E402
    from e_means.e_means_torch import _torch_generator                        # noqa: E402
    X, _ = deep_data.load(N)
    dev = torch.device('cuda')
    x = torch.from_numpy(np.array(X, dtype=np.float32)).to(dev)
    start = torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(SEED), device=dev)[:K]
    kw = dict(nepochs=T, batch_law='throughput', seed=SEED)
    a = pinned.Emeans(x.shape[1], K, **kw)
    t0 = time.perf_counter()
    Ca, _ = a.train(x, init_centroids=x[start].clone())
    t_train = time.perf_counter() - t0
    b = pinned.Emeans(x.shape[1], K, **kw)
    t0 = time.perf_counter()
    per_update, error = [], None
    try:
        b.begin(N, x[start].clone())
        r = b.recipe
        for epoch, rows in enumerate(r['epoch_rows']):
            order = torch.randperm(N, generator=_torch_generator(dev, _epoch_seed(SEED, epoch)), device=dev)
            for begin in range(0, rows, r['batch_size']):
                idx = order[begin:begin + min(r['batch_size'], rows - begin)]
                b.update(b.accumulate(x[idx]))
                per_update.append(int(b.n_splits))
            b.end_epoch()
        Cb = b.finalize()
    except Exception as e:                                                    # noqa: BLE001
        Cb, error = None, f"{type(e).__name__}: {e}"
    t_loop = time.perf_counter() - t0
    res = dict(setting=dict(n=N, k=K, T=T, seed=SEED, pinned=PIN), train_s=round(t_train, 2),
               loop_s=round(t_loop, 2), error=error, n_splits_train=int(a.n_splits),
               closing_handover_train=a.recipe.get('closing_handover'))
    if Cb is not None:
        Ca, Cb = Ca.float(), Cb.float()
        res.update(bit_identical=bool(torch.equal(Ca, Cb)), n_splits_loop=int(b.n_splits),
                   max_abs_diff=float((Ca - Cb).abs().max()),
                   rows_differing=int((Ca != Cb).any(1).sum()), per_update_cumulative=per_update)
    os.makedirs(out)
    with open(os.path.join(out, 'result.json'), 'x') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'per_update_cumulative'}, indent=1))


if __name__ == '__main__':
    main()
