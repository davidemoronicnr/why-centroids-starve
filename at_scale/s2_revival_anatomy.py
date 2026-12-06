"""S2 of AT_SCALE_PLAN.md: the anatomy of revival, with the addition of 22 Nov (children that starve again).

Settings, predictions and criteria below were written on 22 Nov 2026 before this script was run (and before S1b,
S4 and S-H were analysed; S1 had been analysed: FINDINGS_s1_starvation_2026-11-21.md, section 2).

Question
--------
What does the revival of e-means delete, and what becomes of the two children of a split? Section 7.4 of
EXPLAINING_EMEANS.md (probe 9b, synthetic): with mini-batches the deleted clusters are nearly empty and cost almost
nothing to delete; without sampling noise the rule hardly fires at tau = 0.1 and deletes real clusters at 0.3. S1
showed that on DEEP most starvation is made by the first update; this step also asks whether the clusters that
revival deletes are those.

Implementation
--------------
The authors' GPU class in FP32 (QuantizedEmeans, quantizer=None) on the laptop GPU, driven batch by batch as in
at_scale/s1_starvation.py, with the library's mass-based revival (every 5 updates, clusters with N_j < tau mean(N),
donors drawn with probability proportional to N_j, the library's split with relative perturbation 1e-4). A wrapper
around the class's _choose_splits (private) sees each revival after the library has chosen donors and targets and
before it applies the split; it changes nothing. DEEP* 1M, n = 10^6, k = 16,384, T = 3, the fitted recipe
(B = 65,536, alpha0 = 0.360899, 48 updates); seeds 1 to 5 with the starts of S1 (the library's own for the seed).

Variants
  mb_0.1    shuffled epochs, the library's statistics, unused_threshold 0.1: the e-means update
  mb_0.3    the same with unused_threshold 0.3
  full_0.1  every update on the full data (sums and counts of all rows, our float32 assignment, scaled by B_t/n,
            passed to the library's update as in S1's full), unused_threshold 0.1
  full_0.3  the same with unused_threshold 0.3

Measured at every revival that splits at least one cluster: an exact float32 assignment of all rows to the centroids
of that moment, with nearest and second-nearest centroid. For every revived (target) cluster t:
  share      its rows / the mean number of rows per cluster (n/k)
  cost       the exact increase of the SSE if c_t is deleted: the sum over its rows of d2 - d1, as a fraction of the
             SSE of that moment
  duplicate  the distance from c_t to its nearest other centroid c_s, divided by the RMS radius of the cluster of
             c_s (the root mean squared distance of s's rows to c_s); "duplicate" when below 1 (the criterion of
             the plan: its nearest neighbour centroid is closer than the cluster radius). Reported as a
             distribution and a fraction, with no prediction: on DEEP the criterion's power to discriminate is
             unknown.
  n_t        the number of rows it received in the first batch (the counts of the first update)
and for every donor its share. Children: after a split at update u, both children (donor and revived cluster) are
followed for the next w = ceil((2 - alpha_u) / alpha_u) updates (cut at the end of the run). A child starves again
if, after one of those updates, it holds less than 5 % of the mean size (exact assignment), or (second criterion)
its mass N_j is below tau times the mean mass. A split counts once if either child starves again.
At the end: train and test MSE (as in S1), starved fraction, total revivals.

Predictions and criteria (from the plan's S2 and its addition of 22 Nov, made numerical here)
  Q1  mb_0.1: the median share of the revived clusters, at the moment of revival, is at most 0.05 (3 rows), and
      their median deletion cost is at most a tenth of full_0.3's.
  Q2  full_0.1 fires at most 2 % as many revivals as mb_0.1 (medians over the seeds).
  Q3  full_0.3 revives clusters whose median share is at least 0.15, and does not end below full_0.1 by more than
      0.1 % in train MSE (the forced revivals bring no gain without noise).
  Q4  (addition of 22 Nov) mb_0.1: at least a fifth of the splits have a child that starves again within one window
      (size criterion). Kill: fewer than a twentieth; then the near-coincidence of children does not cause repeated
      revivals.
  Q5  (from S1's first update) mb_0.1: at least half of all revivals happen at the first check (update 5), and at
      least 70 % of the clusters revived there received at most one row in the first batch.

Seen before the registered run
------------------------------
A code test (seed 99, reduced configuration, variants mb_0.1, full_0.1 and full_0.3;
results/2026-11-22_s2_codetest_seed99/) ran after the predictions above were written. mb_0.1: 1,646 revivals,
1,193 of them at the first check; median share of the revived clusters 0.033; median cost 6.6e-6 of the SSE; at
the first check 86 % of the revived clusters had received at most one row in the first batch; children starving
again 2.2 % of the splits (size criterion) and 4.7 % (mass). full_0.1: 30 revivals. full_0.3: 245 revivals,
median share 0.246; train MSE 0.405543 against 0.405986 for full_0.1. The duplicate criterion flagged 40 % of
mb_0.1's revived clusters and 83 to 96 % of the noise-free ones. Added then, descriptive: the same distance-over-
radius ratio for every live centroid that is not a target, to calibrate the duplicate criterion. No prediction
was changed.

Output: results/<date>_s2_revival_anatomy/meta.json and runs.jsonl; an existing folder is reused only with --resume.
Analysis: at_scale/s2_analyse.py.

Run:  python at_scale/s2_revival_anatomy.py
      python at_scale/s2_revival_anatomy.py --profile reduced --seeds 99 --out <scratch folder>     (code test)
"""
import argparse
import datetime
import json
import math
import os
import platform
import subprocess
import sys
import time

SEEDS = list(range(1, 6))
VARIANTS = ['mb_0.1', 'mb_0.3', 'full_0.1', 'full_0.3']
CHUNK = 4096

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', default='paper', choices=['paper', 'reduced'], help='reduced: code tests only')
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
ap.add_argument('--variants', nargs='*', default=None)
args = ap.parse_args()
for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402
from faiss.contrib.e_means import QuantizedEmeans                             # noqa: E402
from faiss.contrib.e_means.base import _epoch_seed, _resolve_recipe, _scheduled_alpha   # noqa: E402
from faiss.contrib.e_means.e_means_torch import _torch_generator             # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import deep_data                                                              # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
N, K = (1_000_000, 16_384) if args.profile == 'paper' else (250_000, 4_096)
T = 3


@torch.no_grad()
def assign2(x, c, xn):
    """Nearest and second-nearest centroid of every row (float32), with their squared distances."""
    cn = (c * c).sum(1)
    n = x.shape[0]
    l1 = torch.empty(n, dtype=torch.int64, device=x.device); l2 = torch.empty_like(l1)
    d1 = torch.empty(n, dtype=torch.float32, device=x.device); d2 = torch.empty_like(d1)
    for s in range(0, n, CHUNK):
        p = torch.addmm(cn[None, :], x[s:s + CHUNK], c.t(), beta=1, alpha=-2)
        v, i = p.topk(2, dim=1, largest=False)
        d1[s:s + CHUNK], d2[s:s + CHUNK] = v[:, 0], v[:, 1]
        l1[s:s + CHUNK], l2[s:s + CHUNK] = i[:, 0], i[:, 1]
    return l1, (d1 + xn).clamp_min_(0), l2, (d2 + xn).clamp_min_(0)


@torch.no_grad()
def assign1(x, c, xn):
    cn = (c * c).sum(1)
    lab = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    for s in range(0, x.shape[0], CHUNK):
        lab[s:s + CHUNK] = torch.addmm(cn[None, :], x[s:s + CHUNK], c.t(), beta=1, alpha=-2).argmin(1)
    return lab


@torch.no_grad()
def mse64(x, c, lab, chunk=65536):
    tot = torch.zeros((), dtype=torch.float64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        diff = x[s:s + chunk].double() - c[lab[s:s + chunk]].double()
        tot += (diff * diff).sum()
    return float(tot) / x.shape[0]


def q(v, qs=(0.1, 0.25, 0.5, 0.75, 0.9)):
    v = np.asarray(v, dtype=np.float64)
    return {str(x): float(np.quantile(v, x)) for x in qs} if v.size else None


def main():
    seeds = SEEDS if args.seeds is None else args.seeds
    names = VARIANTS if args.variants is None else args.variants
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_s2_revival_anatomy")
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['variant'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    assert torch.cuda.is_available()
    check = deep_data.check()
    assert all(check.values()), check
    X, Xte = deep_data.load(N, verify=False)
    d = X.shape[1]
    dev = torch.device('cuda')
    xg, xte = torch.from_numpy(X.copy()).to(dev), torch.from_numpy(Xte.copy()).to(dev)
    xn, xten = (xg * xg).sum(1), (xte * xte).sum(1)
    B_law, a_law = _resolve_recipe(N, K, T, 'throughput', None, None)
    starved_min = 0.05 * N / K
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/s2_revival_anatomy.py', profile=args.profile, n=N, k=K, T=T, d=d, seeds=seeds,
                variants=names, law=dict(B=int(B_law), alpha0=float(a_law)),
                started=datetime.datetime.now().isoformat(timespec='seconds'), host=platform.node(),
                gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              faiss_install='PyPI wheel faiss-cpu, not built from source', torch=torch.__version__,
                              triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')),
                data=dict(file='data/deep1b/base.1B.fbin', fingerprints_match=check, n_test=int(len(Xte))))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)

    for seed in seeds:
        c0 = xg[torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:K]].clone()
        for name in names:
            if (name, seed) in done:
                continue
            t0 = time.perf_counter()
            mode, tau = name.split('_')[0], float(name.split('_')[1])
            m = QuantizedEmeans(d, K, nepochs=T, batch_law='throughput', seed=seed, unused_threshold=tau, quantizer=None)
            m.begin(N, c0)
            r = m.recipe
            assert r['batch_size'] == B_law and abs(r['alpha0'] - a_law) < 1e-12 and r['unused_threshold'] == tau
            M, Bs = r['total_steps'], r['batch_size']
            state = dict(u=0, nj=None)
            checks, tracked, split_records = [], [], []

            choose = m._choose_splits

            def spy(rng):
                src, tgt = choose(rng)
                if src is None:
                    return src, tgt
                C = m._centroids
                l1, d1, l2, d2 = assign2(xg, C, xn)
                sz = torch.bincount(l1, minlength=K).double()
                sse = float(d1.double().sum())
                gap = torch.zeros(K, dtype=torch.float64, device=dev).index_add_(0, l1, (d2 - d1).double())
                sq = torch.zeros(K, dtype=torch.float64, device=dev).index_add_(0, l1, d1.double())
                radius = torch.sqrt(sq / sz.clamp_min(1))
                tg, sc = tgt.long(), src.long()
                cc = C[tg]
                dist = torch.cdist(cc, C)                          # (targets, k)
                dist[torch.arange(len(tg), device=dev), tg] = float('inf')
                dnn, nn = dist.min(1)
                ratio = (dnn.double() / radius[nn].clamp_min(1e-12)).cpu().numpy()
                # calibration: the same ratio for every centroid that holds at least one row and is not a target
                keep = (sz > 0); keep[tg] = False
                idx = torch.nonzero(keep).flatten()
                ra = []
                for s0 in range(0, len(idx), 2048):
                    ii = idx[s0:s0 + 2048]
                    dd = torch.cdist(C[ii], C)
                    dd[torch.arange(len(ii), device=dev), ii] = float('inf')
                    dv, dn = dd.min(1)
                    ra.append((dv.double() / radius[dn].clamp_min(1e-12)))
                ratio_all = torch.cat(ra).cpu().numpy() if ra else np.zeros(0)
                share = (sz[tg] / (N / K)).cpu().numpy()
                cost = (gap[tg] / sse).cpu().numpy()
                nj_t = state['nj'][tg].cpu().numpy()
                u = state['u']
                checks.append(dict(u=u, splits=int(len(tg)), share=q(share), cost=q(cost),
                                   duplicate_fraction=float(np.mean(ratio < 1)), dist_over_radius=q(ratio),
                                   duplicate_fraction_all=float(np.mean(ratio_all < 1)) if ratio_all.size else None,
                                   dist_over_radius_all=q(ratio_all),
                                   share_le_0_05=float(np.mean(share <= 0.05)), nj_le1=float(np.mean(nj_t <= 1)),
                                   donor_share=q((sz[sc] / (N / K)).cpu().numpy()),
                                   sum_cost=float(cost.sum())))
                split_records.append(dict(u=u, share=share.tolist(), cost=cost.tolist(), ratio=ratio.tolist(),
                                          nj=nj_t.tolist()))
                a = _scheduled_alpha(a_law, u - 1, M)
                w = math.ceil((2 - a) / a)
                for s_, t_ in zip(sc.tolist(), tg.tolist()):
                    tracked.append(dict(u=u, end=min(u + w, M), pair=(s_, t_), size=False, mass=False))
                return src, tgt

            m._choose_splits = spy
            u = 0
            for epoch, rows in enumerate(r['epoch_rows']):
                order = torch.randperm(N, generator=_torch_generator(dev, _epoch_seed(seed, epoch)), device=dev)
                for begin in range(0, rows, Bs):
                    bt = min(Bs, rows - begin)
                    state['u'] = u + 1                             # the update being applied (revival comes in it)
                    if mode == 'mb':
                        st = m.accumulate(xg[order[begin:begin + bt]])
                        if u == 0:
                            state['nj'] = st['counts'].detach().round().long().clone()
                        m.update(st)
                    else:
                        lab = assign1(xg, m.current_centroids(), xn)
                        buf = torch.zeros((K, d + 1), dtype=torch.float32, device=dev)
                        buf[:, :-1].index_add_(0, lab, xg)
                        buf[:, -1].index_add_(0, lab, torch.ones(N, dtype=torch.float32, device=dev))
                        if u == 0:
                            state['nj'] = buf[:, -1].clone().mul_(bt / N).round().long()
                        buf.mul_(bt / N)
                        m.update(dict(sums=buf[:, :-1], counts=buf[:, -1], n=bt,
                                      objective=torch.zeros((), dtype=torch.float64, device=dev)))
                    u += 1
                    live = [tr for tr in tracked if tr['u'] < u <= tr['end'] and not (tr['size'] and tr['mass'])]
                    if live:
                        sz = torch.bincount(assign1(xg, m.current_centroids(), xn), minlength=K)
                        mass = m._usage
                        thr = tau * float(mass.double().mean())
                        szc, massc = sz.cpu().numpy(), mass.double().cpu().numpy()
                        for tr in live:
                            s_, t_ = tr['pair']
                            tr['size'] |= bool(min(szc[s_], szc[t_]) < starved_min)
                            tr['mass'] |= bool(min(massc[s_], massc[t_]) < thr)
                m.end_epoch()
            C = m.finalize().detach().float().contiguous()
            lab = assign1(xg, C, xn)
            sz = torch.bincount(lab, minlength=K)
            res = dict(test_mse=mse64(xte, C, assign1(xte, C, xten)), train_mse=mse64(xg, C, lab),
                       final=dict(starved=int((sz < starved_min).sum()), lt10=int((sz < 10).sum()), empty=int((sz == 0).sum())))
            ntr = len(tracked)
            full_window = [tr for tr in tracked if tr['end'] - tr['u'] >= math.ceil((2 - a_law) / a_law)]
            children = dict(splits=ntr, restarve_size=float(np.mean([tr['size'] for tr in tracked])) if ntr else None,
                            restarve_mass=float(np.mean([tr['mass'] for tr in tracked])) if ntr else None,
                            by_check={str(cu): dict(splits=sum(tr['u'] == cu for tr in tracked),
                                                    size=float(np.mean([tr['size'] for tr in tracked if tr['u'] == cu])),
                                                    mass=float(np.mean([tr['mass'] for tr in tracked if tr['u'] == cu])))
                                      for cu in sorted({tr['u'] for tr in tracked})},
                            truncated=int(ntr - len(full_window)))
            allc = {key: np.concatenate([np.asarray(sr[key]) for sr in split_records]) if split_records else np.zeros(0)
                    for key in ('share', 'cost', 'ratio', 'nj')}
            overall = dict(revivals=int(m.n_splits), share=q(allc['share']), cost=q(allc['cost']),
                           duplicate_fraction=float(np.mean(allc['ratio'] < 1)) if allc['ratio'].size else None,
                           share_le_0_05=float(np.mean(allc['share'] <= 0.05)) if allc['share'].size else None,
                           nj_le1=float(np.mean(allc['nj'] <= 1)) if allc['nj'].size else None,
                           sum_cost=float(allc['cost'].sum()) if allc['cost'].size else 0.0,
                           first_check_revivals=int(checks[0]['splits']) if checks else 0,
                           first_check_u=int(checks[0]['u']) if checks else None)
            rec = dict(variant=name, seed=seed, mode=mode, tau=tau, **res, overall=overall, checks=checks, children=children,
                       nj_le1_all=float((state['nj'] <= 1).double().mean()), seconds=round(time.perf_counter() - t0, 1),
                       finite=bool(torch.isfinite(C).all()))
            with open(runs_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            print(f"seed {seed} {name:<9} revivals {overall['revivals']:>6} (first check {overall['first_check_revivals']:>5}); "
                  f"median share {(overall['share'] or {}).get('0.5', float('nan')):.3f}; children re-starve "
                  f"{children['restarve_size'] if ntr else float('nan'):.3f}; train {res['train_mse']:.6f} "
                  f"{rec['seconds']:6.1f}s", flush=True)
            del m, C
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
