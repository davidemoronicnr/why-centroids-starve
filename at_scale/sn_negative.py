"""S-N: the negative control on low-dimensional tabular data (AT_SCALE_PLAN.md, section 4b, entry S-N), with H arms.

Settings and predictions written on 22 Nov 2026, evening, before the code test. Davide decided the same day to
download the three data sets and to add H arms. They may be refined before the registered run, never after.

Why. In the account, revival repairs the starvation that the cold start causes, and starvation needs a high effective
dimension D (section 7.1 of EXPLAINING_EMEANS.md; S1, S1b, S4). Weiss (2026a) reports data sets on which revival
hurts. If the account is right, on those data sets:
- D is low;
- little starves without revival;
- few revived clusters are duplicates;
- Hartigan's rule has little to repair.

Data (at_scale/uci_data.py; Weiss 2026a, Section 5). Covertype, KDD Cup 99 (the 10 % file; Weiss used the full one)
and Shuttle. Duplicate rows removed, features standardised, KDD's three symbolic features one-hot encoded. 20,000
rows held out, 10,000 of them the test set.
  covertype  n = 561,012 training rows, d = 54
  kddcup99   n = 125,584, d = 116 (118 after encoding; 2 constant features dropped)
  shuttle    n = 38,000, d = 9

Settings.
- k as in Weiss's main table: 256, 1,024 and 4,096 (Shuttle: 256 and 1,024). T = 2, the epochs of that table.
- The recipe: the library's laws with batch_law "throughput" (gpu_driver.run).
- Seeds 1-5. Start of seed s: the first k rows of torch.randperm(n) from a CUDA generator seeded with s, the same for
  every arm.

Arms. gpu_driver.run in mode epoch_own: the library's shuffles, update and revival, with our float32 assignment.
This is the code path of S-H at the paper's setting.
  L_rev    nearest assignment, revival threshold 0.1 (e-means)
  L_norev  nearest assignment, no revival
  H_rev    Hartigan's rule with the Kish size, revival threshold 0.1
  H_norev  Hartigan's rule with the Kish size, no revival
  lloyd25  Lloyd's algorithm, 25 iterations (gpu_driver.lloyd; empty clusters keep their centroid)

Outcomes.
  D           participation ratio of the clusters of lloyd25 of the first seed, per data set and k. plugin and gauss
              come from all the rows of each cluster, ustat from at most 2,000 of them (RandomState(0)). Medians are
              taken over the clusters holding at least 200 rows (where S4's rule chose plugin) and over those
              holding at least 20.
  starved     clusters below 5 % of the mean size in an exact assignment, after update 1 and at the end (S1)
  duplicates  at every revival, for each revived cluster, in an exact assignment of that moment: the distance from
              its centroid to the nearest other centroid, over that centroid's RMS radius. "Duplicate" means below 1
              (S2's criterion). The same ratio is recorded for every live centroid that is not revived (calibration).
  loss        train and test MSE, against lloyd25 of the same seed and between arms (paired by seed)

Predictions. N1-N4 and the kill are the plan's, made specific before the run; N5-N7 are new, for the H arms.
  N1  D (plugin, clusters with at least 200 rows, k = 256) is below 8 on each data set.
  N2  L_norev leaves less than 2 % of the clusters starved at the end, in every configuration.
  N3  at most a third of L_rev's revived clusters are duplicates (pooled over the seeds), in every configuration.
      It is read only where the criterion discriminates: in a configuration where at least half of the live
      centroids that are not revived also meet it (calibration, pooled), N3 is reported as not testable there.
      On DEEP 96-99 % of them did (S2), so the criterion said nothing there.
  N4  revival hurts where Weiss's Table 2 (two epochs, random starts) says so. L_norev ends below L_rev in test MSE
      by more than 5 % (median of the paired differences) at:
      - KDD 256, 1,024, 4,096;
      - Shuttle 256, 1,024;
      - Covertype 256.
      Within 1 % where his table has the two level: Covertype 1,024 and 4,096.
  Kill (of "the effective dimension decides"): more than 10 % of the clusters of L_norev starved at the end, in a
      configuration of a data set whose D (as in N1) is below 8.
  N5  H_norev starves no more than L_norev (median starved fraction at the end), in every configuration.
  N6  H_norev is within 1 % of L_norev in test MSE (median of the paired differences), in every configuration: where
      nothing starves, the correction has little to change.
  N7  revival hurts under H where it hurts under L: H_norev ends below H_rev in test MSE by more than 5 %, in the
      configurations of N4's first list.
Reported without prediction:
- the batch per centroid B/k and the window (2 - alpha0) B / (alpha0 k) of each configuration;
- the starved fraction after update 1;
- H_rev against L_rev.

Code test: seed 99 at k = 256 on the three data sets, before the registered run. It ran on 22 Nov at 21:25, after
the predictions above were written (results/2026-11-22_sn_codetest_seed99/). Figures are for shuttle, KDD and
Covertype, in that order.
- D (plugin, clusters with 200+ rows): 3.5, 4.1, 4.9.
- Test MSE against lloyd25:

  | arm | shuttle | KDD | Covertype |
  |---|---|---|---|
  | L_rev | +256 % | +55 % | +24 % |
  | L_norev | +10 % | −37 % | −85 % |
  | H_rev | +191 % | +68 % | +14 % |
  | H_norev | +1 % | −65 % | −86 % |

- Duplicates among the revived: 0.10, 0.07, 0.00; calibration 0.09, 0.15, 0.07.
- Starved at the end (below 5 % of the mean size): lloyd25 7.0, 16.4 and 1.2 %; L_norev 6.3, 15.6 and 3.5 %. KDD's
  lloyd25 also has 30 empty clusters of 256.

Added after the code test, before the registered run. On these data Lloyd's own solution has up to 16 % of its
clusters below 5 % of the mean size: rare groups and near-duplicate rows. The starved fraction of N2 and of the kill,
as registered, therefore counts small clusters that the data contain, not starvation.
- N2 and the kill are reported as registered.
- They are also read on the excess over lloyd25 of the same seed:
  - N2': the median per-seed excess of L_norev's starved fraction over lloyd25's is below 2 % of k, in every
    configuration;
  - kill': that excess is above 10 % in a configuration of a data set whose D is below 8.
- Nothing else was changed. N5 compares H_norev with L_norev directly and is unaffected.

Run:  python at_scale/sn_negative.py [--profile codetest] [--seeds ...] [--out DIR] [--resume]
"""
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
import time

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--profile', default='registered', choices=['registered', 'codetest'])
ap.add_argument('--out', default=None)
ap.add_argument('--resume', action='store_true')
ap.add_argument('--seeds', type=int, nargs='*', default=None)
args = ap.parse_args()

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402
import faiss                                                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import uci_data                                                               # noqa: E402
import gpu_driver as gd                                                       # noqa: E402
from s4_effective_dimension import estimates                                  # noqa: E402
from faiss.contrib.e_means import QuantizedEmeans                            # noqa: E402
from faiss.contrib.e_means.base import _resolve_recipe                        # noqa: E402

T = 2
CONFIGS = dict(registered=dict(shuttle=(256, 1024), kddcup99=(256, 1024, 4096), covertype=(256, 1024, 4096)),
               codetest=dict(shuttle=(256,), kddcup99=(256,), covertype=(256,)))[args.profile]
ARMS = dict(L_rev=dict(mode='epoch_own', rule='nearest', tau=0.1),
            L_norev=dict(mode='epoch_own', rule='nearest', tau=0.0),
            H_rev=dict(mode='epoch_own', rule='hartigan_kish', tau=0.1),
            H_norev=dict(mode='epoch_own', rule='hartigan_kish', tau=0.0))

# Observation of every revival: the library's choice of donors and targets is called unchanged, then measured.
OBS = dict(x=None, xn=None, rec=None)
_ORIG_CHOOSE = QuantizedEmeans._choose_splits


@torch.no_grad()
def duplicates(x, xn, C, tgt):
    """S2's criterion for the revived clusters `tgt` under the centroids C of that moment (before the split)."""
    k, n = C.shape[0], x.shape[0]
    lab, d1 = gd.assign(x, C, xn)
    cnt = torch.bincount(lab, minlength=k).double()
    ssq = torch.zeros(k, dtype=torch.float64, device=x.device).index_add_(0, lab, d1.double())
    rad = torch.where(cnt > 0, torch.sqrt(ssq / cnt.clamp_min(1)), torch.full_like(ssq, float('nan')))
    Cd = C.double()
    cn = (Cd * Cd).sum(1)

    def ratio(idx):
        out = []
        for s in range(0, len(idx), 1024):
            j = idx[s:s + 1024]
            D2 = cn[j][:, None] - 2 * Cd[j] @ Cd.T + cn[None, :]
            D2[torch.arange(len(j), device=x.device), j] = float('inf')
            d2, nb = D2.min(1)
            out.append(torch.sqrt(d2.clamp_min(0)) / rad[nb])
        return torch.cat(out) if out else torch.empty(0, dtype=torch.float64, device=x.device)

    rt = ratio(tgt)
    live = cnt > 0
    live[tgt] = False
    ra = ratio(torch.nonzero(live).ravel())
    return dict(targets=int(len(tgt)), dup=int((rt < 1).sum()), nan=int(torch.isnan(rt).sum()),
                ratio=[round(float(v), 4) for v in rt.cpu()], share=[round(float(v), 3) for v in (cnt[tgt] * k / n).cpu()],
                calib_n=int(len(ra)), calib_dup=int((ra < 1).sum()))


def _observe(self, rng):
    src, tgt = _ORIG_CHOOSE(self, rng)
    if src is not None and OBS['x'] is not None:
        OBS['rec'].append(duplicates(OBS['x'], OBS['xn'], self.current_centroids().clone(), tgt.long()))
    return src, tgt


QuantizedEmeans._choose_splits = _observe


def dimension(X, lab, k):
    """Per-cluster estimates of D (float64, CPU) and their medians over clusters with >= 200 and >= 20 rows."""
    rng = np.random.RandomState(0)
    order = np.argsort(lab, kind='stable')
    bounds = np.searchsorted(lab[order], np.arange(k + 1))
    rows = []
    for j in range(k):
        idx = order[bounds[j]:bounds[j + 1]]
        m = len(idx)
        if m < 20:
            continue
        xj = X[idx].astype(np.float64)
        xc = xj - xj.mean(0)
        S = xc.T @ xc / (m - 1)
        trS, trS2 = float(np.trace(S)), float((S * S).sum())
        nu = m - 1
        t2g = nu * (nu * trS2 - trS ** 2) / ((nu + 2) * (nu - 1))
        t1g = trS ** 2 - 2 * t2g / nu
        sub = xj if m <= 2000 else xj[rng.choice(m, 2000, replace=False)]
        rows.append((m, trS ** 2 / trS2 if trS2 > 0 else np.nan, t1g / t2g if t2g > 0 else np.nan,
                     estimates(sub)['ustat']))
    a = np.array(rows, dtype=np.float64).reshape(-1, 4)
    out = {}
    for th in (200, 20):
        sel = a[a[:, 0] >= th]
        out[f'ge{th}'] = dict(clusters=int(len(sel)), **{e: (float(np.nanmedian(sel[:, i])) if len(sel) else None)
                                                          for i, e in ((1, 'plugin'), (2, 'gauss'), (3, 'ustat'))})
        if len(sel):
            out[f'ge{th}']['plugin_quartiles'] = [float(v) for v in np.nanpercentile(sel[:, 1], [25, 75])]
    return out


def main():
    seeds = args.seeds if args.seeds is not None else ([99] if args.profile == 'codetest' else [1, 2, 3, 4, 5])
    tag = 'sn_codetest_seed99' if args.profile == 'codetest' else 'sn_negative'
    out = args.out or os.path.join(ROOT, 'results', f"{datetime.date.today().isoformat()}_{tag}")
    cdir = os.path.join(ROOT, 'centroids', os.path.basename(os.path.normpath(out)))
    runs_path, meta_path = os.path.join(out, 'runs.jsonl'), os.path.join(out, 'meta.json')
    done = set()
    if os.path.exists(out):
        if not args.resume:
            sys.exit(f"{out} exists: stored results are not overwritten (use --resume, or --out)")
        if os.path.exists(runs_path):
            done = {(r['dataset'], r['k'], r['arm'], r['seed']) for r in map(json.loads, open(runs_path))}
    os.makedirs(out, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    dev = torch.device('cuda')
    data = {nm: uci_data.load(nm) for nm in CONFIGS}
    git = lambda *a: subprocess.run(('git', '-C', ROOT) + a, capture_output=True, text=True).stdout.strip()
    import triton
    prop = torch.cuda.get_device_properties(0)
    meta = dict(script='at_scale/sn_negative.py', profile=args.profile, T=T, seeds=seeds,
                configs={nm: list(ks) for nm, ks in CONFIGS.items()}, arms=ARMS, data={nm: d['info'] for nm, d in data.items()},
                centroids_folder=os.path.relpath(cdir, ROOT), started=datetime.datetime.now().isoformat(timespec='seconds'),
                host=platform.node(), gpu=f"{prop.name}, {prop.total_memory / 2 ** 30:.2f} GiB",
                versions=dict(python=platform.python_version(), numpy=np.__version__, faiss=faiss.__version__,
                              faiss_install='PyPI wheel faiss-cpu, not built from source', torch=torch.__version__,
                              triton=triton.__version__),
                git_commit=git('rev-parse', '--short', 'HEAD'),
                git_dirty=bool(git('status', '--porcelain', '--untracked-files=no')))
    if not os.path.exists(meta_path):
        with open(meta_path, 'x') as f:
            json.dump(meta, f, indent=1)
    print(json.dumps(meta, indent=1), flush=True)
    for nm, ks in CONFIGS.items():
        X, Xte = data[nm]['train'], data[nm]['test']
        N = len(X)
        xg = torch.from_numpy(X).to(dev)
        xn = (xg * xg).sum(1)
        tg = torch.from_numpy(Xte).to(dev)
        sets = dict(test=(tg, (tg * tg).sum(1)))
        for K in ks:
            B, a0 = _resolve_recipe(N, K, T, 'throughput', None, None)
            for seed in seeds:
                c0 = xg[torch.randperm(N, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)[:K]].clone()
                for arm in ['lloyd25'] + list(ARMS):
                    if (nm, K, arm, seed) in done:
                        continue
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    OBS.update(x=xg, xn=xn, rec=[])
                    if arm == 'lloyd25':
                        C = gd.lloyd(xg, xn, c0, 25)
                        rec = dict(updates=25)
                    else:
                        C, rec = gd.run(xg, xn, c0, seed, T, **ARMS[arm])
                    torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    obs = OBS['rec']
                    OBS.update(x=None, xn=None, rec=None)
                    r = dict(dataset=nm, k=K, arm=arm, seed=seed, n=N, d=int(X.shape[1]), T=T, B=B, alpha0=a0,
                             B_per_centroid=B / K, window_per_centroid=(2 - a0) * B / (a0 * K),
                             finite=bool(torch.isfinite(C).all()))
                    r.update(gd.score_sets(xg, xn, sets, C))
                    r.update(rec)
                    if obs:
                        ratios = np.array([v for o in obs for v in o['ratio']], dtype=np.float64)
                        r['duplicates'] = dict(checks=len(obs), targets=int(sum(o['targets'] for o in obs)),
                                               dup=int(sum(o['dup'] for o in obs)), nan=int(sum(o['nan'] for o in obs)),
                                               ratio_quartiles=[float(v) for v in np.nanpercentile(ratios, [25, 50, 75])],
                                               share_median=float(np.median([v for o in obs for v in o['share']])),
                                               calib_n=int(sum(o['calib_n'] for o in obs)),
                                               calib_dup=int(sum(o['calib_dup'] for o in obs)), per_check=obs)
                    if arm == 'lloyd25' and seed == seeds[0]:
                        lab, _ = gd.assign(xg, C, xn)
                        r['dimension'] = dimension(X, lab.cpu().numpy(), K)
                    r['seconds'] = t1 - t0
                    with open(os.path.join(cdir, f"{nm}_k{K}_{arm}_seed{seed}.npy"), 'xb') as f:
                        np.save(f, C.float().cpu().numpy())
                    with open(runs_path, 'a') as f:
                        f.write(json.dumps(r) + '\n')
                    dup = r.get('duplicates')
                    dim = r.get('dimension', {}).get('ge200', {})
                    print(f"seed {seed} {nm:<9} k {K:>5} {arm:<8} train {r['train_mse']:.6g} test {r['test_mse_test']:.6g}; "
                          f"starved {r['final']['starved']:>4}; revivals {r.get('revivals', {}).get('total', 0):>5}"
                          + (f"; dup {dup['dup']}/{dup['targets']}" if dup else '')
                          + (f"; D plugin {dim.get('plugin')} ({dim.get('clusters')} clusters)" if dim else '')
                          + f"; {r['seconds']:.1f}s", flush=True)
        del xg, xn, tg, sets
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
