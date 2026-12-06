"""Shared driver for the steps run on the laptop GPU from 22 Nov 2026 on (S-H at the paper's setting, S3).

The authors' GPU class (faiss.contrib.e_means.QuantizedEmeans, quantizer=None: FP32 assignment) is driven batch by
batch through its public loop (begin / accumulate / update / end_epoch / finalize), as in s1_starvation.py, whose
loop was checked to reproduce the class's train() bit for bit (results/2026-11-21_s1_codetest_seed99/). On top:

  modes         'epoch_lib'  the library's statistics on the library's shuffles (the e-means update)
                'epoch_own'  the same shuffles, statistics from our float32 assignment (S1: identical results)
                'iid_lib'    the library's statistics on independent batches drawn with replacement
                'full'       every update on the full data: our sums and counts of all rows scaled by B_t / n
  rule          'nearest', or 'hartigan_kish': argmin_j w_j |x - c_j|^2, w_j = m_j / (m_j + 1), m_j = N_j^2 / Q_j,
                floor 1, N_j the library's masses, Q_j <- (1 - a)^2 Q_j + a^2 n_j tracked here from Q_j(0) = N_j(0)^2;
                at a split the donor and the child get Q_donor / 4 (the AT_SCALE_PLAN.md entry S-H). Only with
                'epoch_own' (the library's own assignment is nearest-centroid).
  start         'random' (the given starts) or 'lloyd1' (one Lloyd iteration applied to them)
  warm          masses set after begin() to B p_j of the starting partition (the private attribute _usage)
  revival       the library's mass-based revival at unused_threshold tau (0 = off); every revival is observed by a
                wrapper around the private _choose_splits that changes nothing

Added on 22 Nov 2026, afternoon, for at_scale/sh_decompose.py (the behaviour of every earlier call is unchanged):
  rule          'hartigan_hm': the rule of h-means' EMA passes (github.com/heldernoid/hmeans, commit f7a11428,
                hmeans/hmeans.py _ema_passes and _hartigan_assign; technical note section 4.3): size N^_j = N_j n / B;
                join cost N^_j / (N^_j + 1) |x - c_j|^2, infinite when N_j == 0; stay cost for the row's current
                cluster a, N^_a / (N^_a - 1) |x - c_a|^2 if N^_a > 1, else 0; the current cluster of a row is its label
                at its previous visit, and the rule applies to a batch only when every row of it has one (so the first
                epoch is nearest-centroid)
                'hartigan_count': as 'hartigan_kish' with the decayed mass N_j in place of m_j (floor 1)
  until         the Hartigan rule only for updates 1..until, nearest-centroid afterwards (Kish's Q is tracked
                throughout)
  timing        wall-clock of each update (GPU synchronised), checkpoints excluded
  revivals      the donors and targets of one check are asserted distinct (the library draws donors by top-k of
                Gumbel keys, so they are distinct by construction; a repeated index would make Q[src] / 4 apply once)
  hartigan_full Hartigan's k-means without mini-batches; score_sets: test MSE on several test sets

Measurements: starved fraction and sizes at checkpoints; revivals at each check, with the first-batch counts of the
revived clusters; train and test MSE (nearest centroid in float32, distance by direct difference in float64); Lloyd
iterations from any codebook; and the split-merge audit of AT_SCALE_PLAN.md (S3, entry of 22 Nov), with PISCES's own
count r_P alongside.
"""
import math
import time

import numpy as np
import torch
from faiss.contrib.e_means import QuantizedEmeans
from faiss.contrib.e_means.base import _epoch_seed, _resolve_recipe, _scheduled_alpha, _INIT_USAGE
from faiss.contrib.e_means.e_means_torch import _torch_generator

CHUNK = 4096
CHECK = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]


@torch.no_grad()
def assign(x, c, xn, w=None):
    """Nearest centroid in float32 (w None) or argmin_j w_j |x - c_j|^2; returns (labels, squared distance or
    weighted squared distance)."""
    cn = (c * c).sum(1)
    n = x.shape[0]
    lab = torch.empty(n, dtype=torch.int64, device=x.device)
    dist = torch.empty(n, dtype=torch.float32, device=x.device)
    for s in range(0, n, CHUNK):
        p = torch.addmm(cn[None, :], x[s:s + CHUNK], c.t(), beta=1, alpha=-2)
        p.add_(xn[s:s + CHUNK][:, None]).clamp_min_(0)
        if w is not None:
            p.mul_(w[None, :])
        dist[s:s + CHUNK], lab[s:s + CHUNK] = p.min(1)
    return lab, dist


@torch.no_grad()
def assign2(x, c, xn):
    """Nearest and second-nearest centroid of every row (float32) with their squared distances."""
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
def stats(rows, lab, k, scale=1.0):
    """Sums and counts in the library's layout: one k x (d+1) float32 buffer."""
    d = rows.shape[1]
    buf = torch.zeros((k, d + 1), dtype=torch.float32, device=rows.device)
    buf[:, :-1].index_add_(0, lab, rows)
    buf[:, -1].index_add_(0, lab, torch.ones(lab.shape[0], dtype=torch.float32, device=rows.device))
    if scale != 1.0:
        buf.mul_(scale)
    return buf


@torch.no_grad()
def mse64(x, c, lab, chunk=65536):
    tot = torch.zeros((), dtype=torch.float64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        diff = x[s:s + chunk].double() - c[lab[s:s + chunk]].double()
        tot += (diff * diff).sum()
    return float(tot) / x.shape[0]


def sizes(lab, k, n):
    sz = torch.bincount(lab, minlength=k)
    return dict(starved=int((sz < 0.05 * n / k).sum()), lt10=int((sz < 10).sum()), empty=int((sz == 0).sum()),
                imbalance=float(k * (sz.double() ** 2).sum() / n ** 2))


# The Kish effective size m_j = N_j^2 / Q_j of a moving-average centroid and the weight w_j = m_j / (m_j + 1).
# Factored out of run() on 29 Nov 2026 (brief of 29 Nov, block 4) without changing the arithmetic, so that
# tests/test_kish.py tests the code the runs used. N_j are the library's masses (float32), Q_j is kept in float64.
def kish_start(usage):
    """Q at the start: a starting centroid is one row, so m = N^2 / Q = 1."""
    return usage.double() ** 2


def kish_weight(usage, Q):
    """w_j = m_j / (m_j + 1), m_j = max(N_j^2 / Q_j, 1), as float32."""
    mm = torch.clamp_min(usage.double() ** 2 / Q, 1.0)
    return (mm / (mm + 1.0)).float()


def kish_update(Q, a, counts):
    """One update with step a and the batch's counts n_j: Q <- (1 - a)^2 Q + a^2 n_j."""
    return (1 - a) ** 2 * Q + a * a * counts


def kish_split(Q, src, tgt):
    """A revival split of donor src into src and tgt: both get Q_src / 4, in place. The library halves N_src for
    both, so m is unchanged: donor and child keep the donor's m (the convention of the S-H entry of the plan)."""
    Q[src] = Q[src] / 4
    Q[tgt] = Q[src]
    return Q


@torch.no_grad()
def lloyd(x, xn, c, iters):
    """Lloyd's algorithm from c (float32 assignment; empty clusters keep their centroid)."""
    k = c.shape[0]
    c = c.clone()
    for _ in range(iters):
        lab, _ = assign(x, c, xn)
        buf = stats(x, lab, k)
        cnt = buf[:, -1]
        c = torch.where((cnt > 0)[:, None], buf[:, :-1] / cnt.clamp_min(1)[:, None], c)
    return c


@torch.no_grad()
def score(x, xn, xte, xten, c):
    k = c.shape[0]
    lab, _ = assign(x, c, xn)
    labt, _ = assign(xte, c, xten)
    return dict(train_mse=mse64(x, c, lab), test_mse=mse64(xte, c, labt), final=sizes(lab, k, x.shape[0]))


@torch.no_grad()
def run(x, xn, c0, seed, T, mode='epoch_lib', rule='nearest', tau=0.0, B=None, alpha0=None, start='random',
        warm=False, check=CHECK, until=None):
    """One driven run of the authors' class. Returns (final centroids, record)."""
    assert mode in ('epoch_lib', 'epoch_own', 'iid_lib', 'full')
    assert rule in ('nearest', 'hartigan_kish', 'hartigan_hm', 'hartigan_count')
    assert rule == 'nearest' or mode == 'epoch_own'
    n, d = x.shape
    k = c0.shape[0]
    dev = x.device
    B_law, a_law = _resolve_recipe(n, k, T, 'throughput', None, None)
    B = B_law if B is None else int(B)
    a0 = a_law if alpha0 is None else float(alpha0)
    kw = dict(nepochs=T, seed=seed, unused_threshold=tau, quantizer=None)
    m = (QuantizedEmeans(d, k, batch_law='throughput', **kw) if (B, a0) == (B_law, a_law)
         else QuantizedEmeans(d, k, batch_size=B, alpha0=a0, **kw))
    if start == 'lloyd1':
        cs = lloyd(x, xn, c0, 1)
    else:
        cs = c0
    m.begin(n, cs)
    r = m.recipe
    assert r['batch_size'] == B and abs(r['alpha0'] - a0) < 1e-12 and r['unused_threshold'] == tau
    if warm:
        lab_s, _ = assign(x, cs, xn)
        share = torch.bincount(lab_s, minlength=k).float() / n
        m._usage.copy_(torch.clamp_min(B * share, _INIT_USAGE))
    M, Bs = r['total_steps'], r['batch_size']
    Q = kish_start(m._usage)
    pending, revivals, state = [], [], dict(u=0, nj=None)
    choose = m._choose_splits

    def spy(rng):
        src, tgt = choose(rng)
        if src is not None:
            sl, tl = src.long(), tgt.long()
            assert torch.unique(sl).numel() == sl.numel() and torch.unique(tl).numel() == tl.numel(), "repeated index"
            assert not bool(torch.isin(sl, tl).any()), "a donor is also a target"
            pending.append((sl.clone(), tl.clone()))
            nj = state['nj']
            nt = nj[tgt.long()] if nj is not None else None
            revivals.append(dict(u=state['u'], splits=int(len(tgt)),
                                 nj_le1=float((nt <= 1).double().mean()) if nt is not None else None))
        return src, tgt

    m._choose_splits = spy
    gen = torch.Generator(device=dev).manual_seed(1_000_003 * seed + 17)
    at = set(u for u in check if u < M) | {M}
    cks = [dict(u='start', **sizes(assign(x, c0, xn)[0], k, n))]
    if start == 'lloyd1':
        cks.append(dict(u=0, **sizes(assign(x, cs, xn)[0], k, n)))
    prev = torch.full((n,), -1, dtype=torch.int64, device=dev) if rule == 'hartigan_hm' else None
    t_upd = []
    u = 0
    for epoch, rows in enumerate(r['epoch_rows']):
        order = torch.randperm(n, generator=_torch_generator(dev, _epoch_seed(seed, epoch)), device=dev)
        for begin in range(0, rows, Bs):
            bt = min(Bs, rows - begin)
            state['u'] = u + 1
            a = _scheduled_alpha(a0, u, M)
            torch.cuda.synchronize(dev)
            t_start = time.perf_counter()
            rule_u = rule if (until is None or u + 1 <= until) else 'nearest'
            if mode in ('epoch_lib', 'iid_lib'):
                idx = order[begin:begin + bt] if mode == 'epoch_lib' else torch.randint(0, n, (bt,), generator=gen, device=dev)
                st = m.accumulate(x[idx])
                counts = st['counts'].detach().double().clone()
                if u == 0:
                    state['nj'] = counts.round().long()
                m.update(st)
            else:
                C = m.current_centroids()
                w = None
                if rule_u == 'hartigan_kish':
                    w = kish_weight(m._usage, Q)
                elif rule_u == 'hartigan_count':
                    mm = torch.clamp_min(m._usage.double(), 1.0)
                    w = (mm / (mm + 1.0)).float()
                if mode == 'epoch_own':
                    idx = order[begin:begin + bt]
                    rows_ = x[idx]
                    if rule_u == 'hartigan_hm' and bool((prev[idx] >= 0).all()):
                        lab = assign_hm(rows_, C, xn[idx], m._usage.float() * (n / Bs), prev[idx])
                    else:
                        lab, _ = assign(rows_, C, xn[idx], w)
                    if prev is not None:
                        prev[idx] = lab
                    buf = stats(rows_, lab, k)
                else:
                    lab, _ = assign(x, C, xn)
                    buf = stats(x, lab, k, bt / n)
                counts = buf[:, -1].double().clone()
                if u == 0:
                    state['nj'] = counts.round().long()
                m.update(dict(sums=buf[:, :-1], counts=buf[:, -1], n=bt,
                              objective=torch.zeros((), dtype=torch.float64, device=dev)))
            Q = kish_update(Q, a, counts)
            for src, tgt in pending:
                Q = kish_split(Q, src, tgt)
            pending.clear()
            torch.cuda.synchronize(dev)
            t_upd.append(time.perf_counter() - t_start)
            u += 1
            if u in at:
                cks.append(dict(u=u, **sizes(assign(x, m.current_centroids(), xn)[0], k, n)))
        m.end_epoch()
    kish = (m._usage.double() ** 2 / Q).clamp_min(1.0)
    C = m.finalize().detach().float().contiguous()
    cks.append(dict(u='closing', **sizes(assign(x, C, xn)[0], k, n)))
    alphas = [_scheduled_alpha(a0, s_, M) for s_ in range(M)]
    rec = dict(mode=mode, rule=rule, tau=tau, start=start, warm=warm, B=int(Bs), alpha0=float(a0), updates=int(M),
               sum_alpha=float(sum(alphas)), window_per_cluster_peak=(2 - a0) * Bs / (a0 * k), checkpoints=cks,
               revivals=dict(total=int(m.n_splits), per_check=[(rv['u'], rv['splits']) for rv in revivals],
                             first_check_nj_le1=revivals[0]['nj_le1'] if revivals else None),
               nj_le1_all=float((state['nj'] <= 1).double().mean()) if state['nj'] is not None else None,
               kish_m_median=float(kish.median()), kish_m_q10=float(torch.quantile(kish.float(), 0.1)),
               until=until, time_updates_s=float(sum(t_upd)), time_per_update_median_s=float(np.median(t_upd)))
    return C, rec


@torch.no_grad()
def assign_hm(x, c, xn, nhat, old):
    """The rule of h-means' EMA passes (hmeans/hmeans.py, _hartigan_assign, commit f7a11428): join cost
    g_j |x - c_j|^2 with g_j = N^_j / (N^_j + 1), infinite for N^_j == 0; the stay cost of the row's current cluster a,
    N^_a / (N^_a - 1) |x - c_a|^2 if N^_a > 1 else 0, written into column a; argmin. Returns the labels."""
    n = x.shape[0]
    g = torch.where(nhat > 0, nhat / (nhat + 1.0), torch.full_like(nhat, float('inf')))
    empty = ~torch.isfinite(g)
    gf = torch.where(empty, torch.zeros_like(g), g)
    cn = (c * c).sum(1)
    lab = torch.empty(n, dtype=torch.int64, device=x.device)
    for s in range(0, n, CHUNK):
        xs, o = x[s:s + CHUNK], old[s:s + CHUNK]
        p = torch.addmm(cn[None, :], xs, c.t(), beta=1, alpha=-2)
        p.add_(xn[s:s + CHUNK][:, None]).mul_(gf[None, :])
        if bool(empty.any()):
            p[:, empty] = float('inf')
        d_old = ((xs - c[o]) ** 2).sum(1)
        n_old = nhat[o]
        stay = torch.where(n_old > 1.0, d_old * n_old / (n_old - 1.0).clamp_min(1e-6), torch.zeros_like(d_old))
        p.scatter_(1, o[:, None], stay[:, None])
        lab[s:s + CHUNK] = p.argmin(1)
    return lab


@torch.no_grad()
def hartigan_full(x, xn, c0, passes=25, chunk=4096, seed=0):
    """Hartigan's k-means without mini-batches: the partition of the nearest start, its means, then `passes` passes
    over the rows in a random order (RandomState(1000 * seed + pass)), in chunks of `chunk` rows. A row joins the
    cluster b minimising n_b / (n_b + 1) |x - c_b|^2 if that is below its stay cost n_a / (n_a - 1) |x - c_a|^2
    (0 when n_a <= 1, so a singleton is never emptied); empty clusters cannot be joined. Counts and sums are exact and
    updated after each chunk, and the means recomputed. Returns (centroids, moves per pass)."""
    n, d = x.shape
    k = c0.shape[0]
    dev = x.device
    lab, _ = assign(x, c0, xn)
    sums = torch.zeros((k, d), dtype=torch.float64, device=dev).index_add_(0, lab, x.double())
    cnt = torch.bincount(lab, minlength=k).double()
    c = torch.where((cnt > 0)[:, None], (sums / cnt.clamp_min(1)[:, None]).float(), c0)
    moves = []
    for p_ in range(passes):
        order = torch.from_numpy(np.random.RandomState(1000 * seed + p_).permutation(n)).to(dev)
        nmov = 0
        for s in range(0, n, chunk):
            idx = order[s:s + chunk]
            xs, a_ = x[idx], lab[idx]
            g = cnt / (cnt + 1.0)
            cost = torch.addmm((c * c).sum(1)[None, :], xs, c.t(), beta=1, alpha=-2)
            cost.add_(xn[idx][:, None]).clamp_min_(0).mul_(g.float()[None, :])
            cost[:, cnt == 0] = float('inf')
            d_old = ((xs - c[a_]) ** 2).sum(1)
            na = cnt[a_].float()
            stay = torch.where(na > 1.0, d_old * na / (na - 1.0).clamp_min(1e-6), torch.zeros_like(d_old))
            cost.scatter_(1, a_[:, None], stay[:, None])
            b_ = cost.argmin(1)
            mv = b_ != a_
            if bool(mv.any()):
                im, fa, tb = idx[mv], a_[mv], b_[mv]
                xm = x[im].double()
                sums.index_add_(0, fa, -xm); sums.index_add_(0, tb, xm)
                one = torch.ones(im.numel(), dtype=torch.float64, device=dev)
                cnt.index_add_(0, fa, -one); cnt.index_add_(0, tb, one)
                lab[im] = tb
                ch = torch.unique(torch.cat([fa, tb]))
                c[ch] = torch.where((cnt[ch] > 0)[:, None], (sums[ch] / cnt[ch].clamp_min(1)[:, None]).float(), c[ch])
                nmov += int(im.numel())
        moves.append(nmov)
    return c, moves


@torch.no_grad()
def score_sets(x, xn, sets, c):
    """Train MSE and sizes on x, and the test MSE on every set of `sets` (name -> (rows, squared norms))."""
    k = c.shape[0]
    lab, _ = assign(x, c, xn)
    out = dict(train_mse=mse64(x, c, lab), final=sizes(lab, k, x.shape[0]))
    for name, (xt, xtn) in sets.items():
        out[f'test_mse_{name}'] = mse64(xt, c, assign(xt, c, xtn)[0])
    return out


@torch.no_grad()
def audit(x, xn, c, pisces_seed=0, lloyd_iters=10, eig_batch=1024, cov_chunk=8192):
    """The split-merge audit of AT_SCALE_PLAN.md (S3, entry of 22 Nov), and PISCES's count r_P (their swap_audit)."""
    n, d = x.shape
    k = c.shape[0]
    dev = x.device
    l1, d1, l2, d2 = assign2(x, c, xn)
    sse = float(d1.double().sum())
    cost = torch.zeros(k, dtype=torch.float64, device=dev).index_add_(0, l1, (d2 - d1).double())
    cnt = torch.bincount(l1, minlength=k)
    # covariance of every cluster around its mean, exact top eigenpair
    sums = torch.zeros((k, d), dtype=torch.float64, device=dev).index_add_(0, l1, x.double())
    mu = (sums / cnt.clamp_min(1)[:, None].double()).float()
    cov = torch.zeros((k, d * d), dtype=torch.float32, device=dev)
    for s in range(0, n, cov_chunk):
        xc = x[s:s + cov_chunk] - mu[l1[s:s + cov_chunk]]
        cov.index_add_(0, l1[s:s + cov_chunk], torch.einsum('ni,nj->nij', xc, xc).reshape(-1, d * d))
    cov = cov.view(k, d, d) / cnt.clamp_min(1)[:, None, None].float()
    lam1 = torch.zeros(k, dtype=torch.float32, device=dev)
    u1 = torch.zeros((k, d), dtype=torch.float32, device=dev)
    for s in range(0, k, eig_batch):
        ev, evec = torch.linalg.eigh(cov[s:s + eig_batch].double())
        lam1[s:s + eig_batch] = ev[:, -1].float()
        u1[s:s + eig_batch] = evec[:, :, -1].float()
    del cov
    off = torch.sqrt(2 * lam1.clamp_min(0) / math.pi)[:, None] * u1
    cp, cm = c + off, c - off
    d0 = torch.empty(n, dtype=torch.float32, device=dev)          # |x - c_j|^2 by direct difference
    for s in range(0, n, 65536):
        d0[s:s + 65536] = ((x[s:s + 65536] - c[l1[s:s + 65536]]) ** 2).sum(1)
    for _ in range(lloyd_iters + 1):
        side = torch.empty(n, dtype=torch.bool, device=dev)
        dmin = torch.empty(n, dtype=torch.float32, device=dev)
        for s in range(0, n, 65536):
            xs, ls = x[s:s + 65536], l1[s:s + 65536]
            dp = ((xs - cp[ls]) ** 2).sum(1); dm = ((xs - cm[ls]) ** 2).sum(1)
            side[s:s + 65536] = dp < dm
            dmin[s:s + 65536] = torch.minimum(dp, dm)
        if _ == lloyd_iters:
            break
        grp = l1 * 2 + side.long()                       # 2j + 1: the + child of cluster j
        gs = torch.zeros((2 * k, d), dtype=torch.float64, device=dev).index_add_(0, grp, x.double())
        gc = torch.bincount(grp, minlength=2 * k).double()
        newc = (gs / gc.clamp_min(1)[:, None]).float().view(k, 2, d)
        has = (gc > 0).view(k, 2)
        cp = torch.where(has[:, 1:2], newc[:, 1], cp)
        cm = torch.where(has[:, 0:1], newc[:, 0], cm)
    sse_j = torch.zeros(k, dtype=torch.float64, device=dev).index_add_(0, l1, d0.double())
    sse2_j = torch.zeros(k, dtype=torch.float64, device=dev).index_add_(0, l1, dmin.double())
    gain = torch.where(cnt >= 2, sse_j - sse2_j, torch.zeros_like(sse_j))
    cost_np, gain_np = cost.cpu().numpy(), gain.cpu().numpy()
    ca, gd = np.argsort(cost_np, kind='stable'), np.argsort(-gain_np, kind='stable')
    better = gain_np[gd] > cost_np[ca]
    r = int(better.sum())
    overlap = int(len(set(ca[:r].tolist()) & set(gd[:r].tolist())))
    gain_total = float((gain_np[gd][:r] - cost_np[ca][:r]).sum() / sse)
    # PISCES's procedure (benchmarks/mechanism_analysis.py, swap_audit, commit c09a3f48 of their repository)
    e = x - c[l1]
    uu = torch.from_numpy(np.random.RandomState(pisces_seed).standard_normal((k, d)).astype('float32')).to(dev)
    for _ in range(5):
        uu = uu / uu.norm(dim=1, keepdim=True).clamp_min(1e-12)
        p = (e * uu[l1]).sum(1)
        uu = torch.zeros((k, d), dtype=torch.float32, device=dev).index_add_(0, l1, e * p[:, None])
    uu = uu / uu.norm(dim=1, keepdim=True).clamp_min(1e-12)
    p = (e * uu[l1]).sum(1)
    gp = (2 / math.pi * torch.zeros(k, dtype=torch.float64, device=dev).index_add_(0, l1, p.double() ** 2)).cpu().numpy()
    l1n, l2n = l1.cpu().numpy(), l2.cpu().numpy()
    order = np.argsort(l1n, kind='stable')
    bounds = np.concatenate([[0], np.cumsum(np.bincount(l1n, minlength=k))])
    rich, cheap = np.argsort(-gp, kind='stable'), np.argsort(cost_np, kind='stable')
    blocked = np.zeros(k, bool)
    moves, total, ci = 0, 0.0, 0
    for j in rich:
        if blocked[j]:
            continue
        while ci < k and (blocked[cheap[ci]] or cheap[ci] == j):
            ci += 1
        if ci >= k or gp[j] <= cost_np[cheap[ci]]:
            break
        t = cheap[ci]; ci += 1; moves += 1; total += gp[j] - cost_np[t]
        blocked[j] = blocked[t] = True
        blocked[np.unique(l2n[order[bounds[t]:bounds[t + 1]]])] = True
    q = lambda v: [float(np.quantile(v, z)) for z in (0.0, 0.01, 0.1, 0.5, 0.9, 0.99)]
    return dict(r=r, overlap=overlap, gain_total_frac=gain_total, r_P=int(moves), gain_P_total_frac=float(total / sse),
                sse=sse, cost_quantiles_frac=q(cost_np / sse), gain_quantiles_frac=q(gain_np / sse))
