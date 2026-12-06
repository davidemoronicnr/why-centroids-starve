"""Code test for S1 (21 Nov 2026), run before at_scale/s1_starvation.py was written. Not a registered experiment.

Questions: (1) does a loop that drives the authors' GPU class batch by batch (begin / accumulate / update /
end_epoch / finalize) reproduce its train()? (2) can the variants S1 needs be fed through that loop: the
library's statistics on shuffled batches ("epoch"), our own float32 statistics on the same batches
("epoch_own"), independent batches drawn with replacement ("iid"), and every update on the full data, its
statistics scaled by B_t/n ("full")?
Setting: DEEP*, n = 250,000, k = 4,096, T = 3, seed 99 (outside every registered seed), no revival; check (1)
in BF16, which is deterministic; the variants in FP32 (QuantizedEmeans, quantizer=None).

Run:  python at_scale/s1_feasibility.py OUT      (OUT must not exist)
"""
import os, sys, time
OUT = sys.argv[1]
if os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten")
_lines = []
def print(*a, **kw):                                   # noqa: A001  (also store every printed line)
    s = ' '.join(str(x) for x in a); _lines.append(s); __builtins__.print(s, flush=True)
os.environ['OPENBLAS_NUM_THREADS'] = '4'
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deep_data
from faiss.contrib.e_means import Emeans, QuantizedEmeans
from faiss.contrib.e_means.base import _epoch_seed
from faiss.contrib.e_means.e_means_torch import _torch_generator
torch.backends.cuda.matmul.allow_tf32 = False

n, k, T, seed = 250_000, 4_096, 3, 99
X, Xte = deep_data.load(n)
xg = torch.from_numpy(X.copy()).cuda(); d = xg.shape[1]
c0 = xg[torch.randperm(n, generator=torch.Generator(device='cuda').manual_seed(seed), device='cuda')[:k]].clone()

@torch.no_grad()
def assign(x, c, chunk=16384):
    cn = (c.double() ** 2).sum(1).float()
    lab = torch.empty(x.shape[0], dtype=torch.int64, device=x.device)
    for s in range(0, x.shape[0], chunk):
        p = x[s:s + chunk] @ c.t(); p.mul_(-2.0).add_(cn[None, :]); lab[s:s + chunk] = p.argmin(1)
    return lab

def stats_of(rows, lab, scale=1.0):
    buf = torch.zeros((k, d + 1), dtype=torch.float32, device='cuda')
    buf[:, :-1].index_add_(0, lab, rows); buf[:, -1].index_add_(0, lab, torch.ones_like(lab, dtype=torch.float32))
    if scale != 1.0: buf.mul_(scale)
    return dict(sums=buf[:, :-1], counts=buf[:, -1], objective=torch.zeros((), dtype=torch.float64, device='cuda'), n=None)

def drive(m, mode):
    m.begin(n, c0)
    B = m.recipe['batch_size']; g = torch.Generator(device='cuda').manual_seed(10_000 + seed)
    for epoch, rows in enumerate(m.recipe['epoch_rows']):
        order = torch.randperm(n, generator=_torch_generator(xg.device, _epoch_seed(seed, epoch)), device=xg.device)
        for begin in range(0, rows, B):
            bt = min(B, rows - begin)
            if mode == 'epoch':
                m.update(m.accumulate(xg[order[begin:begin + bt]]))
            elif mode == 'iid':
                m.update(m.accumulate(xg[torch.randint(0, n, (bt,), generator=g, device='cuda')]))
            elif mode == 'epoch_own':
                rows_ = xg[order[begin:begin + bt]]; st = stats_of(rows_, assign(rows_, m.current_centroids())); st['n'] = bt; m.update(st)
            elif mode == 'full':
                st = stats_of(xg, assign(xg, m.current_centroids()), bt / n); st['n'] = bt; m.update(st)
        m.end_epoch()
    return m.finalize()

def score(C):
    lab = assign(xg, C); sz = torch.bincount(lab, minlength=k)
    labt = assign(torch.from_numpy(Xte).cuda(), C)
    te = float(((torch.from_numpy(Xte).cuda().double() - C[labt].double()) ** 2).sum(1).mean())
    tr = float(((xg.double() - C[lab].double()) ** 2).sum(1).mean())
    return f"train {tr:.6f} test {te:.6f} <5%mean {int((sz < 0.05 * n / k).sum()):>5} <10 {int((sz < 10).sum()):>5}"

kw = dict(nepochs=T, batch_law='throughput', seed=seed, unused_threshold=0.0)
# 1. loop logic: a manual recipe (alpha0 not the law's) makes train() run eagerly; BF16 is deterministic
a_manual = 0.3
m1 = Emeans(d, k, alpha0=a_manual, batch_size=16384, **{x: kw[x] for x in ('nepochs', 'seed', 'unused_threshold')})
C1, _ = m1.train(xg, init_centroids=c0)
m2 = Emeans(d, k, alpha0=a_manual, batch_size=16384, **{x: kw[x] for x in ('nepochs', 'seed', 'unused_threshold')})
C2 = drive(m2, 'epoch')
print("BF16, manual recipe: driven loop == train():", bool(torch.equal(C1, C2)), "| max |diff|", float((C1 - C2).abs().max()))
# 2. law recipe: train() uses graph replay; compare with the driven loop
m1 = Emeans(d, k, **kw); C1, _ = m1.train(xg, init_centroids=c0)
m2 = Emeans(d, k, **kw); C2 = drive(m2, 'epoch')
print("BF16, law recipe:    driven loop == train():", bool(torch.equal(C1, C2)), "| max |diff|", float((C1 - C2).abs().max()))
print("  train():", score(C1)); print("  driven: ", score(C2))
# 3. the FP32 class through the four modes
for mode in ('epoch', 'epoch_own', 'iid', 'full'):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    C = drive(QuantizedEmeans(d, k, quantizer=None, **kw), mode)
    torch.cuda.synchronize()
    print(f"FP32 {mode:<10} {score(C)}  {time.perf_counter() - t0:5.1f}s")
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
open(OUT, 'x').write('\n'.join(_lines) + '\n')
