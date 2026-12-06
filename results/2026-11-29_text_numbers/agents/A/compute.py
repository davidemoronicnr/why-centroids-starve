"""Scratch recomputation of the numbers of main.tex lines 511-833 from stored runs (read-only)."""
import json, math, statistics, glob, os
MED = statistics.median
R = './results/'


def load(folder, pat='runs*.jsonl'):
    rows = []
    for f in sorted(glob.glob(R + folder + '/' + pat)):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def by(rows, key='variant', **kw):
    out = {}
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            out.setdefault(r[key], {})[r['seed']] = r
    return out


def rel(a, b):
    return 100.0 * (a / b - 1)


def paired(A, B, fa, fb=None):
    fb = fb or fa
    v = [rel(A[s][fa], B[s][fb]) for s in sorted(A) if s in B]
    return MED(v), min(v), max(v), len(v)


def ck(r, u):
    for c in r['checkpoints']:
        if c['u'] == u:
            return c['starved']
    raise KeyError(u)


def show(name, *vals):
    print(f"{name:<60}", *[repr(v) for v in vals])


k = 16384
# ---------------- sh_paper
sh = by(load('2026-11-22_sh_paper'))
L = sh['lloyd25']
show('sh lloyd25 train median', MED([r['train_mse'] for r in L.values()]))
show('sh lloyd25 test median', MED([r['test_mse'] for r in L.values()]))
st = [r['final']['starved'] for r in sh['L_norev'].values()]
show('sh L_norev starved counts', sorted(st))
show('sh L_norev starved median %, min, max', 100 * MED(st) / k, 100 * min(st) / k, 100 * max(st) / k)
show('sh lloyd25 starved median %', 100 * MED([r['final']['starved'] for r in L.values()]) / k)
for v in ('L_norev', 'H_norev', 'H_rev', 'L_rev'):
    for u in (1, 2, 3, 4, 6, 48):
        show(f'sh {v} ckpt u={u} median %', 100 * MED([ck(r, u) for r in sh[v].values()]) / k)
    show(f'sh {v} final starved counts', sorted(r['final']['starved'] for r in sh[v].values()))
show('sh revivals H_rev median', MED([r['revivals']['total'] for r in sh['H_rev'].values()]))
show('sh revivals L_rev median', MED([r['revivals']['total'] for r in sh['L_rev'].values()]))
show('pred3 H_norev vs H_rev train', paired(sh['H_norev'], sh['H_rev'], 'train_mse'))
show('pred3 L_norev vs L_rev train', paired(sh['L_norev'], sh['L_rev'], 'train_mse'))
show('pred5 H_rev vs L_rev train', paired(sh['H_rev'], sh['L_rev'], 'train_mse'))
show('pred5 H_rev vs L_rev test', paired(sh['H_rev'], sh['L_rev'], 'test_mse'))
show('H_norev vs L_rev train (sh)', paired(sh['H_norev'], sh['L_rev'], 'train_mse'))
show('H_rev vs lloyd25 train', paired(sh['H_rev'], L, 'train_mse'))
show('H_norev vs lloyd25 train', paired(sh['H_norev'], L, 'train_mse'))
show('L_rev vs lloyd25 train', paired(sh['L_rev'], L, 'train_mse'))
for v in ('lloyd25', 'L_rev', 'H_rev', 'H_norev'):
    show(f'audit r_P median {v}', MED([r['audit']['r_P'] for r in sh[v].values()]), len(sh[v]))
show('first_check_nj_le1 L_rev median', MED([r['revivals']['first_check_nj_le1'] for r in sh['L_rev'].values()]))

# ---------------- s1_starvation
s1 = by(load('2026-11-21_s1_starvation'))
show('s1 full starved median %', 100 * MED([r['final']['starved'] for r in s1['full'].values()]) / k)
show('s1 lloyd25 starved median %', 100 * MED([r['final']['starved'] for r in s1['lloyd25'].values()]) / k)
for v in ('batch_x0.25', 'batch_x0.5', 'epoch', 'batch_x2', 'batch_x4', 'alpha_x0.25', 'alpha_x0.5', 'alpha_x2', 'alpha_x4'):
    X = s1[v]
    show(f's1 {v} u=1 median % (n={len(X)}), B, rows/centroid/batch', 100 * MED([ck(r, 1) for r in X.values()]) / k,
         X[1]['B'], X[1]['B'] / k)
    show(f's1 {v} final starved median % (10 seeds)', 100 * MED([r['final']['starved'] for r in X.values()]) / k)
    show(f's1 {v} final starved median % (seeds 1-5)', 100 * MED([X[s]['final']['starved'] for s in range(1, 6)]) / k)
    show(f's1 {v} window', X[1]['window_per_cluster_peak'])
show('s1 iid starved median %', 100 * MED([r['final']['starved'] for r in s1['iid'].values()]) / k)

# ---------------- s1b
s1b = by(load('2026-11-22_s1b_cold_start'))
W = s1b['warm_lloyd']
show('s1b warm_lloyd final median % (10 seeds)', 100 * MED([r['final']['starved'] for r in W.values()]) / k)
show('s1b warm_lloyd final median % (seeds 1-5)', 100 * MED([W[s]['final']['starved'] for s in range(1, 6)]) / k)
for u in (1, 2, 4, 8, 12, 16, 24, 32, 48):
    show(f's1b warm_lloyd u={u} median %', 100 * MED([ck(r, u) for r in W.values()]) / k)
E = s1b['epoch']
clusters = [0] * 17; se = [0] * 17; su1 = [0] * 17; both = 0
for r in E.values():
    pc = r['per_cluster']
    for i in range(17):
        clusters[i] += pc['clusters'][i]; se[i] += pc['starved_end'][i]; su1[i] += pc['starved_u1'][i]
    both += pc['starved_end_and_u1']
tot = sum(clusters)
show('pooled clusters total', tot)
for i in range(8):
    show(f'nj={i}: share %, starved end %, count', 100 * clusters[i] / tot, 100 * se[i] / clusters[i], se[i], clusters[i])
show('n_j>=6 max starved-end %', max(100 * se[i] / clusters[i] for i in range(6, 17)))
show('share starved at end already at u1', both, sum(se), 100 * both / sum(se))
show('mean n_j = B/k', E[1]['B'] / k)
# W_c' by interpolation, linear in starved fraction against log window, as s1b_analyse does (checked below)
for path in ('alpha', 'batch'):
    names = [f'wl_{path}_x0.25', f'wl_{path}_x0.5', 'warm_lloyd', f'wl_{path}_x2', f'wl_{path}_x4']
    pts = []
    for nm in names:
        X = s1b[nm]
        ss = sorted(X)[:5] if nm == 'warm_lloyd' else sorted(X)
        ss = [s for s in ss if s in (1, 2, 3, 4, 5)]
        pts.append((X[ss[0]]['window_per_cluster_peak'], 100 * MED([X[s]['final']['starved'] for s in ss]) / k))
    show(f'wl {path} points', pts)
    for (w1, f1), (w2, f2) in zip(pts, pts[1:]):
        if f1 >= 1 > f2:
            t = (f1 - 1) / (f1 - f2)
            wc = math.exp(math.log(w1) + t * (math.log(w2) - math.log(w1)))
            show(f'W_c {path}', wc)
            globals()['wc_' + path] = wc
dd = json.load(open(R + '2026-11-22_s4_effective_dimension/deep.json'))['results']
Dp = dd['k16384_min200']['plugin']['median']; Du = dd['k16384_min20']['ustat']['median']
show('D plugin min200, ustat min20', Dp, Du)
show('ratios min, max', min(wc_alpha, wc_batch) / Du, max(wc_alpha, wc_batch) / Dp)
show('all ratio combos', wc_alpha / Du, wc_batch / Du, wc_alpha / Dp, wc_batch / Dp)

# ---------------- s3_table
s3 = load('2026-11-22_s3_table')
L3 = by(s3, T=0)['lloyd25']
for T in (3, 5):
    X = by(s3, T=T)
    show(f's3 T={T} full_rev vs mb_rev train', paired(X['full_rev'], X['mb_rev'], 'train_mse'))
    show(f's3 T={T} H_rev vs mb_rev train', paired(X['H_rev'], X['mb_rev'], 'train_mse'))
    show(f's3 T={T} H_rev vs mb_rev test', paired(X['H_rev'], X['mb_rev'], 'test_mse'))
    v = [rel(X['H_rev'][s]['test_mse'], X['mb_rev'][s]['test_mse']) for s in sorted(X['H_rev'])]
    show(f's3 T={T} H_rev vs mb_rev test per seed', sorted(v))
    for nm in ('full_rev', 'mb_rev', 'wl_rev', 'iid_rev', 'H_rev'):
        rv = [r['final'].get('revivals') if False else None for r in X[nm].values()]
    show(f's3 T={T} keys final', list(X['full_rev'][1]['final'].keys()))
    show(f's3 T={T} iid_rev +20 vs Lloyd45', paired(X['iid_rev'], L3, 'train_mse_after20'))
    show(f's3 T={T} mb_rev vs lloyd train/test', paired(X['mb_rev'], L3, 'train_mse'), paired(X['mb_rev'], L3, 'test_mse'))
    show(f's3 T={T} wl_rev vs lloyd train/test', paired(X['wl_rev'], L3, 'train_mse'), paired(X['wl_rev'], L3, 'test_mse'))

# ---------------- baselines P1
bl = by(load('2026-11-22_baselines_cpu'), key='method')
v = [rel(bl['faiss25'][s]['train_mse'], sh['lloyd25'][s]['train_mse']) for s in sorted(bl['faiss25'])]
show('P1 faiss25 vs sh lloyd25 train per seed', v)
show('P1 max abs', max(abs(x) for x in v))

# ---------------- sh_decompose
dec = by(load('2026-11-22_sh_decompose'))
show('dec H_norev vs L_rev aux', paired(dec['H_norev'], dec['L_rev'], 'test_mse_aux'))

# ---------------- dgx d1
d1rows = load('2026-11-23_dgx_d1')
meta = json.load(open(sorted(glob.glob(R + '2026-11-23_dgx_d1/meta*.json'))[0]))
measure = meta['measure'][0]
d1 = by([r for r in d1rows if r.get('measure') == measure])
show('d1 measure', measure, {a: sorted(d1[a]) for a in d1})
show('d1 L_norev starved counts', sorted(r['final']['starved'] for r in d1['L_norev'].values()))
show('d1 L_norev starved median %', 100 * MED([r['final']['starved'] for r in d1['L_norev'].values()]) / k)
show('d1 H_norev starved counts', sorted(r['final']['starved'] for r in d1['H_norev'].values()))
for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev'):
    ref, tk = (dec, 'test_mse_paper') if a in ('lloyd25', 'L_rev', 'H_norev') else (sh, 'test_mse')
    ss = [s for s in sorted(d1[a]) if s in ref[a]]
    tr = rel(MED([d1[a][s]['train_mse'] for s in ss]), MED([ref[a][s]['train_mse'] for s in ss]))
    te = rel(MED([d1[a][s]['test_mse_paper'] for s in ss]), MED([ref[a][s][tk] for s in ss]))
    ta = (rel(MED([d1[a][s]['test_mse_aux'] for s in ss]), MED([ref[a][s]['test_mse_aux'] for s in ss]))
          if tk == 'test_mse_paper' else None)
    show(f'R3 {a} train, test, aux', tr, te, ta)

# ---------------- across k
for folder in ('2026-11-23_dgx_d1', '2026-11-23_dgx_d2', '2026-11-23_dgx_d3'):
    rows = load(folder)
    m = json.load(open(sorted(glob.glob(R + folder + '/meta*.json'))[0]))
    kk = m['k']; meas = m['measure'][0]
    X = by([r for r in rows if r.get('measure') == meas])
    st = sorted(r['final']['starved'] for r in X['L_norev'].values())
    show(f'{folder} k={kk} n={m["n"]} n/k', m['n'] / kk)
    show(f'{folder} L_norev starved counts / median %', st, 100 * MED(st) / kk)
    show(f'{folder} H_norev starved counts', sorted(r['final']['starved'] for r in X['H_norev'].values()))
    show(f'{folder} L_rev vs lloyd25 train', paired(X['L_rev'], X['lloyd25'], 'train_mse'))
    show(f'{folder} H_norev vs L_rev train', paired(X['H_norev'], X['L_rev'], 'train_mse'))
    show(f'{folder} H_norev vs L_rev aux', paired(X['H_norev'], X['L_rev'], 'test_mse_aux'))
    if 'd3' in folder:
        show('d3 first_check_nj_le1', [X['L_rev'][s]['revivals']['first_check_nj_le1'] for s in sorted(X['L_rev'])])

# ---------------- s0 paper row
s0 = load('2026-11-21_s0_paper_row')
print('s0 keys', list(s0[0].keys())[:30])
