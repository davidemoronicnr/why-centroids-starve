"""Analysis of at_scale/landscape_certificate.py: the outcomes as registered in its docstring.

Run:  python at_scale/landscape_certificate_analyse.py results/<folder> [OUT]
Prints the analysis; with OUT also writes it to OUT, which must not exist.
"""
import json
import os
import sys

import numpy as np

folder = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
if out and os.path.exists(out):
    sys.exit(f'{out} exists and is not overwritten')
runs = [json.loads(line) for line in open(os.path.join(folder, 'runs.jsonl'))]
meta = json.load(open(os.path.join(folder, 'meta.json')))
res = json.load(open(os.path.join(folder, 'resolution.json'))) if os.path.exists(os.path.join(folder, 'resolution.json')) else None
THETAS = meta['thetas']
ORDER = ['L_norev', 'lloyd25', 'L_rev', 'H_norev', 'Hartigan25', 'pisces', 'hmeans']
lines = []
P = lines.append


def med(v):
    v = [a for a in v if a is not None]
    return float(np.median(v)) if v else float('nan')


def rng(v):
    v = [a for a in v if a is not None]
    return (min(v), max(v)) if v else (float('nan'), float('nan'))


def fmt(v, f='{:.3g}'):
    v = [a for a in v if a is not None]
    if not v:
        return 'n/a'
    lo, hi = rng(v)
    return f'{f.format(med(v))} ({f.format(lo)} to {f.format(hi)})'


def sel(version, arm):
    return sorted([r for r in runs if r['version'] == version and r['arm'] == arm], key=lambda r: r['seed'])


def d_at(r, th):
    return next(c['d'] for c in r['curve'] if c['theta'] == th)


P(f"Landscape certificate: DEEP*, n = {meta['n']:,}, k = {meta['k']:,}; {meta['gpu']}; run {meta['started']} on {meta['host']}; "
  f"code at git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}; profile {meta['profile']}")
P(f"thetas {THETAS} (times F0), at most {meta['rounds']} rounds each; TOL {meta['tol_rel']} F0; every assertion (L1-L4, b_seq <= b, "
  f"incremental = exact loss) passed in every round recorded here (a failed assertion stops the run)")
P(f"codebooks recorded: {len(runs)}")
P('')
if res:
    P(f"Numerical resolution ({res['codebook']}):")
    P(f"  exact2 repeated: identical = {res['exact2_repeat_identical']}; rows re-ranked by float64 {res['exact2_reranked_rows']}, "
      f"rows with a float32 gap (2nd to 4th candidate) below 1e-4: {res['exact2_low_gap_rows']}")
    P(f"  full float64 assignment against exact2: rows with another nearest {res['rows_l1_differs_full64']}, another second nearest "
      f"{res['rows_l2_differs_full64']}; dF / F {res['rel_full64_minus_exact2']:.2e}; max |d delta_j| / F {res['max_abs_delta_diff_over_F']:.2e}")
    P(f"  float32 nearest centroid + mse64 against exact2: rows differing {res['rows_float32_nearest_differs']}, dF / F {res['rel_F32_minus_exact2']:.2e}")
    P(f"  one Lloyd step repeated on the GPU: max |dc| {res['lloyd_step_repeat_max_abs_diff']:.2e}, dF / F {res['lloyd_step_repeat_rel_F_diff']:.2e}")
    P(f"  median one-row deletion term (second - nearest) / n / F: {res['one_row_delta_median_over_F']:.2e}")
P('')
for version in ('lloyd20', 'raw'):
    arms = [a for a in ORDER if sel(version, a)]
    if not arms:
        continue
    P(f"=== version {version}{' (primary)' if version == 'lloyd20' else ' (reported with the same criteria)'}: medians over the seeds (range)")
    P('fingerprints: train MSE of the loaded codebook against the stored one, max |rel| '
      f"{max(abs(r['fingerprint']['rel_diff']) for a in arms for r in sel(version, a)):.1e}"
      + (f"; +20 against the stored +20, max |rel| {max(abs(r['fingerprint']['rel_diff_after20']) for a in arms for r in sel(version, a) if 'rel_diff_after20' in r['fingerprint']):.1e}"
         if version == 'lloyd20' and any('rel_diff_after20' in r['fingerprint'] for a in arms for r in sel(version, a)) else ''))
    P(f"{'arm':<11} seeds {'F0':>9}  {'P_ub / F0':<30} {'Q1 deleted size':<20} {'size quantile':<26}")
    for a in arms:
        R = sel(version, a)
        P(f"{a:<11} {len(R):>5} {med([r['F0'] for r in R]):.6f}  {fmt([r['q1'].get('P_ub_rel') for r in R]):<30} "
          f"{fmt([r['q1'].get('size') for r in R], '{:.0f}'):<20} {fmt([r['q1'].get('size_quantile') for r in R], '{:.4f}'):<26}")
    P('')
    P('depth d / F0 after each threshold (cumulative chain)')
    P(f"{'arm':<11} " + ' '.join(f'{th:<27.0e}' for th in THETAS))
    for a in arms:
        R = sel(version, a)
        P(f"{a:<11} " + ' '.join(f"{fmt([d_at(r, th) for r in R]):<27}" for th in THETAS))
    P('')
    # Added on 23 Nov, 19:00, while the registered run was going (10 of 70 codebooks done): descriptive tables only, the
    # outcomes below are computed as before.
    for key, title in (('b_seq', 'b_seq / F0 (moves one at a time) after each threshold'),
                       ('b', 'b / F0 (the brief: sum of deletions per round) after each threshold')):
        P(title)
        P(f"{'arm':<11} " + ' '.join(f'{th:<27.0e}' for th in THETAS))
        for a in arms:
            R = sel(version, a)
            P(f"{a:<11} " + ' '.join(f"{fmt([next(c[key] for c in r['curve'] if c['theta'] == th) for r in R]):<27}" for th in THETAS))
        P('')
    P('largest climb of one accepted round above its own start, (level_seq - F_start) / F0, and the same with the brief\'s level')
    for a in arms:
        R = sel(version, a)
        acc = lambda r: [x for x in r['rounds'] if not x.get('undone') and 'level_seq' in x]
        P(f"{a:<11} sequential {fmt([max([(x['level_seq'] - x['F_start']) / r['F0'] for x in acc(r)], default=0.0) for r in R])}   "
          f"brief {fmt([max([(x['level_sum'] - x['F_start']) / r['F0'] for x in acc(r)], default=0.0) for r in R])}")
    P('')
    P('at the largest threshold, over F0: b (the brief: sum of deletions per round), b_seq (moves one at a time), d, the control d_L '
      '(plain Lloyd, same iterations), d - d_L; accepted rounds, undone rounds, pairs moved, seconds per codebook')
    for a in arms:
        R = sel(version, a)
        c = [r['curve'][-1] for r in R]
        P(f"{a:<11} b {fmt([q['b'] for q in c])}  b_seq {fmt([q['b_seq'] for q in c])}")
        P(f"{'':<11} d {fmt([q['d'] for q in c])}  d_L {fmt([r['d_L'] for r in R])}  d - d_L {fmt([q['d'] - r['d_L'] for q, r in zip(c, R)])}")
        P(f"{'':<11} rounds {fmt([q['accepted_rounds'] for q in c], '{:.0f}')}, undone {fmt([sum(1 for x in r['rounds'] if x.get('undone')) for r in R], '{:.0f}')}, "
          f"pairs moved {fmt([sum(x['pairs'] for x in r['rounds'] if not x.get('undone')) for r in R], '{:.0f}')}, "
          f"seconds {fmt([r['seconds'] for r in R], '{:.0f}')}")
    P('')
    P('train and test MSE at the start and at the end of the chain (relative change, %)')
    for a in arms:
        R = sel(version, a)
        ch = lambda key: [100 * (r['end'][key] - r['start'][key]) / r['start'][key] for r in R]
        P(f"{a:<11} train {med([r['start']['train_mse'] for r in R]):.6f} -> {med([r['end']['train_mse'] for r in R]):.6f} {fmt(ch('train_mse'), '{:+.3f}')}; "
          f"paper {med([r['start']['test_mse_paper'] for r in R]):.6f} -> {med([r['end']['test_mse_paper'] for r in R]):.6f} {fmt(ch('test_mse_paper'), '{:+.3f}')}; "
          f"aux {med([r['start']['test_mse_aux'] for r in R]):.6f} -> {med([r['end']['test_mse_aux'] for r in R]):.6f} {fmt(ch('test_mse_aux'), '{:+.3f}')}")
    P('')
    # ----------------------------------------------------------------- outcomes as registered
    P(f'outcomes ({version})')
    get = lambda a, f: [f(r) for r in sel(version, a)]
    pub = lambda a: get(a, lambda r: r['q1'].get('P_ub_rel'))
    if sel(version, 'lloyd25') or sel(version, 'L_norev'):
        v = [p for a in ('lloyd25', 'L_norev') for p in pub(a)]
        ok = all(p is not None and p < 1e-5 for p in v)
        P(f"  T1  P_ub / F0 < 1e-5 for lloyd25 and L_norev in every seed: max {max([p for p in v if p is not None], default=float('nan')):.2e} "
          f"({sum(p is None for p in v)} without a certified move) -> {'HOLDS' if ok else 'FAILS'}")
    if sel(version, 'lloyd25'):
        base = med(pub('lloyd25'))
        for a in ('H_norev', 'Hartigan25'):
            if sel(version, a):
                m = med(pub(a))
                P(f"  T2  median P_ub of {a} {m:.2e} against lloyd25's {base:.2e}: ratio {m / base:.2f} (>= 3?) -> {'HOLDS' if m >= 3 * base else 'FAILS'}")
    top = THETAS[-1]
    chain_ = [a for a in ['L_norev', 'lloyd25', 'L_rev', 'H_norev', 'Hartigan25'] if sel(version, a)]
    md = {a: med(get(a, lambda r: d_at(r, top))) for a in ORDER if sel(version, a)}
    ok3 = all(md[chain_[i]] > md[chain_[i + 1]] for i in range(len(chain_) - 1))
    P(f"  T3  medians of d at theta {top:g}: " + ', '.join(f'{a} {md[a]:.3e}' for a in ORDER if a in md))
    P(f"      order {' > '.join(chain_)} -> {'HOLDS' if ok3 else 'FAILS'}"
      + (f"; pisces at or below H_norev: {'HOLDS' if md['pisces'] <= md['H_norev'] else 'FAILS'}" if 'pisces' in md and 'H_norev' in md else ''))
    if sel(version, 'L_norev'):
        m = md['L_norev']
        P(f"  T4  L_norev d at theta {top:g}: median {m:.4f}, min {min(get('L_norev', lambda r: d_at(r, top))):.4f} (median >= 0.015?) -> "
          f"{'HOLDS' if m >= 0.015 else 'FAILS'}")
        dd = get('L_norev', lambda r: r['curve'][-1]['d'] - r['d_L']); d = get('L_norev', lambda r: r['curve'][-1]['d'])
        P(f"  T5  L_norev d - d_L >= d / 2: median (d - d_L) / d {med([x / y for x, y in zip(dd, d)]):.3f} -> "
          f"{'HOLDS' if med([x / y for x, y in zip(dd, d)]) >= 0.5 else 'FAILS'}")
    q = [(a, r['seed'], r['q1'].get('size_quantile')) for a in ORDER for r in sel(version, a)]
    bad = [z for z in q if z[2] is None or z[2] > 0.01]
    P(f"  T7  Q1's deleted cluster among the 1 % smallest in every case: {len(q) - len(bad)} of {len(q)} -> {'HOLDS' if not bad else 'FAILS'}"
      + (f"; outside: {bad}" if bad else ''))
    trio = [a for a in ('lloyd25', 'L_rev', 'H_norev') if sel(version, a)]
    sep = []
    for th in THETAS:
        rg = {a: rng(get(a, lambda r: d_at(r, th))) for a in trio}
        for i in range(len(trio)):
            for j in range(i + 1, len(trio)):
                a, b = trio[i], trio[j]
                if rg[a][1] < rg[b][0] or rg[b][1] < rg[a][0]:
                    sep.append((th, a, b))
    P(f"  Decision rule: pairs of lloyd25, L_rev, H_norev with non-overlapping ranges of d: "
      + (', '.join(f'{a}/{b} at {th:g}' for th, a, b in sep) if sep else 'none'))
    allpub = [p for a in ORDER for p in pub(a)]
    trivial = all(p is not None and p < 1e-5 for p in allpub) and not sep
    P(f"      -> {'INFORMATIVE' if sep else ('TRIVIAL' if trivial else 'neither informative nor trivial as registered')}")
    P('')
if res:
    ok6 = abs(res['rel_full64_minus_exact2']) <= 1e-12 and res['max_abs_delta_diff_over_F'] <= 1e-12
    P(f"T6  resolution: |dF| / F {abs(res['rel_full64_minus_exact2']):.1e}, max |d delta| / F {res['max_abs_delta_diff_over_F']:.1e} (both <= 1e-12?) -> "
      f"{'HOLDS' if ok6 else 'FAILS'}")
txt = '\n'.join(lines) + '\n'
print(txt)
if out:
    with open(out, 'x') as f:
        f.write(txt)
