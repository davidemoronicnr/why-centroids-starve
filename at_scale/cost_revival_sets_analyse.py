"""Analysis of block 1 of the brief of 29 Nov (at_scale/cost_revival_sets.py): S1-S4 and the decision, as registered.

Written on 29 Nov 2026 with the script, before the code test. The output follows the layout of
paper_git/derived_pairs.txt: medians per arm, then per-seed differences as median (range), then a per-seed table.

Run:  python at_scale/cost_revival_sets_analyse.py OUT_TXT [codetest]
      (reads results/2026-11-29_cost_revival_<data>[_codetest_seed99]/ for both sets; OUT_TXT written once)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = ['C_cost', 'C_mass', 'C_none', 'R_mass', 'R_none']
TOL_TRAIN, TOL_STARVED = 0.11, 210


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[(r['variant'], r['seed'])] = r
    return out


def med(v):
    return float(np.median(v))


def rng(v):
    return f"{med(v):+.3f} ({min(v):+.3f} to {max(v):+.3f})"


def get(r, m):
    return r['final']['starved'] if m == 'starved' else r[m]


def analyse(data, codetest, P):
    folder = os.path.join(ROOT, 'results', f'2026-11-29_cost_revival_{data}' + ('_codetest_seed99' if codetest else ''))
    meta = json.load(open(os.path.join(folder, 'meta.json')))
    R = load(os.path.join(folder, 'runs.jsonl'))
    S = {} if codetest else load(os.path.join(ROOT, 'results', f'2026-11-24_second_set_{data}', 'runs.jsonl'))
    k, seeds = meta['k'], meta['seeds']

    def pair(a, b, m, other=None):
        tab = R if other is None else other
        v = []
        for s in seeds:
            if (a, s) in R and (b, s) in tab:
                x, y = get(R[(a, s)], m), get(tab[(b, s)], m)
                v.append(x - y if m == 'starved' else 100 * (x / y - 1))
        return v

    P(f"{data}: {folder[len(ROOT) + 1:]}/runs.jsonl; seeds {seeds}; n = {meta['n']:,}, k = {k:,}, T = {meta['T']}; "
      f"code at git {meta['git_commit']} (dirty: {meta['git_dirty']}); pinned Faiss {meta['pinned_commit'][:8]}; "
      f"held-out = test_mse_aux ({meta['n_heldout']:,} rows)")
    s0 = os.path.join(folder, 'step0_starts.json')
    if os.path.exists(s0):
        z = json.load(open(s0))
        P(f"  step 0: start heads match the stored ones: {all(z['head_matches'].values())}; L_norev seed 1 rerun: "
          f"train {z['diff_train_pct']:+.6f} %, held-out {z['diff_aux_pct']:+.6f} %, starved {z['rerun']['starved']} "
          f"(stored {z['stored']['starved']}) -> {'PASS' if z['pass'] else 'FAIL'}")
    P("  medians: arm, revivals, starved clusters (range), train, held-out; backend, closing")
    for a in ARMS:
        rs = [R[(a, s)] for s in seeds if (a, s) in R]
        st = [r['final']['starved'] for r in rs]
        P(f"    {a:<7} {med([r['revivals'] for r in rs]):6.0f} {med(st):6.0f} ({min(st)}-{max(st)}) = "
          f"{100 * med(st) / k:5.2f} % of k  {med([r['train_mse'] for r in rs]):12.6g} "
          f"{med([r['test_mse_aux'] for r in rs]):12.6g}   {rs[0]['assignment_backend']}, {rs[0]['closing_handover']}")
    if S:
        for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev'):
            rs = [S[(a, s)] for s in seeds]
            st = [r['final']['starved'] for r in rs]
            P(f"    stored {a:<8} {med([r.get('revivals', {}).get('total', 0) if isinstance(r.get('revivals'), dict) else 0 for r in rs]):6.0f} "
              f"{med(st):6.0f} ({min(st)}-{max(st)}) = {100 * med(st) / k:5.2f} % of k  "
              f"{med([r['train_mse'] for r in rs]):12.6g} {med([r['test_mse_aux'] for r in rs]):12.6g}")
    P("  per-seed differences, %: median (range)")
    comps = [('cost-based against no revival, same code', 'C_cost', 'C_none', None),
             ('cost-based against mass-based, same path, release', 'C_cost', 'R_mass', None),
             ('mass-based, new split against old split', 'C_mass', 'R_mass', None)]
    if S:
        comps = [('cost-based against Lloyd 25 (stored)', 'C_cost', 'lloyd25', S),
                 ('cost-based against HK without revival (stored H_norev)', 'C_cost', 'H_norev', S),
                 ('cost-based against e-means on our path (stored L_rev)', 'C_cost', 'L_rev', S)] + comps
    for lab, a, b, tab in comps:
        P(f"    {lab}\n      train {rng(pair(a, b, 'train_mse', tab))}   held-out {rng(pair(a, b, 'test_mse_aux', tab))}")
    P("  per seed: seed, C_cost train / held-out, H_norev train / held-out (stored), C_cost - H_norev in %")
    if S:
        for s in seeds:
            c, h = R[('C_cost', s)], S[('H_norev', s)]
            P(f"    {s}  {c['train_mse']:.6g} / {c['test_mse_aux']:.6g}   {h['train_mse']:.6g} / {h['test_mse_aux']:.6g}"
              f"   {100 * (c['train_mse'] / h['train_mse'] - 1):+.3f} / {100 * (c['test_mse_aux'] / h['test_mse_aux'] - 1):+.3f}")
    ok = lambda b: 'HOLDS' if b else 'FAILS'                                 # noqa: E731
    out = dict(data=data)
    k6 = [abs(R[('C_none', s)]['train_mse'] / R[('R_none', s)]['train_mse'] - 1) for s in seeds]
    s1a = all(v <= 1e-6 for v in k6)
    if S:
        lines = []
        s1b = True
        for a in ('C_none', 'R_none'):
            t, st = pair(a, 'L_norev', 'train_mse', S), pair(a, 'L_norev', 'starved', S)
            ok_a = all(abs(v) <= TOL_TRAIN for v in t) and all(abs(v) <= TOL_STARVED for v in st)
            s1b &= ok_a
            lines.append(f"{a} vs stored L_norev: max |train| {max(map(abs, t)):.4f} %, max |starved| {max(map(abs, st)):.0f}")
        s1 = s1a and s1b
        P(f"  S1  |C_none / R_none - 1| <= 1e-6 in every seed: max {max(k6):.2e} ({s1a}); " + '; '.join(lines)
          + f" -> {ok(s1)}  (tolerances are DEEP1M's, 0.11 % and 210 clusters, taken over: no second machine ran these sets)")
        rev = med([R[('C_cost', s)]['revivals'] for s in seeds])
        stc = 100 * med([R[('C_cost', s)]['final']['starved'] for s in seeds]) / k
        s2 = rev > 3000 and stc < 0.5
        P(f"  S2  C_cost revivals {rev:.0f} > 3000 and starved {stc:.3f} % < 0.5 -> {ok(s2)}")
        a1, a2 = pair('C_cost', 'R_mass', 'train_mse'), pair('C_cost', 'L_rev', 'train_mse', S)
        s3 = all(v < 0 for v in a1) and all(v < 0 for v in a2)
        P(f"  S3  C_cost below R_mass in train in {sum(v < 0 for v in a1)} of {len(a1)} seeds, below stored L_rev in "
          f"{sum(v < 0 for v in a2)} of {len(a2)} -> {ok(s3)}")
        ht, ha = pair('C_cost', 'H_norev', 'train_mse', S), pair('C_cost', 'H_norev', 'test_mse_aux', S)
        s4 = -0.3 <= med(ht) <= 0 and -0.3 <= med(ha) <= 0
        P(f"  S4  C_cost vs stored H_norev: train {med(ht):+.3f} %, held-out {med(ha):+.3f} %, each in [-0.3, 0] -> {ok(s4)}")
        mixed = med(ha) >= 0
        out.update(s1=s1, s2=s2, s3=s3, s4=s4, mixed=mixed)
    else:
        P(f"  (code test) |C_none / R_none - 1| max {max(k6):.2e}")
    P("")
    return out


def main(out_txt, codetest=False):
    L = []
    res = [analyse(d, codetest, L.append) for d in ('spacev', 'sift1m')]
    if not codetest:
        stop = [r['data'] for r in res if not r['s1']]
        mixed = [r['data'] for r in res if r['s1'] and r['mixed']]
        if stop:
            dec = f"Stop (S1 fails on {', '.join(stop)}; C_cost not read there)"
        elif all(r['s2'] and r['s4'] for r in res):
            dec = 'Extends'
        elif mixed:
            dec = f"Mixed ({', '.join(mixed)}: H_norev at or below C_cost on the held-out rows in the median)"
        else:
            fails = [f"{r['data']}: " + ', '.join(p.upper() for p in ('s2', 's3', 's4') if not r[p]) for r in res]
            dec = 'neither (failed: ' + '; '.join(fails) + ')'
        L.append(f"Decision for the paper: {dec}")
    text = '\n'.join(L) + '\n'
    print(text)
    with open(out_txt, 'x') as f:
        f.write(text)


if __name__ == '__main__':
    main(sys.argv[1], len(sys.argv) > 2 and sys.argv[2] == 'codetest')
