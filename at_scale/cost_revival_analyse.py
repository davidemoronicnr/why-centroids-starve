"""Analysis of block 2, option A (at_scale/cost_revival.py): the control G1-G2, K1-K6 and the decision, as registered.

Written on 24 Nov 2026 with the script, before the code test.

Run:  python at_scale/cost_revival_analyse.py results/<folder> [OUT]     (OUT is written once, never over a file)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = ['C_cost', 'C_mass', 'C_none', 'R_mass', 'R_none']
TOL_TRAIN, TOL_STARVED = 0.11, 210        # % and clusters: the L_norev line of at_scale/reproduce_central.py


def load(path, key='variant'):
    out = {}
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            out[(r[key], r['seed'])] = r
    return out


def med(v):
    return float(np.median(v)) if len(v) else float('nan')


def rng(v):
    return f"{med(v):+.3f} ({min(v):+.3f} to {max(v):+.3f})" if v else 'n/a'


def main(folder, out=None):
    meta = json.load(open(os.path.join(folder, 'meta.json')))
    R = load(os.path.join(folder, 'runs.jsonl'))
    k, seeds = meta['k'], meta['seeds']
    main_run = meta['profile'] == 'main'
    shd = load(os.path.join(ROOT, 'results', '2026-11-22_sh_decompose', 'runs.jsonl')) if main_run else {}
    shp = load(os.path.join(ROOT, 'results', '2026-11-22_sh_paper', 'runs.jsonl')) if main_run else {}
    bl = load(os.path.join(ROOT, 'results', '2026-11-22_baselines_cpu', 'runs.jsonl'), key='method') if main_run else {}

    def val(src, arm, s, m):
        if src == 'here':
            r = R.get((arm, s))
            return None if r is None else (r['final']['starved'] if m == 'starved' else r[m])
        tab = dict(shd=shd, shp=shp, bl=bl)[src]
        r = tab.get((arm, s))
        if r is None:
            return None
        if m == 'starved':
            return r['final']['starved']
        if src == 'shp' and m == 'test_mse_paper':
            return r['test_mse']
        return r.get(m)

    def paired(a, b, m, src_b='here'):
        v = []
        for s in seeds:
            x, y = val('here', a, s, m), val(src_b, b, s, m)
            if x is not None and y is not None:
                v.append(x - y if m == 'starved' else 100 * (x / y - 1))
        return v

    L = []
    P = L.append
    P(f"Block 2, option A: cost-based revival at {meta['n']:,} x {meta['k']:,}, T = {meta['T']}; seeds {seeds}; "
      f"{meta['gpu']}")
    P(f"run {meta['started']} on {meta['host']}; code at git {meta['git_commit']} (dirty: {meta['git_dirty']}); "
      f"pinned Faiss {meta['pinned_commit'][:8]}; release faiss {meta['versions']['faiss']}; "
      f"fingerprints {meta['fingerprints']}")
    if not main_run:
        P("(code test: the predictions below are evaluated only to exercise the code)")
    P("")
    P("Medians over the seeds (range). starved = clusters below 5 % of the mean size")
    P(f"{'arm':<7} {'tau':>5} {'revivals':>9} {'starved':>16} {'train MSE':>10} {'paper':>9} {'aux':>9} {'fit s':>6}  backend, closing")
    for a in ARMS:
        rs = [R[(a, s)] for s in seeds if (a, s) in R]
        if not rs:
            continue
        st = [r['final']['starved'] for r in rs]
        P(f"{a:<7} {str(rs[0]['unused_threshold_resolved']):>5} {med([r['revivals'] for r in rs]):9.0f} "
          f"{med(st):6.0f} ({min(st)}-{max(st)}) {med([r['train_mse'] for r in rs]):10.6f} "
          f"{med([r['test_mse_paper'] for r in rs]):9.6f} {med([r['test_mse_aux'] for r in rs]):9.6f} "
          f"{med([r['fit_s'] for r in rs]):6.1f}  {rs[0]['assignment_backend']}, {rs[0]['closing_handover']}")
        if any('audit' in r for r in rs):
            au = [r['audit'] for r in rs if 'audit' in r]
            P(f"        audit: r {med([x['r'] for x in au]):.0f}, r_P {med([x['r_P'] for x in au]):.0f}, "
              f"{med([x['seconds'] for x in au]):.1f} s per audit")
    P("")
    P("Per-seed differences (train, paper, aux in %; starved in clusters): median (range)")
    pairs = [('C_none', 'R_none', 'here'), ('C_mass', 'R_mass', 'here'), ('C_cost', 'C_mass', 'here'),
             ('C_cost', 'R_mass', 'here')]
    if main_run:
        pairs += [('C_none', 'L_norev', 'shp'), ('R_none', 'L_norev', 'shp'), ('R_mass', 'L_rev_lib', 'shd'),
                  ('C_cost', 'lloyd25', 'shd'), ('C_cost', 'H_norev', 'shd'), ('C_cost', 'pisces', 'bl'),
                  ('C_mass', 'lloyd25', 'shd'), ('R_mass', 'lloyd25', 'shd')]
    for a, b, src in pairs:
        parts = []
        for m, lab in (('train_mse', 'train'), ('test_mse_paper', 'paper'), ('test_mse_aux', 'aux'), ('starved', 'starved')):
            v = paired(a, b, m, src)
            if v:
                parts.append(f"{lab} {rng(v)}")
        if parts:
            P(f"  {a:<7} vs {b:<9} " + '; '.join(parts))
    P("")
    ok = lambda b: 'HOLDS' if b else 'FAILS'                                 # noqa: E731
    g1t, g1s = paired('C_none', 'R_none', 'train_mse'), paired('C_none', 'R_none', 'starved')
    g1 = bool(g1t) and all(abs(v) <= TOL_TRAIN for v in g1t) and all(abs(v) <= TOL_STARVED for v in g1s)
    P(f"G1  C_none vs R_none per seed: |train| <= {TOL_TRAIN} % and |starved| <= {TOL_STARVED}: max |train| "
      f"{max(map(abs, g1t)):.4f} %, max |starved| {max(map(abs, g1s)):.0f} -> {ok(g1)}")
    if main_run:
        g2t, g2s = paired('C_none', 'L_norev', 'train_mse', 'shp'), paired('C_none', 'L_norev', 'starved', 'shp')
        g2 = bool(g2t) and all(abs(v) <= TOL_TRAIN for v in g2t) and all(abs(v) <= TOL_STARVED for v in g2s)
        rt = paired('R_none', 'L_norev', 'train_mse', 'shp')
        P(f"G2  C_none vs stored L_norev per seed: max |train| {max(map(abs, g2t)):.4f} %, max |starved| "
          f"{max(map(abs, g2s)):.0f} -> {ok(g2)}")
        read = g1 and (g2 or (not all(abs(v) <= TOL_TRAIN for v in rt) and np.sign(med(rt)) == np.sign(med(g2t))))
        P(f"    R_none vs stored L_norev: train {rng(rt)}; reading: C_cost is "
          f"{'READ' if read else 'NOT READ until the cause is found'}")
    st = {a: med([R[(a, s)]['final']['starved'] for s in seeds if (a, s) in R]) for a in ARMS}
    rev = {a: med([R[(a, s)]['revivals'] for s in seeds if (a, s) in R]) for a in ARMS}
    k1 = abs(100 * st['C_none'] / k - 28.7) <= 2
    P(f"K1  C_none starved {100 * st['C_none'] / k:.2f} % within 28.7 +- 2 -> {ok(k1)}")
    k2 = rev['C_cost'] > 3000 and 100 * st['C_cost'] / k < 0.5
    P(f"K2  C_cost revivals {rev['C_cost']:.0f} > 3000 and starved {100 * st['C_cost'] / k:.3f} % < 0.5 -> {ok(k2)}")
    if main_run:
        lt, la = paired('C_cost', 'lloyd25', 'train_mse', 'shd'), paired('C_cost', 'lloyd25', 'test_mse_aux', 'shd')
        k3 = -0.9 <= med(lt) <= -0.4 and -0.8 <= med(la) <= -0.4
        P(f"K3  C_cost vs lloyd25: train {med(lt):+.3f} % in [-0.9, -0.4], aux {med(la):+.3f} % in [-0.8, -0.4] -> {ok(k3)}")
        ht, ha = paired('C_cost', 'H_norev', 'train_mse', 'shd'), paired('C_cost', 'H_norev', 'test_mse_aux', 'shd')
        k4 = abs(med(ht)) <= 0.2 and -0.3 <= med(ha) <= 0
        P(f"K4  C_cost vs H_norev: train {med(ht):+.3f} % within +-0.2, aux {med(ha):+.3f} % in [-0.3, 0] -> {ok(k4)}")
        rewrite = bool(ht) and all(v < -0.3 for v in ht) and all(v < -0.3 for v in ha)
        weakened = rev['C_cost'] < 500 and st['C_cost'] == 0
        decision = ('Premise weakened' if weakened else 'Stands' if (k1 and k2) else
                    'Rewrite' if rewrite else 'none of the three')
        if rewrite and k1 and k2:
            decision += ' (and the "Rewrite" clause also holds)'
        P(f"Decision: {decision}  (K1 {ok(k1)}, K2 {ok(k2)}; rewrite clause {rewrite}; weakened clause {weakened})")
    k5v = paired('C_mass', 'R_mass', 'train_mse')
    P(f"K5  C_mass below R_mass in train in every seed: {sum(v < 0 for v in k5v)} of {len(k5v)} ({rng(k5v)} %) -> "
      f"{ok(bool(k5v) and all(v < 0 for v in k5v))}")
    k6 = [abs(R[('C_none', s)]['train_mse'] / R[('R_none', s)]['train_mse'] - 1) for s in seeds
          if ('C_none', s) in R and ('R_none', s) in R]
    P(f"K6  |C_none / R_none - 1| in train <= 1e-6 in every seed: max {max(k6):.2e} -> {ok(all(v <= 1e-6 for v in k6))}")
    text = '\n'.join(L) + '\n'
    print(text)
    if out:
        with open(out, 'x') as f:
            f.write(text)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
