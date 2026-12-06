"""Analysis of block 2 of the brief of 29 Nov (at_scale/cost_revival_tabular.py): T1, T2 and the decision, as registered.

Written on 29 Nov 2026 with the script, before the code test.

Run:  python at_scale/cost_revival_tabular_analyse.py results/<folder> [OUT]     (OUT written once)
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = ['C_cost', 'C_mass', 'C_none', 'R_mass', 'R_none']
TOL_TRAIN, TOL_STARVED = 0.11, 210


def med(v):
    return float(np.median(v))


def rng(v):
    return f"{med(v):+.2f} ({min(v):+.2f} to {max(v):+.2f})"


def main(folder, out=None):
    meta = json.load(open(os.path.join(folder, 'meta.json')))
    R = {}
    for line in open(os.path.join(folder, 'runs.jsonl')):
        r = json.loads(line)
        R[(r['dataset'], r['k'], r['variant'], r['seed'])] = r
    S = {}
    if meta['profile'] == 'main':
        for line in open(os.path.join(ROOT, 'results', '2026-11-23_sn_negative', 'runs.jsonl')):
            r = json.loads(line)
            S[(r['dataset'], r['k'], r['arm'], r['seed'])] = r
    seeds = meta['seeds']
    L = []
    P = L.append
    P(f"Block 2 (29 Nov): cost-based revival on the tabular sets; T = {meta['T']}; seeds {seeds}; {meta['gpu']}")
    P(f"run {meta['started']}; code at git {meta['git_commit']} (dirty: {meta['git_dirty']}); pinned Faiss "
      f"{meta['pinned_commit'][:8]}; release faiss {meta['versions']['faiss']}")
    s0 = os.path.join(folder, 'step0_starts.json')
    if os.path.exists(s0):
        for nm, z in json.load(open(s0)).items():
            P(f"  step 0 {nm} k={z['k']}: L_norev seed 1 rerun train {z['diff_train_pct']:+.6f} %, test "
              f"{z['diff_test_pct']:+.6f} %, starved {z['starved']} (stored {z['stored_starved']}) -> "
              f"{'PASS' if z['passed'] else 'FAIL'}")
    P("")
    t1_all, damaged, t2 = True, [], {}
    for nm, ks in meta['configs'].items():
        for K in ks:
            rows = {a: [R[(nm, K, a, s)] for s in seeds] for a in ARMS}
            r0 = rows['C_cost'][0]
            P(f"{nm} k = {K} (n = {r0['n']:,}, d = {r0['d']}): batch law {r0['batch_law']}, B = {r0['batch_size']}, "
              f"alpha0 {r0['alpha0']:.4f}, {r0['total_steps']} updates; backend {r0['assignment_backend']}")
            P(f"  {'arm':<9} {'revivals':>8} {'starved % of k':>15} {'train':>9} {'test':>9}")
            for a in ARMS:
                rs = rows[a]
                P(f"  {a:<9} {med([r['revivals'] for r in rs]):8.0f} {100 * med([r['final']['starved'] for r in rs]) / K:15.2f} "
                  f"{med([r['train_mse'] for r in rs]):9.5f} {med([r['test_mse_test'] for r in rs]):9.5f}")
            if S:
                for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev'):
                    rs = [S[(nm, K, a, s)] for s in seeds]
                    P(f"  {'s:' + a:<9} {'':>8} {100 * med([r['final']['starved'] for r in rs]) / K:15.2f} "
                      f"{med([r['train_mse'] for r in rs]):9.5f} {med([r['test_mse_test'] for r in rs]):9.5f}")
            k6 = max(abs(R[(nm, K, 'C_none', s)]['train_mse'] / R[(nm, K, 'R_none', s)]['train_mse'] - 1) for s in seeds)
            first = k6 <= 1e-6
            line = f"  T1 clause 1: max |C_none / R_none - 1| in train {k6:.2e}"
            if S:
                for a in ('C_none', 'R_none'):
                    t = [100 * (R[(nm, K, a, s)]['train_mse'] / S[(nm, K, 'L_norev', s)]['train_mse'] - 1) for s in seeds]
                    st = [R[(nm, K, a, s)]['final']['starved'] - S[(nm, K, 'L_norev', s)]['final']['starved'] for s in seeds]
                    first &= all(abs(v) <= TOL_TRAIN for v in t) and all(abs(v) <= TOL_STARVED for v in st)
                    line += f"; {a} vs stored L_norev max |train| {max(map(abs, t)):.3f} %, max |starved| {max(map(abs, st))}"
            P(line + f" -> {'HOLDS' if first else 'FAILS'}")
            t1_all &= first
            if S:
                dmg = med([100 * (S[(nm, K, 'L_rev', s)]['test_mse_test'] / S[(nm, K, 'L_norev', s)]['test_mse_test'] - 1)
                           for s in seeds])
                rr = [100 * (R[(nm, K, 'R_mass', s)]['test_mse_test'] / R[(nm, K, 'R_none', s)]['test_mse_test'] - 1)
                      for s in seeds]
                pairs = {f"{a} vs {b}": [100 * (R[(nm, K, a, s)]['test_mse_test'] / R[(nm, K, b, s)]['test_mse_test'] - 1)
                                        for s in seeds]
                         for a, b in (('C_cost', 'C_none'), ('C_cost', 'C_mass'), ('C_cost', 'R_mass'))}
                hn = [100 * (R[(nm, K, 'C_cost', s)]['test_mse_test'] / S[(nm, K, 'H_norev', s)]['test_mse_test'] - 1)
                      for s in seeds]
                P(f"  test MSE, per-seed differences in %: stored L_rev vs stored L_norev, median {dmg:+.2f}; "
                  f"R_mass vs R_none {rng(rr)}")
                P("    " + '; '.join(f"{k} {rng(v)}" for k, v in pairs.items()) + f"; C_cost vs stored H_norev {rng(hn)}")
                trn = [100 * (R[(nm, K, 'C_cost', s)]['train_mse'] / R[(nm, K, 'C_none', s)]['train_mse'] - 1) for s in seeds]
                P(f"  train MSE, C_cost vs C_none {rng(trn)} (no prediction)")
                if dmg > 5:
                    damaged.append(f"{nm} {K}")
                    c2 = med(rr) > 0
                    P(f"  damaged configuration: T1 clause 2, R_mass above R_none (median {med(rr):+.2f} %) -> "
                      f"{'HOLDS' if c2 else 'FAILS'}")
                    t1_all &= c2
                    ln = med([abs(math.log(R[(nm, K, 'C_cost', s)]['test_mse_test'] / R[(nm, K, 'C_none', s)]['test_mse_test']))
                              for s in seeds])
                    lm = med([abs(math.log(R[(nm, K, 'C_cost', s)]['test_mse_test'] / R[(nm, K, 'C_mass', s)]['test_mse_test']))
                              for s in seeds])
                    t2[f"{nm} {K}"] = (ln < lm, first)
                    P(f"  T2: median |log(C_cost / C_none)| {ln:.4f} below median |log(C_cost / C_mass)| {lm:.4f} -> "
                      f"{'HOLDS' if ln < lm else 'FAILS'}")
            P("")
    if S:
        P(f"T1 (the gate) over all configurations -> {'HOLDS' if t1_all else 'FAILS'}")
        P(f"damaged configurations (stored L_rev > stored L_norev by more than 5 % in test MSE): {damaged}")
        readable = {c: v for c, (v, first) in t2.items() if first}
        failed = [c for c, v in readable.items() if not v]
        dec = 'Spares' if readable and not failed else f"Also hurts ({', '.join(failed)})" if failed else 'not readable'
        if len(readable) < len(t2):
            dec += f"; not read where T1 clause 1 fails: {[c for c in t2 if c not in readable]}"
        P(f"Decision: {dec}")
    text = '\n'.join(L) + '\n'
    print(text)
    if out:
        with open(out, 'x') as f:
            f.write(text)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
