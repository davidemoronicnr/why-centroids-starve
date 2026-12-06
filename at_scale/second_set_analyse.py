"""Analysis of block 3 (at_scale/second_set.py): the predictions E1-E6 and the decision, as registered there.

Written on 24 Nov 2026 between 17:01 and 17:02 (commit a3a8a30), after the code test on spacev and before the
registered runs. [The time was given as "about 17:05" until 24 Nov, 17:27; corrected from the commit.]

Reads results/<folder>/runs.jsonl and the D of results/2026-11-24_second_set_<data>_dimension/dimension.json.
E4 needs both sets' main folders; while one is missing it prints what is there and says E4 is not yet read.

Run:  python at_scale/second_set_analyse.py results/<folder> [OUT]     (OUT is written once, never over a file)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ARMS = ['lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev']
# DEEP, from results/2026-11-22_sh_paper/analysis.txt (medians over seeds 1-10) and
# results/2026-11-22_s4_effective_dimension/analysis.txt
DEEP = dict(L_norev=28.66, lloyd25=0.45, D_plugin_min200=31.23, D_ustat_min20=43.56)


def runs(folder):
    out = {}
    for r in map(json.loads, open(os.path.join(folder, 'runs.jsonl'))):
        out[(r['variant'], r['seed'])] = r
    return out


def med(v):
    return float(np.median(v))


def rng(v):
    return f"{med(v):+.3f} ({min(v):+.3f} to {max(v):+.3f})"


def ck(r, u):
    for c in r['checkpoints'] if 'checkpoints' in r else []:
        if c['u'] == u:
            return c['starved']
    return None


def summary(folder):
    R = runs(folder)
    meta = json.load(open(os.path.join(folder, 'meta.json')))
    k = meta['k']
    seeds = sorted({s for (_, s) in R})
    S = {}
    for a in ARMS:
        rs = [R[(a, s)] for s in seeds if (a, s) in R]
        S[a] = dict(n=len(rs), starved=[100 * r['final']['starved'] / k for r in rs],
                    revivals=[r.get('revivals', {}).get('total', 0) for r in rs],
                    train=[r['train_mse'] for r in rs], aux=[r['test_mse_aux'] for r in rs],
                    u1=[100 * ck(r, 1) / k for r in rs if ck(r, 1) is not None],
                    u4=[100 * ck(r, 4) / k for r in rs if ck(r, 4) is not None],
                    sec=[r['seconds_run'] for r in rs])
    return meta, R, seeds, S


def paired(R, seeds, a, b, key):
    """Per-seed relative differences of a against b, in %."""
    return [100 * (R[(a, s)][key] / R[(b, s)][key] - 1) for s in seeds if (a, s) in R and (b, s) in R]


def main(folder, out=None):
    meta, R, seeds, S = summary(folder)
    data, k = meta['data'], meta['k']
    dim = json.load(open(os.path.join(ROOT, 'results', f'2026-11-24_second_set_{data}_dimension', 'dimension.json')))
    L = []
    P = L.append
    P(f"Block 3, {data}: n = {meta['n']:,}, k = {k:,}, T = {meta['T']}; seeds {seeds}; {meta['gpu']}")
    P(f"run {meta['started']} on {meta['host']}; code at git {meta['git_commit']} (dirty: {meta['git_dirty']}); "
      f"faiss {meta['versions']['faiss']}, torch {meta['versions']['torch']}; data check {meta['data_check']}")
    P(f"D (k = 16,384, Lloyd 25, seed 1): plug-in >= 200 rows {dim['D_plugin_min200']:.2f}, U-statistic >= 20 rows "
      f"{dim['D_ustat_min20']:.2f} -> {dim['applies']} applies")
    if meta['profile'] != 'main':
        P("(code test: the predictions are evaluated below only to exercise the code; they are read on the main run)")
    P("")
    P("Medians over the seeds (range). starved = clusters below 5 % of the mean size, % of k")
    P(f"{'arm':<8} {'n':>2} {'starved end':>22} {'upd 1':>7} {'upd 4':>7} {'revivals':>9} {'train MSE':>12} "
      f"{'held-out MSE':>13} {'run s':>6}")
    for a in ARMS:
        s = S[a]
        if not s['n']:
            continue
        u1 = f"{med(s['u1']):7.2f}" if s['u1'] else '      -'
        u4 = f"{med(s['u4']):7.2f}" if s['u4'] else '      -'
        P(f"{a:<8} {s['n']:>2} {med(s['starved']):6.2f} ({min(s['starved']):5.2f} to {max(s['starved']):5.2f}) {u1} {u4} "
          f"{med(s['revivals']):9.0f} {med(s['train']):12.6g} {med(s['aux']):13.6g} {med(s['sec']):6.1f}")
    P("")
    P("Per-seed relative differences, % (median, range)")
    for a in ARMS[1:]:
        for key, lab in (('train_mse', 'train'), ('test_mse_aux', 'held-out')):
            v = paired(R, seeds, a, 'lloyd25', key)
            if v:
                P(f"  {a:<8} vs lloyd25  {lab:<9} {rng(v)}")
    for a, b in (('H_norev', 'L_rev'), ('H_rev', 'L_rev'), ('H_norev', 'L_norev')):
        for key, lab in (('train_mse', 'train'), ('test_mse_aux', 'held-out')):
            v = paired(R, seeds, a, b, key)
            if v:
                P(f"  {a:<8} vs {b:<8} {lab:<9} {rng(v)}")
    P("")
    P("Time course: median starved, % of k (start; u = update; closing)")
    for a in ARMS[1:]:
        rs = [R[(a, s)] for s in seeds if (a, s) in R]
        if not rs:
            continue
        us = [c['u'] for c in rs[0]['checkpoints']]
        P(f"  {a:<8} " + '  '.join(f"{u}:{med([100 * c['starved'] / k for r in rs for c in r['checkpoints'] if c['u'] == u]):.2f}"
                                    for u in us))
    P("")
    # predictions
    st = {a: med(S[a]['starved']) for a in ARMS if S[a]['n']}
    ok = lambda b: 'HOLDS' if b else 'FAILS'                                 # noqa: E731
    hl = paired(R, seeds, 'H_norev', 'L_rev', 'train_mse')
    rev_ratio = med(S['H_rev']['revivals']) / med(S['L_rev']['revivals']) if med(S['L_rev']['revivals']) else float('nan')
    e1 = dict(starve_L=st['L_norev'] >= 15, starve_H=st['H_norev'] <= 0.5, train=med(hl) <= 0, revive=rev_ratio < 0.01)
    P(f"E1  (applies: {dim['applies'] == 'E1'}) L_norev starved {st['L_norev']:.2f} % >= 15: {e1['starve_L']}; "
      f"H_norev {st['H_norev']:.2f} % <= 0.5: {e1['starve_H']}; H_norev vs L_rev train median {med(hl):+.3f} % <= 0: "
      f"{e1['train']}; H_rev / L_rev revivals {rev_ratio:.4f} < 0.01: {e1['revive']} -> {ok(all(e1.values()))}")
    ex = st['L_norev'] - st['lloyd25']
    P(f"E2  (applies: {dim['applies'] == 'E2'}) L_norev - lloyd25 starved {ex:.2f} points <= 3 -> {ok(ex <= 3)}")
    e3 = st['H_norev'] <= 0.2 * st['L_norev']
    P(f"E3  (applies: {dim['applies'] == 'E3'}) H_norev {st['H_norev']:.2f} % <= a fifth of L_norev's "
      f"{st['L_norev']:.2f} % -> {ok(e3)}")
    held = {'E1': all(e1.values()), 'E2': ex <= 3, 'E3': e3}[dim['applies']]
    contra = (min(dim['D_plugin_min200'], dim['D_ustat_min20']) >= 30 and st['L_norev'] < 5) or st['H_norev'] > 2
    decision = ('Contradiction' if contra else
                'Confirms' if dim['applies'] == 'E1' and held else
                'Boundary' if dim['applies'] in ('E2', 'E3') and held else
                f"none of the three ({dim['applies']} applies and fails)")
    P(f"Decision: {decision} ({dim['applies']} applies and {ok(held).lower()}; contradiction clause: {contra})")
    hn = paired(R, seeds, 'H_norev', 'L_norev', 'train_mse')
    if ex > 3:
        P(f"E5  excess starvation {ex:.2f} > 3 points: H_norev below L_norev in train in every seed: "
          f"{sum(v < 0 for v in hn)} of {len(hn)} -> {ok(len(hn) > 0 and all(v < 0 for v in hn))}")
    else:
        P(f"E5  excess starvation {ex:.2f} <= 3 points: not applicable")
    if data == 'spacev':
        lr = med(S['L_rev']['train']) - med(S['lloyd25']['train'])
        P(f"E6  L_rev median train {med(S['L_rev']['train']):.6g} below lloyd25's {med(S['lloyd25']['train']):.6g}: "
          f"{ok(lr < 0)}")
    # E4 across sets
    pts = [('DEEP', DEEP['D_ustat_min20'], DEEP['L_norev'] - DEEP['lloyd25'])]
    for other in ('spacev', 'sift1m'):
        f = os.path.join(ROOT, 'results', f'2026-11-24_second_set_{other}')
        if meta['profile'] == 'main' and os.path.exists(os.path.join(f, 'runs.jsonl')):
            _, _, _, So = summary(f)
            if all(So[a]['n'] == 5 for a in ('L_norev', 'lloyd25')):
                do = json.load(open(os.path.join(ROOT, 'results', f'2026-11-24_second_set_{other}_dimension',
                                                 'dimension.json')))
                pts.append((other, do['D_ustat_min20'], med(So['L_norev']['starved']) - med(So['lloyd25']['starved'])))
    pts.sort(key=lambda p: p[1])
    txt = ', '.join(f"{nm} D {d:.1f} excess {e:.2f}" for nm, d, e in pts)
    if len(pts) == 3:
        P(f"E4  ordered by D (U-statistic): {txt} -> {ok(all(pts[i][2] < pts[i + 1][2] for i in range(2)))}")
    else:
        P(f"E4  not yet read (needs both new sets' main runs): {txt}")
    text = '\n'.join(L) + '\n'
    print(text)
    if out:
        with open(out, 'x') as f:
            f.write(text)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
