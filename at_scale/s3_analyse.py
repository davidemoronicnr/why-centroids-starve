"""Analysis of at_scale/s3_table.py: the table at T = 3 and T = 5, predictions 1-6 and the kill criteria.

Run:  python at_scale/s3_analyse.py results/<date>_s3_table [OUT]
Prints the analysis; stores it in OUT if given, never over an existing file.
"""
import json
import os
import sys

import numpy as np

folder = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
if OUT is not None and os.path.exists(OUT):
    sys.exit(f"{OUT} exists and is not overwritten: give a new path")
meta = json.load(open(os.path.join(folder, 'meta.json')))
runs = [json.loads(l) for l in open(os.path.join(folder, 'runs.jsonl'))]
by = {(r['variant'], r['seed'], r['T']): r for r in runs}
K = meta['k']
out = []


def P(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)


def seeds(v, T):
    return sorted(s for (w, s, t) in by if w == v and t == T)


def common(v, T):
    return sorted(set(seeds(v, T)) & set(seeds('lloyd25', 0)))


def relL(v, T, key, keyL=None):
    """per-seed relative difference of cell v at T against lloyd25 (keyL: lloyd25's key, default the same)."""
    return np.array([100 * (by[(v, s, T)][key] / by[('lloyd25', s, 0)][keyL or key] - 1) for s in common(v, T)])


def rel(a, b, T, key):
    cs = sorted(set(seeds(a, T)) & set(seeds(b, T)))
    return np.array([100 * (by[(a, s, T)][key] / by[(b, s, T)][key] - 1) for s in cs])


def med(v, T, f):
    return float(np.median([f(by[(v, s, T)]) for s in seeds(v, T)]))


def mr(x, f='.3f'):
    return f"{np.median(x):+{f}} ({np.min(x):+{f}} to {np.max(x):+{f}})" if len(x) else 'n/a'


def verdict(ok):
    return 'HOLDS' if ok else 'FAILS'


P(f"S3: DEEP*, n = {meta['n']:,}, k = {K:,}, T = {meta['epochs']}; the authors' GPU class (FP32) on {meta['gpu']}; "
  f"seeds {meta['seeds']}")
P(f"run {meta['started']} on {meta['host']}; torch {meta['versions']['torch']}, faiss {meta['versions']['faiss']} "
  f"({meta['versions']['faiss_install']}); code at git {meta['git_commit']}{' + uncommitted changes' if meta['git_dirty'] else ''}; "
  f"data fingerprints match: {meta['data']['fingerprints_match']}")
if not all(r.get('finite', True) for r in runs):
    P("WARNING: non-finite centroids in at least one run")
cells = [c for c in ('mb_rev', 'mb_norev', 'full_rev', 'full_norev', 'iid_rev', 'wl_rev', 'H_rev')]
if seeds('lloyd25', 0):
    P(f"lloyd25 (the reference): train {med('lloyd25', 0, lambda r: r['train_mse']):.6f}, test {med('lloyd25', 0, lambda r: r['test_mse']):.6f}; "
      f"after 20 more (Lloyd 45): train {med('lloyd25', 0, lambda r: r['train_mse_after20']):.6f}; starved "
      f"{100 * med('lloyd25', 0, lambda r: r['final']['starved']) / K:.2f} %; audit r {med('lloyd25', 0, lambda r: r['audit']['r']):.0f}, "
      f"r_P {med('lloyd25', 0, lambda r: r['audit']['r_P']):.0f}")
G = {}
for T in meta['epochs']:
    P()
    P(f"T = {T}: per-seed relative differences against lloyd25, medians (range); +20 = after 20 more Lloyd iterations, "
      f"against Lloyd 45")
    P(f"{'cell':<11} {'n':>2} {'train vs Lloyd':>26} {'test vs Lloyd':>26} {'train +20 vs Lloyd45':>26} {'starved':>8} "
      f"{'revivals':>9} {'audit r':>8} {'r_P':>6}")
    for c in cells:
        if not seeds(c, T):
            continue
        tr = relL(c, T, 'train_mse'); te = relL(c, T, 'test_mse'); t20 = relL(c, T, 'train_mse_after20')
        G[(c, T)] = float(np.median(tr))
        P(f"{c:<11} {len(seeds(c, T)):>2} {mr(tr):>26} {mr(te):>26} {mr(t20):>26} "
          f"{100 * med(c, T, lambda r: r['final']['starved']) / K:>7.2f}% {med(c, T, lambda r: r.get('revivals', {}).get('total', 0)):>9.0f} "
          f"{med(c, T, lambda r: r['audit']['r']):>8.0f} {med(c, T, lambda r: r['audit']['r_P']):>6.0f}")
P()
ok1, kill = True, False
for T in meta['epochs']:
    if all((c, T) in G for c in ('mb_rev', 'mb_norev', 'full_rev', 'full_norev')):
        te = np.median(relL('mb_rev', T, 'test_mse'))
        o = G[('mb_rev', T)] < 0 and te < 0 and G[('mb_norev', T)] > 0 and G[('full_rev', T)] > 0 and G[('full_norev', T)] > 0
        ok1 &= o
        d = np.median(rel('full_rev', 'mb_rev', T, 'train_mse'))
        kill |= abs(d) <= 0.1
        P(f"1   T = {T}: mb_rev below Lloyd in train ({G[('mb_rev', T)]:+.3f} %) and test ({te:+.3f} %); mb_norev "
          f"({G[('mb_norev', T)]:+.3f} %), full_rev ({G[('full_rev', T)]:+.3f} %), full_norev ({G[('full_norev', T)]:+.3f} %) above "
          f"-> {verdict(o)}")
        P(f"Kill T = {T}: full_rev against mb_rev, train MSE, median per seed {d:+.3f} % (killed if within 0.1 %)")
P(f"-> prediction 1 {verdict(ok1)} at both T; kill {'TRIGGERED' if kill else 'not triggered'}")
for T in meta['epochs']:
    if ('mb_rev', T) in G:
        t20 = np.median(relL('mb_rev', T, 'train_mse_after20'))
        P(f"2   T = {T}: mb_rev after 20 more Lloyd iterations against Lloyd 45: {t20:+.3f} % -> {verdict(t20 < 0)}")
for T in meta['epochs']:
    if ('iid_rev', T) in G:
        P(f"3   T = {T}: iid_rev against Lloyd in train: {G[('iid_rev', T)]:+.3f} % -> {verdict(G[('iid_rev', T)] < 0)}")
for T in meta['epochs']:
    if all((c, T) in G for c in ('mb_rev', 'mb_norev', 'full_rev', 'full_norev')):
        rL = med('lloyd25', 0, lambda r: r['audit']['r'])
        rm, rf, rfn, rmn = (med(c, T, lambda r: r['audit']['r']) for c in ('mb_rev', 'full_rev', 'full_norev', 'mb_norev'))
        stm = med('mb_norev', T, lambda r: r['final']['starved'])
        o = rm <= rL / 2 and rL / 1.5 <= rf <= 1.5 * rL and rL / 1.5 <= rfn <= 1.5 * rL and rmn >= stm
        P(f"4   T = {T}: audit r: lloyd25 {rL:.0f}, mb_rev {rm:.0f}, full_rev {rf:.0f}, full_norev {rfn:.0f}, mb_norev {rmn:.0f} "
          f"(its starved clusters {stm:.0f}) -> {verdict(o)}; kill of the audit's reading (mb_rev within a factor 1.5 of "
          f"Lloyd): {'TRIGGERED' if rL / 1.5 <= rm <= 1.5 * rL else 'not triggered'}")
for T in meta['epochs']:
    if ('mb_rev', T) in G and ('wl_rev', T) in G:
        gm, gw = -G[('mb_rev', T)], -G[('wl_rev', T)]
        reading = ('the re-seeding of the cold start is the main source of the gain' if gw < gm / 2 else
                   'the gain does not need the cold start' if gw > 0.8 * gm else 'both contribute')
        P(f"5   T = {T}: gain over Lloyd, mb_rev {gm:+.3f} %, wl_rev {gw:+.3f} % (ratio {gw / gm:.2f}) -> {reading}"
          + ("" if T == 3 else " (reported; the rule is read at T = 3)"))
for T in meta['epochs']:
    if ('mb_rev', T) in G and ('H_rev', T) in G:
        tr, te = np.median(rel('H_rev', 'mb_rev', T, 'train_mse')), np.median(rel('H_rev', 'mb_rev', T, 'test_mse'))
        P(f"6   T = {T}: H_rev against mb_rev: train {tr:+.3f} %, test {te:+.3f} % -> {verdict(tr < 0 and abs(te) <= 0.1)}")
if OUT is not None:
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, 'x').write('\n'.join(out) + '\n')
