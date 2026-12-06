"""Per-seed statistics quoted in Sections 4.5 and 4.7 of main.tex, recomputed from the stored runs.

Written in the chat on 24 Nov 2026 (evening) as an independent check of the analysis files of that day
(results/2026-11-24_cost_revival/analysis.txt, results/2026-11-24_second_set_*/analysis.txt), and to
compute three things that those files do not print:
  - the ratios of medians of Table 6 to four decimals (two-step rounding had given -0.73 for PISCES);
  - the comparison of cost-based revival with the decayed-count variant of the weighted rule, which
    was NOT registered before the run (main.tex says so);
  - the starved fraction between updates 4 and 24 on the two further sets.
It reads only runs.jsonl files and writes nothing.

Run from this folder:  python3 derived_pairs.py [path of the results folder, default ../results]
Stored output: derived_pairs.txt
"""
import json
import statistics as st
import sys

R = sys.argv[1] if len(sys.argv) > 1 else '../results'
K = 16384
SEEDS = (1, 2, 3, 4, 5)


def load(folder):
    return [json.loads(line) for line in open('%s/%s/runs.jsonl' % (R, folder))]


def arm(rows, name, field='variant'):
    out = {}
    for r in rows:
        if r.get(field) == name and r['seed'] in SEEDS:
            assert r['seed'] not in out, (name, r['seed'])
            out[r['seed']] = r
    assert sorted(out) == list(SEEDS), (name, sorted(out))
    return out


def pct(a, b):
    return 100.0 * (a / b - 1.0)


def paired(A, B, key):
    d = [pct(A[s][key], B[s][key]) for s in SEEDS]
    return '%+.3f (%+.3f to %+.3f)' % (st.median(d), min(d), max(d))


def med(A, key):
    return st.median(A[s][key] for s in SEEDS)


TR, TE, AU = 'train_mse', 'test_mse_paper', 'test_mse_aux'

# ------------------------------------------------------------------ Section 4.7: cost-based revival
cr = load('2026-11-24_cost_revival')
dec = load('2026-11-22_sh_decompose')
shp = load('2026-11-22_sh_paper')
bas = load('2026-11-22_baselines_cpu')
C = {a: arm(cr, a) for a in ('C_cost', 'C_mass', 'C_none', 'R_mass', 'R_none')}
lloyd, hk, hcnt = arm(dec, 'lloyd25'), arm(dec, 'H_norev'), arm(dec, 'H_cnt_norev')
lnorev = arm(shp, 'L_norev')
faiss, pisces, emeans, hmeans = (arm(bas, m, 'method') for m in ('faiss25', 'pisces', 'emeans_cpu', 'hmeans'))

print('Section 4.7, cost-based revival (results/2026-11-24_cost_revival/runs.jsonl; seeds 1-5; DEEP1M, k = 16,384)')
print('  medians: arm, revivals, starved clusters (range), train, test 5,000, aux 100,000')
for a in ('C_cost', 'C_mass', 'C_none', 'R_mass', 'R_none'):
    sv = [C[a][s]['final']['starved'] for s in SEEDS]
    print('    %-7s %5d  %5d (%d-%d) = %.2f %% of k  %.6f  %.6f  %.6f'
          % (a, med(C[a], 'revivals'), st.median(sv), min(sv), max(sv), 100 * st.median(sv) / K,
             med(C[a], TR), med(C[a], TE), med(C[a], AU)))
print('  control: largest |C_none / R_none - 1| in training error: %.2e'
      % max(abs(C['C_none'][s][TR] / C['R_none'][s][TR] - 1) for s in SEEDS))
print('  control: C_none against the stored NC without revival (2026-11-22_sh_paper), train: %s; largest |.|: %.4f %%'
      % (paired(C['C_none'], lnorev, TR), max(abs(pct(C['C_none'][s][TR], lnorev[s][TR])) for s in SEEDS)))
print('  per-seed differences, %: median (range)')
for label, A, B in [('cost-based against Lloyd 25', C['C_cost'], lloyd),
                    ('cost-based against HK without revival', C['C_cost'], hk),
                    ('cost-based against PISCES', C['C_cost'], pisces),
                    ('cost-based against mass-based, same path, release', C['C_cost'], C['R_mass']),
                    ('mass-based, new split against old split', C['C_mass'], C['R_mass']),
                    ('NOT REGISTERED: cost-based against the decayed-count variant, no revival', C['C_cost'], hcnt)]:
    print('    %s' % label)
    print('      train %s   test %s   aux %s' % (paired(A, B, TR), paired(A, B, TE), paired(A, B, AU)))
print('  cost-based below HK in every seed: train %s, test %s, aux %s'
      % tuple(all(C['C_cost'][s][k] < hk[s][k] for s in SEEDS) for k in (TR, TE, AU)))
print('  starved clusters of the decayed-count variant at the end (seeds 1-5): %s'
      % [hcnt[s]['final']['starved'] for s in SEEDS])

print('\nTable 6, ratios of medians to Faiss k-means (results/2026-11-22_baselines_cpu, seeds 1-5), %: train / test / aux')
for label, A in [('e-means, release (CPU)', emeans), ('PISCES (CPU)', pisces), ('h-means (CPU)', hmeans),
                 ('cost-based revival (GPU, commit 6074b69e)', C['C_cost']),
                 ('mass-based, new split (GPU, commit 6074b69e)', C['C_mass']),
                 ('mass-based, release, library path (GPU)', C['R_mass'])]:
    print('    %-46s %+.4f  %+.4f  %+.4f' % (label, *(pct(med(A, k), med(faiss, k)) for k in (TR, TE, AU))))
print('  revivals per run (medians): PISCES %d, cost-based %d'
      % (st.median(pisces[s]['info']['splits'] for s in SEEDS), med(C['C_cost'], 'revivals')))

# ------------------------------------------------------------------ Section 4.5: two further sets
for name, label in (('spacev', 'SPACEV-1M'), ('sift1m', 'SIFT1M')):
    rows = load('2026-11-24_second_set_%s' % name)
    A = {a: arm(rows, a) for a in ('lloyd25', 'L_rev', 'L_norev', 'H_norev', 'H_rev')}
    print('\nSection 4.5, %s (results/2026-11-24_second_set_%s/runs.jsonl; seeds 1-5; held-out = test_mse_aux)' % (label, name))
    for a in ('lloyd25', 'L_norev', 'H_norev', 'L_rev', 'H_rev'):
        sv = [100 * A[a][s]['final']['starved'] / K for s in SEEDS]
        rv = st.median(A[a][s]['revivals']['total'] for s in SEEDS) if a.endswith('_rev') else 0
        print('    %-8s starved at the end %6.2f %% (%.2f to %.2f)   revivals %5d' % (a, st.median(sv), min(sv), max(sv), rv))
    print('    e-means against Lloyd 25:            train %s   held-out %s'
          % (paired(A['L_rev'], A['lloyd25'], TR), paired(A['L_rev'], A['lloyd25'], AU)))
    print('    HK without revival against e-means:  train %s   held-out %s'
          % (paired(A['H_norev'], A['L_rev'], TR), paired(A['H_norev'], A['L_rev'], AU)))
    print('    HK without revival below e-means in every seed: train %s, held-out %s'
          % tuple(all(A['H_norev'][s][k] < A['L_rev'][s][k] for s in SEEDS) for k in (TR, AU)))
    for a in ('L_norev', 'H_norev'):
        line = []
        for u in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48):
            v = [100 * next(c['starved'] for c in A[a][s]['checkpoints'] if c['u'] == u) / K for s in SEEDS]
            line.append('%s: %.2f' % (u, st.median(v)))
        print('    %-8s starved after update  %s' % (a, '  '.join(line)))

print('\nExcess of starved clusters of NC without revival over Lloyd 25, points of k, against D (plug-in / U-statistic):')
print('    SIFT1M 13.65 - 0.28 = %.2f (D 23.4 / 30.9);  DEEP1M 28.66 - 0.45 = %.2f (D 31.2 / 43.6);  '
      'SPACEV-1M 36.46 - 0.38 = %.2f (D 51.0 / 63.8)' % (13.65 - 0.28, 28.66 - 0.45, 36.46 - 0.38))
print('    (DEEP1M: ten seeds on the laptop, results/2026-11-22_sh_paper/analysis.txt; on the A100, five seeds, 28.68 and 0.44)')
