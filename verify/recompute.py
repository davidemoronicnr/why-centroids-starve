"""Tier 0: every table of the paper recomputed from the stored outputs in results/ (29 Nov 2026).

Standard library only. Each function below reads stored files (runs.jsonl, dimension files, the certificate's runs)
and returns the values of one table's cells as {(row, column): [value, ...]}, in the order the cell prints them (a
median, then the ends of a range). Row and column indices are those of verify/paper_tables.json, the snapshot of the
LaTeX source; label columns are not recomputed. Where the paper's numbers come from a rule not stated in a stored file,
the rule used here is written beside the code ("rule").

Statistics, as the paper states them: medians over seeds; "per-seed differences" are relative differences in % of
each seed's run against the reference run of the same seed, then their median (and range); "ratio of medians" is the
relative difference of the two medians. Starved fractions are in % of k.
"""
import json
import math
import pathlib
import re
import statistics

MED = statistics.median


def load(results, folder, pattern='runs*.jsonl'):
    rows = []
    for f in sorted((results / folder).glob(pattern)):
        rows += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    if not rows:
        raise FileNotFoundError(f"no {pattern} in {results / folder}")
    return rows


def pick(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def by_seed(rows, key='variant', **kw):
    out = {}
    for r in rows:
        if all(r.get(k) == v for k, v in kw.items()):
            out.setdefault(r[key], {})[r['seed']] = r
    return out


def rel(a, b):
    return 100.0 * (a / b - 1)


def paired(A, B, field):
    """Per-seed relative differences (%) of A against B over the common seeds; returns [median, min, max]."""
    v = [rel(A[s][field], B[s][field]) for s in sorted(A) if s in B]
    return [MED(v), min(v), max(v)]


def starved_pct(R, k):
    return 100.0 * MED([r['final']['starved'] for r in R.values()]) / k


def revivals(R):
    vals = []
    for r in R.values():
        v = r.get('revivals')
        vals.append(v['total'] if isinstance(v, dict) else (v or 0))
    return MED(vals)


def ck(r, u):
    for c in r.get('checkpoints', []):
        if c['u'] == u:
            return c['starved']
    raise KeyError(u)


# ---------------------------------------------------------------------------------------------------------------------
def table_main(results):
    """Table 1 (tab:main). DEEP1M, k = 16,384, T = 3, ten seeds. Columns 3-6: starved, revivals, train, test."""
    k = 16384
    sh = by_seed(load(results, '2026-11-22_sh_paper'))
    s1 = by_seed(load(results, '2026-11-21_s1_starvation'))
    s1b = by_seed(load(results, '2026-11-22_s1b_cold_start'))
    L = sh['lloyd25']
    out = {(0, 3): [starved_pct(L, k)], (0, 5): [0.0], (0, 6): [0.0]}

    def row(i, R, ref):
        out[(i, 3)] = [starved_pct(R, k)]
        out[(i, 4)] = [revivals(R)]
        out[(i, 5)] = [paired(R, ref, 'train_mse')[0]]
        out[(i, 6)] = [paired(R, ref, 'test_mse')[0]]

    row(1, sh['L_rev'], L)
    row(2, sh['L_norev'], L)
    row(3, s1['iid'], s1['lloyd25'])          # rule: the s1 runs are paired with s1's own Lloyd 25, same starts
    row(4, s1['full'], s1['lloyd25'])
    W = s1b['warm_lloyd']
    out[(5, 3)] = [starved_pct(W, k)]
    out[(5, 4)] = [revivals(W)]
    # the dagger: ratio of medians of two runs with the same starts (s1b's warm_lloyd against S-H's Lloyd 25)
    out[(5, 5)] = [rel(MED([r['train_mse'] for r in W.values()]), MED([r['train_mse'] for r in L.values()]))]
    out[(5, 6)] = [rel(MED([r['test_mse'] for r in W.values()]), MED([r['test_mse'] for r in L.values()]))]
    row(6, sh['H_rev'], L)
    row(7, sh['H_norev'], L)
    return out


def table_2x2(results):
    """Table 2 (tab:2x2). Five seeds; T = 3 and T = 5: train / test against Lloyd 25, and revivals."""
    rows = load(results, '2026-11-22_s3_table')
    L = by_seed(rows, T=0)['lloyd25']
    out = {}
    for i, v in enumerate(['mb_rev', 'mb_norev', 'full_rev', 'full_norev', 'iid_rev', 'wl_rev', 'H_rev']):
        for col, T in ((2, 3), (4, 5)):
            R = by_seed(rows, T=T)[v]
            out[(i, col)] = [paired(R, L, 'train_mse')[0], paired(R, L, 'test_mse')[0]]
            out[(i, col + 1)] = [revivals(R)]
    return out


def _dgx(results, folder):
    rows = load(results, folder)
    meta = json.loads(sorted((results / folder).glob('meta*.json'))[0].read_text())
    return by_seed(rows), meta


def table_scale(results):
    """Table 3 (tab:scale). The three DGX steps: k, n, starved NC and HK, e-means vs Lloyd, HK vs e-means."""
    out = {}
    for i, folder in enumerate(['2026-11-23_dgx_d1', '2026-11-23_dgx_d2', '2026-11-23_dgx_d3']):
        R, meta = _dgx(results, folder)
        k = meta['k']
        out[(i, 0)] = [k]
        out[(i, 1)] = [meta['n']]
        out[(i, 2)] = [starved_pct(R['L_norev'], k)]
        out[(i, 3)] = [starved_pct(R['H_norev'], k)]
        out[(i, 4)] = [paired(R['L_rev'], R['lloyd25'], 'train_mse')[0]]
        out[(i, 5)] = paired(R['H_norev'], R['L_rev'], 'train_mse')
        out[(i, 6)] = paired(R['H_norev'], R['L_rev'], 'test_mse_aux')
    return out


def table_sets(results):
    """Table 4 (tab:sets). SIFT1M and SPACEV-1M from the laptop runs; DEEP1M from D1 (the A100)."""
    out = {}
    deep = json.loads((results / '2026-11-22_s4_effective_dimension' / 'deep.json').read_text())['results']
    specs = [(0, 'sift1m', 128), (1, 'deep', 96), (2, 'spacev', 100)]
    for i, data, d in specs:
        if data == 'deep':
            R, meta = _dgx(results, '2026-11-23_dgx_d1')
            D = (deep['k16384_min200']['plugin']['median'], deep['k16384_min20']['ustat']['median'])
        else:
            R = by_seed(load(results, f'2026-11-24_second_set_{data}'))
            dim = json.loads((results / f'2026-11-24_second_set_{data}_dimension' / 'dimension.json').read_text())
            D = (dim['D_plugin_min200'], dim['D_ustat_min20'])
        k = 16384
        out[(i, 1)] = [d]
        out[(i, 2)] = [D[0], D[1]]                 # printed as a span of integers
        out[(i, 3)] = [starved_pct(R['lloyd25'], k)]
        out[(i, 4)] = [starved_pct(R['L_norev'], k)]
        out[(i, 5)] = [starved_pct(R['H_norev'], k)]
        out[(i, 6)] = [revivals(R['L_rev'])]
        out[(i, 7)] = [revivals(R['H_rev'])]
        out[(i, 8)] = [paired(R['L_rev'], R['lloyd25'], 'train_mse')[0]]
        out[(i, 9)] = [paired(R['H_norev'], R['L_rev'], 'train_mse')[0]]
        out[(i, 10)] = [paired(R['H_norev'], R['L_rev'], 'test_mse_aux')[0]]
    return out


def table_decompose(results):
    """Table 5 (tab:decompose). sh_decompose: starved after update 4 and at the end; train and aux against Lloyd 25."""
    k = 16384
    R = by_seed(load(results, '2026-11-22_sh_decompose'))
    L = R['lloyd25']
    out = {}
    names = ['L_rev', 'H_norev', 'H_cnt_norev', 'H_hm_norev', 'H_hm_rev', 'H_until5_norev', 'H_until16_norev',
             'Hartigan3', 'Hartigan25']
    for i, v in enumerate(names):
        X = R[v]
        if not v.startswith('Hartigan'):
            out[(i, 3)] = [100.0 * MED([ck(r, 4) for r in X.values()]) / k]
        out[(i, 4)] = [starved_pct(X, k)]
        out[(i, 5)] = [paired(X, L, 'train_mse')[0]]
        out[(i, 6)] = [paired(X, L, 'test_mse_aux')[0]]
    return out


def table_others(results):
    """Table 6 (tab:others). Public implementations and cost-based revival: ratios of medians to Faiss k-means over
    seeds 1-5; HK: medians of per-seed differences against Lloyd 25 over ten seeds."""
    bl = load(results, '2026-11-22_baselines_cpu')
    seeds = (1, 2, 3, 4, 5)

    def med_of(rows, f):
        return MED([r[f] for r in rows if r['seed'] in seeds])

    ref = pick(bl, method='faiss25')
    out = {}
    fields = ['train_mse', 'test_mse_paper', 'test_mse_aux']
    for i, m in enumerate(['emeans_cpu', 'pisces', 'hmeans']):
        rows = pick(bl, method=m)
        out[(i, 1)] = [MED([r['info']['splits'] for r in rows if r['seed'] in seeds])]
        for j, f in enumerate(fields):
            out[(i, 2 + j)] = [rel(med_of(rows, f), med_of(ref, f))]
    cr = pick(load(results, '2026-11-24_cost_revival'), variant='C_cost')
    out[(3, 1)] = [MED([r['revivals'] for r in cr])]
    for j, f in enumerate(fields):
        out[(3, 2 + j)] = [rel(med_of(cr, f), med_of(ref, f))]
    R = by_seed(load(results, '2026-11-22_sh_decompose'))
    out[(4, 1)] = [revivals(R['H_norev'])]
    for j, f in enumerate(fields):
        out[(4, 2 + j)] = [paired(R['H_norev'], R['lloyd25'], f)[0]]
    return out


def table_synthetic(results):
    """Table 7 (tab:synthetic). Median starved fraction (%) over three seeds per (D, w); the first row prints the
    largest of the medians of D = 2, 4, 8 (rule: the paper groups them because all are zero)."""
    rows = load(results, '2026-11-23_s4_synthetic_window')
    W = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    out = {}
    for i, Ds in enumerate([(2, 4, 8), (16,), (32,), (64,)]):
        for j, w in enumerate(W):
            out[(i, 1 + j)] = [max(100.0 * MED([r['starved_frac'] for r in pick(rows, D=D, w=w)]) for D in Ds)]
    return out


def table_lowd(results):
    """Table 8 (tab:lowd). S-N: D of Lloyd's clusters of seed 1 (plug-in; clusters of 200+ rows, or of 20+ rows
    where fewer than two clusters reach 200: rule inferred from the asterisks), excess starved of NC without revival
    over Lloyd (median per seed, % of k), test error against Lloyd 25 (medians of per-seed differences)."""
    rows = load(results, '2026-11-23_sn_negative')
    out = {}
    order = [('covertype', 256), ('covertype', 1024), ('covertype', 4096), ('kddcup99', 256), ('kddcup99', 1024),
             ('kddcup99', 4096), ('shuttle', 256), ('shuttle', 1024)]
    for i, (ds, k) in enumerate(order):
        R = by_seed(rows, key='arm', dataset=ds, k=k)
        dim = R['lloyd25'][1]['dimension']
        g = 'ge200' if (dim['ge200'].get('clusters') or 0) >= 2 else 'ge20'
        out[(i, 1)] = [k]
        out[(i, 2)] = [dim[g]['plugin']]
        out[(i, 3)] = [MED([100.0 * (R['L_norev'][s]['final']['starved'] - R['lloyd25'][s]['final']['starved']) / k
                            for s in R['lloyd25']])]
        for j, arm in enumerate(['L_rev', 'L_norev', 'H_norev']):
            out[(i, 4 + j)] = [paired(R[arm], R['lloyd25'], 'test_mse_test')[0]]
    return out


def table_depth(results):
    """Table 9 (tab:depth). The landscape certificate, version lloyd20, five seeds per method. Costs and barriers in
    units of 1e-7 F(C_0); depth, Lloyd and aux. in %."""
    rows = pick(load(results, '2026-11-23_landscape_certificate'), version='lloyd20')
    out = {}
    for i, arm in enumerate(['L_norev', 'lloyd25', 'L_rev', 'H_norev', 'hmeans', 'pisces', 'Hartigan25']):
        R = pick(rows, arm=arm)
        # curve[-1] is the chain after the last threshold; its b_seq and d are stored relative to F(C_0)
        bseq = [r['curve'][-1]['b_seq'] * 1e7 for r in R]
        dep = [100.0 * r['curve'][-1]['d'] for r in R]
        out[(i, 1)] = [MED([r['F0'] for r in R])]
        out[(i, 2)] = [MED([r['q1']['P_ub_rel'] * 1e7 for r in R])]
        out[(i, 3)] = [MED([r['q1']['size'] for r in R])]
        out[(i, 4)] = [MED(bseq), max(bseq)]
        out[(i, 5)] = [MED(dep), min(dep), max(dep)]
        out[(i, 6)] = [MED([100.0 * r['d_L'] for r in R])]
        out[(i, 7)] = [MED([rel(r['end']['test_mse_aux'], r['start']['test_mse_aux']) for r in R])]
    return out


TABLES = {'tab:main': table_main, 'tab:2x2': table_2x2, 'tab:scale': table_scale, 'tab:sets': table_sets,
          'tab:decompose': table_decompose, 'tab:others': table_others, 'tab:synthetic': table_synthetic,
          'tab:lowd': table_lowd, 'tab:depth': table_depth}

# Cells quoted from other papers: none of the nine tables quotes another paper's numbers (Table 6 reruns the public
# implementations on our machine). Listed here so that the report says so.
QUOTED = {}


def decimals(s):
    return len(s.split('.')[1]) if '.' in s else 0


def compare_number(printed, value):
    """(matches, near_boundary): the value rounds to the printed number; it lies within min(1e-3, step / 10) of a
    rounding boundary. step is one unit of the last printed digit; an integer of four or more digits ending in zeros
    (Table 9 prints barriers to three significant figures, e.g. 1,070) has the step of its last non-zero digit."""
    d = decimals(printed)
    p = float(printed)
    step = 10.0 ** -d
    digits = printed.lstrip('+-')
    if d == 0 and len(digits) >= 4 and digits.endswith('0'):
        step = 10.0 ** (len(digits) - len(digits.rstrip('0')))
    if step >= 1:
        match = abs(round(value / step) * step - p) < step / 2
    else:
        match = abs(round(value, d) - p) < step / 2 or f"{value:.{d}f}".lstrip('+') == f"{p:.{d}f}"
    frac = value / step - math.floor(value / step)
    near = abs(frac - 0.5) * step < min(1e-3, step / 10)
    return bool(match), bool(near)


def run(results, snapshot):
    """Compare every recomputed cell with the snapshot. Returns a list of per-cell records."""
    snap = {t['label']: t for t in snapshot['tables']}
    cells = []
    for label, fn in TABLES.items():
        try:
            got = fn(results)
        except Exception as e:                                                # noqa: BLE001
            cells.append(dict(table=label, row=None, col=None, status='ERROR', note=f"{type(e).__name__}: {e}"))
            continue
        rows = snap[label]['rows']
        for (i, j), values in sorted(got.items()):
            printed = rows[i][j]['numbers']
            rec = dict(table=label, row=i, col=j, tex=rows[i][j]['tex'], printed=printed,
                       recomputed=[float(v) for v in values])
            if label == 'tab:sets' and j == 2:              # the D span prints integers
                values = [round(v) for v in values]
            if len(printed) != len(values):
                rec.update(status='MISMATCH', note=f"{len(printed)} printed numbers, {len(values)} recomputed")
            else:
                res = [compare_number(p, v) for p, v in zip(printed, values)]
                rec['status'] = 'MATCH' if all(m for m, _ in res) else 'MISMATCH'
                rec['near_boundary'] = any(n for _, n in res)
            cells.append(rec)
    return cells


def abstract_checks(results, snapshot):
    """The numbers of the abstract against the recomputed table cells (Tables 3, 4 and 9) and Section 5.4.

    Each check names the phrase of the abstract it reads; the phrase must be present in the snapshot's abstract, so
    that a change of wording shows up. Numbers quoted from the e-means paper are listed as not checked."""
    a = snapshot['abstract']
    sets, scale, depth = table_sets(results), table_scale(results), table_depth(results)
    out = []

    def add(phrase, printed, recomputed, ok, source):
        out.append(dict(phrase=phrase, in_abstract=phrase in a, printed=printed, recomputed=recomputed,
                        status=('MATCH' if ok else 'MISMATCH') if phrase in a else 'PHRASE NOT FOUND', source=source))

    # The three numbers are read from the abstract (29 Nov, afternoon: the phrase used to name the printed numbers
    # themselves, so the corrected abstract could not be found).
    m = re.search(r'Without revival, (\d+\.\d), (\d+\.\d) and (\d+\.\d)\\%', a)
    printed3 = m.groups() if m else (None, None, None)
    phrase3 = m.group(0) if m else 'Without revival, <x>, <y> and <z>\\%'
    for (name, i), txt in zip((('SIFT1M', 0), ('DEEP1M', 1), ('SPACEV-1M', 2)), printed3):
        v = sets[(i, 4)][0]
        add(phrase3, txt, round(v, 4), f"{v:.1f}" == txt,
            f"Table 4, NC without revival, starved ({name}): {v:.4f} % rounds to {v:.1f}")
    lmax = max(sets[(i, 3)][0] for i in range(3))
    add('versus under 0.5\\% for Lloyd', '0.5', round(lmax, 4), lmax < 0.5, f"Table 4, Lloyd starved, largest {lmax:.3f} %")
    tr = sorted(round(-sets[(i, 9)][0], 1) for i in range(3))
    add('losses are 0.3--0.4\\% lower in training', '0.3--0.4', tr, tr[0] == 0.3 and tr[-1] == 0.4,
        f"Table 4, HK vs e-means, train: {[round(sets[(i, 9)][0], 3) for i in range(3)]}")
    ho = sorted(round(-sets[(i, 10)][0], 1) for i in range(3))
    # 3 Dec, 13:30 CET: the abstract of main.tex 3c50decc dropped "lower" here (it is carried by "0.3--0.4\% lower").
    add('0.1--0.2\\% on held-out data', '0.1--0.2', ho, ho[0] == 0.1 and ho[-1] == 0.2,
        f"Table 4, HK vs e-means, held-out: {[round(sets[(i, 10)][0], 3) for i in range(3)]}")
    gp = all(scale[(i, 5)][0] < 0 and scale[(i, 6)][0] < 0 for i in (1, 2))
    add('Gains persist on DEEP with 65,536 and 262,144 centroids', '65,536; 262,144',
        [scale[(1, 0)][0], scale[(2, 0)][0]], gp and [scale[(1, 0)][0], scale[(2, 0)][0]] == [65536, 262144],
        "Table 3: HK below e-means in train and aux at both sizes")
    dmed = [depth[(i, 5)][0] for i in range(7)]
    add('0.06--3.2\\% lower', '0.06--3.2', [round(min(dmed), 4), round(max(dmed), 4)],
        f"{min(dmed):.2f}" == '0.06' and f"{max(dmed):.1f}" == '3.2', "Table 9, depth, smallest and largest median")
    bmax = max(depth[(i, 4)][1] for i in range(7)) * 1e-7
    add('rising at most $1.6\\times10^{-4}$', '1.6e-4', bmax, f"{bmax:.1e}" == '1.6e-04',
        "Table 9, barrier, largest over methods and seeds")
    hb = depth[(6, 4)][1] * 1e-7
    # 3 Dec: the abstract of paper_git 4d92a21 reads "bound below" where it read "bound of"; the comparison is unchanged.
    add('persistence bound below $10^{-6}$', '1e-6', hb, hb < 1e-6,
        "Table 9, Hartigan 25, largest barrier; the fixed-point check of Section 5.4 is results/2026-11-24_lcert_fixed_point")
    add('codebooks from seven methods', '7', 7, len([1 for i in range(7) if (i, 1) in depth]) == 7, "Table 9 rows")
    # 5 Dec: the abstract of main.tex c7a26f20 reads "in under three passes" (both versions of the e-means paper) where
    # it read "in about two passes"; the quoted phrase is now held to the same presence check as the others (before,
    # it was marked NOT CHECKED even when absent, so the old phrase passed unseen).
    q = 'in under three passes'
    out.append(dict(phrase=q, in_abstract=q in a, printed='under three passes', recomputed=None,
                    status='NOT CHECKED' if q in a else 'PHRASE NOT FOUND',
                    source='quoted from the e-means paper (Bessa et al., both versions), not a result of this work'))
    return out
