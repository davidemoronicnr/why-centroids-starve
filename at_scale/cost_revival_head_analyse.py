"""Analysis of at_scale/cost_revival_head.py (step 3 of 29 Nov 2026, afternoon): reads the gate G, the prediction P1
and the decision exactly as registered in that script's docstring. Written after the code test and before the main
run (29 Nov 2026).

Per configuration, from runs.jsonl of the folder and the stored references named in the script's docstring:
- G: max over seeds of |C_none_head / C_none - 1| in train MSE, against 1e-6.
- C_cost_rep against C_cost (added; no prediction): largest |relative difference| over seeds, and the seeds with the
  same revival count.
- C_cost_head against C_cost: per seed, relative differences in train and held-out error (DEEP1M: aux rows; the paper
  rows are printed too), and the revival counts of both.
- C_cost_head against C_none_head: median and range of the per-seed relative differences.
- Embedding sets: median of the per-seed differences against the stored H_norev for C_cost_head and for C_cost, and
  whether the signs agree (train and held-out).
- P1 on the embedding sets; the decision "Same" or what changes; on the tabular sets the direction of C_cost_head
  against C_none_head beside that of C_cost against C_none.
On the code test there is no H_norev and nothing is predicted: the analysis prints the gate and the differences.

Run:  python at_scale/cost_revival_head_analyse.py results/2026-11-29_cost_revival_head[_codetest_seed99]
Writes analysis.txt into the folder (once; rule 4).
"""
import json
import os
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MED = statistics.median
EMB = ('deep1m', 'spacev', 'sift1m')
HELD = dict(deep1m='test_mse_aux', spacev='test_mse_aux', sift1m='test_mse_aux')
TOL_G, TOL_P1 = 1e-6, 0.19


def jsonl(path, key):
    out = {}
    for r in map(json.loads, open(os.path.join(ROOT, path))):
        k = key(r)
        assert k not in out, (path, k)
        out[k] = r
    return out


def rel(a, b):
    return 100 * (a / b - 1)


def main(folder):
    out_path = os.path.join(folder, 'analysis.txt')
    if os.path.exists(out_path):
        sys.exit(f"{out_path} exists (rule 4)")
    meta = json.load(open(os.path.join(folder, 'meta.json')))
    main_profile = meta['profile'] == 'main'
    sfx = '' if main_profile else '_codetest_seed99'
    runs = jsonl(os.path.relpath(os.path.join(folder, 'runs.jsonl'), ROOT),
                 lambda r: (r['dataset'], r['k'], r['variant'], r['seed']))
    seeds = meta['seeds']
    stored, hnorev = {}, {}
    key2 = lambda r: (r['variant'], r['seed'])                                 # noqa: E731
    stored['deep1m'] = jsonl(f'results/2026-11-24_cost_revival{sfx}/runs.jsonl', key2)
    for s in ('spacev', 'sift1m'):
        stored[s] = jsonl(f'results/2026-11-29_cost_revival_{s}{sfx}/runs.jsonl', key2)
    tab = jsonl(f'results/2026-11-29_cost_revival_tabular{sfx}/runs.jsonl',
                lambda r: (r['dataset'], r['k'], r['variant'], r['seed']))
    if main_profile:
        hnorev['deep1m'] = {s: r for (v, s), r in jsonl('results/2026-11-22_sh_decompose/runs.jsonl', key2).items()
                            if v == 'H_norev'}
        for s in ('spacev', 'sift1m'):
            hnorev[s] = {sd: r for (v, sd), r in jsonl(f'results/2026-11-24_second_set_{s}/runs.jsonl', key2).items()
                         if v == 'H_norev'}
    configs = sorted({(d, k) for d, k, _, _ in runs}, key=lambda c: (c[0] not in EMB, EMB.index(c[0]) if c[0] in EMB
                                                                     else 0, c[0], c[1]))
    L = [f"Step 3 of 29 Nov 2026 (cost-based revival, rule of PR 5975 at {meta['head_commit'][:8]}): analysis of "
         f"{os.path.basename(folder)}, profile {meta['profile']}, seeds {seeds}, code at {meta['git_commit']}"
         f"{' (dirty)' if meta['git_dirty'] else ''}, {meta['gpu']}.",
         "Relative differences in %, paired by seed. Held-out: DEEP1M aux rows (paper rows in brackets), SPACEV-1M and "
         "SIFT1M the 100,000 held-out rows, tabular the test rows.", ""]
    gate_fail, p1_fail, sign_flip, tab_lines = [], [], [], []
    for data, K in configs:
        emb = data in EMB
        held = HELD.get(data, 'test_mse_test')
        ref = (lambda v, s: stored[data][(v, s)]) if emb else (lambda v, s: tab[(data, K, v, s)])
        g = lambda v, s: runs[(data, K, v, s)]                                  # noqa: E731
        L.append(f"== {data} k={K}")
        gmax = max(abs(g('C_none_head', s)['train_mse'] / ref('C_none', s)['train_mse'] - 1) for s in seeds)
        gok = gmax <= TOL_G
        if not gok:
            gate_fail.append(f"{data} {K}")
        L.append(f"  G   C_none_head vs stored C_none, train, largest |rel|: {gmax:.1e} -> {'holds' if gok else 'FAILS'}")
        rep = [(rel(g('C_cost_rep', s)['train_mse'], ref('C_cost', s)['train_mse']),
                rel(g('C_cost_rep', s)[held], ref('C_cost', s)[held]),
                g('C_cost_rep', s)['revivals'] == ref('C_cost', s)['revivals']) for s in seeds]
        L.append(f"  rep C_cost_rep vs stored C_cost (added): largest |rel| train {max(abs(a) for a, _, _ in rep):.4f}, "
                 f"held-out {max(abs(b) for _, b, _ in rep):.4f}; same revivals in {sum(c for *_, c in rep)} of "
                 f"{len(seeds)} seeds")
        L.append(f"  {'seed':>4} {'revivals head / C_cost':>23} {'train vs C_cost':>16} {'held-out vs C_cost':>19}"
                 + ("  (paper rows)" if data == 'deep1m' else '') + f" {'starved head':>13}")
        rows = []
        for s in seeds:
            h, c = g('C_cost_head', s), ref('C_cost', s)
            dt, dh = rel(h['train_mse'], c['train_mse']), rel(h[held], c[held])
            rows.append((dt, dh))
            extra = f"  ({rel(h['test_mse_paper'], c['test_mse_paper']):+.4f})" if data == 'deep1m' else ''
            L.append(f"  {s:>4} {h['revivals']:>11} / {c['revivals']:<9} {dt:>+15.4f} {dh:>+18.4f}{extra} "
                     f"{h['final']['starved']:>13}")
        vn_t = [rel(g('C_cost_head', s)['train_mse'], g('C_none_head', s)['train_mse']) for s in seeds]
        vn_h = [rel(g('C_cost_head', s)[held], g('C_none_head', s)[held]) for s in seeds]
        cn_h = [rel(ref('C_cost', s)[held], ref('C_none', s)[held]) for s in seeds]
        L.append(f"  C_cost_head vs C_none_head: train median {MED(vn_t):+.3f} ({min(vn_t):+.3f} to {max(vn_t):+.3f}), "
                 f"held-out median {MED(vn_h):+.3f} ({min(vn_h):+.3f} to {max(vn_h):+.3f}); stored C_cost vs C_none "
                 f"held-out median {MED(cn_h):+.3f}")
        if emb and gok:
            within = all(abs(a) <= TOL_P1 and abs(b) <= TOL_P1 for a, b in rows)
            if main_profile:
                if not within:
                    p1_fail.append(f"{data} ({', '.join(f'seed {s}' for s, (a, b) in zip(seeds, rows) if abs(a) > TOL_P1 or abs(b) > TOL_P1)})")
                L.append(f"  P1  |C_cost_head / C_cost - 1| <= {TOL_P1} % in train and held-out, every seed -> "
                         f"{'holds' if within else 'FAILS'}")
                for err, f in (('train', 'train_mse'), ('held-out', held)):
                    hh = MED([rel(g('C_cost_head', s)[f], hnorev[data][s][f]) for s in seeds])
                    cc = MED([rel(ref('C_cost', s)[f], hnorev[data][s][f]) for s in seeds])
                    same = (hh > 0) == (cc > 0) and hh != 0 and cc != 0
                    if not same:
                        sign_flip.append(f"{data} {err}")
                    L.append(f"  vs stored H_norev, {err}: C_cost_head median {hh:+.3f}, C_cost median {cc:+.3f} -> "
                             f"{'same sign' if same else 'SIGN DIFFERS'}")
            else:
                L.append(f"  (code test: within {TOL_P1} % in every seed: {within}; not a prediction)")
        if not emb and gok:
            dh, dc = MED(vn_h), MED(cn_h)
            tab_lines.append(f"  {data} k={K}: C_cost_head {'raises' if dh > 0 else 'lowers'} the test error against "
                             f"C_none_head (median {dh:+.1f} %); stored C_cost against C_none: "
                             f"{'raises' if dc > 0 else 'lowers'} ({dc:+.1f} %)")
        L.append("")
    L.append("== Reading")
    L.append(f"G: {'holds in every configuration' if not gate_fail else 'FAILS in ' + ', '.join(gate_fail)}"
             + (" (C_cost_head not read there)" if gate_fail else ''))
    if main_profile:
        emb_gate = [c for c in gate_fail if c.split()[0] in EMB]
        if emb_gate:
            L.append("Decision for the paper: not read on " + ', '.join(emb_gate) + " (gate)")
        elif not p1_fail and not sign_flip:
            L.append('Decision for the paper: "Same" (P1 holds on DEEP1M, SPACEV-1M and SIFT1M, and the signs against '
                     'H_norev agree in train and held-out error on each)')
        else:
            L.append("Decision for the paper: what changes -"
                     + (f" P1 FAILS on {'; '.join(p1_fail)}." if p1_fail else " P1 holds.")
                     + (f" Sign against H_norev differs: {', '.join(sign_flip)}." if sign_flip else
                        " Signs against H_norev agree."))
    L.append("Tabular sets (no direction predicted):")
    L += tab_lines
    text = '\n'.join(L) + '\n'
    print(text)
    with open(out_path, 'x') as f:
        f.write(text)


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]))
