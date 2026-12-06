"""Block 2 of 29 Nov read with the cross-path check of its gate waived (written on 29 Nov 2026, after the run, on
Davide's decision of the same day). The registered analysis (results/2026-11-29_cost_revival_tabular/analysis.txt,
at_scale/cost_revival_tabular_analyse.py) is unchanged: there the decision is "not readable".

What is waived. T1, as registered, required in every configuration:
  (a) C_none and R_none agree in train MSE to 1e-6 relative                          -> held everywhere (0.0e+00)
  (b) C_none and R_none within 0.11 % in train MSE and 210 starved clusters of the
      stored L_norev of S-N (results/2026-11-23_sn_negative)                         -> failed everywhere (0.15-9 %)
  (c) in each damaged configuration, R_mass above R_none in test MSE (median)        -> held everywhere
Only (b) is waived. Why (Davide's decision, on the explanation given in the session of 29 Nov):
  - (b) compares two code paths. The stored S-N runs used our float32 assignment (gpu_driver, mode epoch_own); the
    arms of block 2 use the library's own train() (Triton). Its tolerance came from DEEP1M, where the two paths
    agree within 0.05 %; on these low-dimensional sets with duplicate rows the paths part.
  - T2 compares C_cost with C_none and C_mass, all three on the library's path. (a) shows that the pinned code
    equals the release without revival, so the arms differ only in the revival rule. (b) does not bear on T2.
  - Step 0 of the run reproduced the stored S-N run exactly on its own path, so the stored references are sound.
Everything else is read as registered: the damaged configurations (stored L_rev more than 5 % above stored L_norev in
test MSE, median of the per-seed differences), T2 (median over the seeds of |log(C_cost / C_none)| below that of
|log(C_cost / C_mass)|), and the decision "Spares" / "Also hurts".

Output: results/2026-11-29_cost_revival_tabular/reading_clause2_waived.txt (written once).
Run:  python at_scale/cost_revival_tabular_waiver.py
"""
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FOLDER = os.path.join(ROOT, 'results', '2026-11-29_cost_revival_tabular')
OUT = os.path.join(FOLDER, 'reading_clause2_waived.txt')
MED = statistics.median


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists (rule 4)")
    meta = json.load(open(os.path.join(FOLDER, 'meta.json')))
    R, S = {}, {}
    for line in open(os.path.join(FOLDER, 'runs.jsonl')):
        r = json.loads(line)
        R[(r['dataset'], r['k'], r['variant'], r['seed'])] = r
    for line in open(os.path.join(ROOT, 'results', '2026-11-23_sn_negative', 'runs.jsonl')):
        r = json.loads(line)
        S[(r['dataset'], r['k'], r['arm'], r['seed'])] = r
    seeds = meta['seeds']
    rel = lambda a, b: 100 * (a / b - 1)                                     # noqa: E731
    L = ["Block 2 of 29 Nov, read with the cross-path check (b) of T1 waived (Davide, 29 Nov, after the run).",
         "The registered decision, in analysis.txt, is 'not readable'. Test MSE on the held-out rows; medians over seeds 1-5.",
         "",
         f"{'configuration':<16} {'(a)':>8} {'(c) R_mass/R_none':>18} {'C_cost/C_none':>14} {'C_cost/C_mass':>14} "
         f"{'|log| none':>10} {'|log| mass':>10} {'T2':>6} {'train C_cost/C_none':>20} {'starved C_cost/C_none (% k)':>28}"]
    failed, all_a, all_c = [], True, True
    for ds, ks in meta['configs'].items():
        for K in ks:
            g = lambda arm, s: R[(ds, K, arm, s)]                             # noqa: E731
            a = max(abs(g('C_none', s)['train_mse'] / g('R_none', s)['train_mse'] - 1) for s in seeds)
            dmg = MED([rel(S[(ds, K, 'L_rev', s)]['test_mse_test'], S[(ds, K, 'L_norev', s)]['test_mse_test']) for s in seeds])
            c = MED([rel(g('R_mass', s)['test_mse_test'], g('R_none', s)['test_mse_test']) for s in seeds])
            vn = MED([rel(g('C_cost', s)['test_mse_test'], g('C_none', s)['test_mse_test']) for s in seeds])
            vm = MED([rel(g('C_cost', s)['test_mse_test'], g('C_mass', s)['test_mse_test']) for s in seeds])
            ln = MED([abs(math.log(g('C_cost', s)['test_mse_test'] / g('C_none', s)['test_mse_test'])) for s in seeds])
            lm = MED([abs(math.log(g('C_cost', s)['test_mse_test'] / g('C_mass', s)['test_mse_test'])) for s in seeds])
            tr = MED([rel(g('C_cost', s)['train_mse'], g('C_none', s)['train_mse']) for s in seeds])
            st = (100 * MED([g('C_cost', s)['final']['starved'] for s in seeds]) / K,
                  100 * MED([g('C_none', s)['final']['starved'] for s in seeds]) / K)
            damaged = dmg > 5
            t2 = ln < lm
            all_a &= a <= 1e-6
            if damaged:
                all_c &= c > 0
                if not t2:
                    failed.append(f"{ds} {K}")
            L.append(f"{ds + ' ' + str(K):<16} {a:>8.1e} {c:>+17.1f}% {vn:>+13.1f}% {vm:>+13.1f}% {ln:>10.3f} {lm:>10.3f} "
                     f"{('holds' if t2 else 'FAILS') if damaged else 'n/a':>6} {tr:>+19.1f}% {st[0]:>13.2f} / {st[1]:<12.2f}"
                     + ('' if damaged else '   (not a damaged configuration)'))
    L += ["",
          f"(a) C_none = R_none to 1e-6 in every configuration: {'held' if all_a else 'FAILED'}; "
          f"(c) R_mass above R_none in every damaged configuration: {'held' if all_c else 'FAILED'}; (b) waived.",
          "Decision under the waiver: " + ("Spares" if not failed else f"Also hurts ({', '.join(failed)})"),
          "Reported without prediction: the training error and the starved fraction (columns on the right)."]
    text = '\n'.join(L) + '\n'
    print(text)
    with open(OUT, 'x') as f:
        f.write(text)


if __name__ == '__main__':
    main()
