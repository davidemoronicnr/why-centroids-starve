"""Check of 29 Nov 2026, evening: the numbers of the three new paragraphs of paper_git/main.tex (SHA-256 ba6431dc...03bc;
Section 4.7 "Cost-based revival on the further sets" and "The rule of 25 November", Section 4.8 "Cost-based revival on
the tabular data") and of the ten places corrected after the check of the afternoon (results/2026-11-29_text_numbers),
recomputed from the stored runs. Prints; analysis.txt is its output. Run from the repository root."""
import json
import statistics as st

rel = lambda a, b: 100 * (a / b - 1)                                          # noqa: E731
S = range(1, 6)


def jl(p, key=lambda r: (r['variant'], r['seed'])):
    return {key(r): r for r in map(json.loads, open(p))}


def rng(v):
    return f"median {st.median(v):+.6f} (range {min(v):+.6f} to {max(v):+.6f})"


print("== 4.7, cost-based revival on the further sets (printed: 0.021; 11,461 and 6,794; at most three; SPACEV 0.355 "
      "(0.324 to 0.362), 0.490 (0.444 to 0.528); SIFT1M 0.035 (0.016 to 0.066), +0.085 (0.004 to 0.135), HK lower in "
      "every seed; DEEP1M 0.20)")
for d in ('spacev', 'sift1m'):
    R, H = jl(f'results/2026-11-29_cost_revival_{d}/runs.jsonl'), jl(f'results/2026-11-24_second_set_{d}/runs.jsonl')
    tr = [rel(R[('C_cost', s)]['train_mse'], H[('H_norev', s)]['train_mse']) for s in S]
    ho = [rel(R[('C_cost', s)]['test_mse_aux'], H[('H_norev', s)]['test_mse_aux']) for s in S]
    print(f"{d}: control C_none vs stored L_norev, train, largest |diff| "
          f"{max(abs(rel(R[('C_none', s)]['train_mse'], H[('L_norev', s)]['train_mse'])) for s in S):.6f} %; C_none vs "
          f"R_none largest {max(abs(R[('C_none', s)]['train_mse'] / R[('R_none', s)]['train_mse'] - 1) for s in S):.1e}; "
          f"moves median {st.median(R[('C_cost', s)]['revivals'] for s in S)}; starved max "
          f"{max(R[('C_cost', s)]['final']['starved'] for s in S)}")
    print(f"  C_cost vs H_norev train {rng(tr)}; held-out {rng(ho)}; HK lower on held-out in every seed: {all(x > 0 for x in ho)}")
D, HD = jl('results/2026-11-24_cost_revival/runs.jsonl'), jl('results/2026-11-22_sh_decompose/runs.jsonl')
print(f"deep1m: C_cost vs H_norev aux {rng([rel(D[('C_cost', s)]['test_mse_aux'], HD[('H_norev', s)]['test_mse_aux']) for s in S])}")

print("\n== 4.7, the rule of 25 November (printed: same number of moves, errors differ by less than 0.0001 %)")
Hh = jl('results/2026-11-29_cost_revival_head/runs.jsonl', lambda r: (r['dataset'], r['k'], r['variant'], r['seed']))
for d in ('deep1m', 'spacev', 'sift1m'):
    ref = D if d == 'deep1m' else jl(f'results/2026-11-29_cost_revival_{d}/runs.jsonl')
    m = max(abs(rel(Hh[(d, 16384, 'C_cost_head', s)][f], ref[('C_cost', s)][f])) for s in S for f in ('train_mse', 'test_mse_aux'))
    same = all(Hh[(d, 16384, 'C_cost_head', s)]['revivals'] == ref[('C_cost', s)]['revivals'] for s in S)
    print(f"{d}: largest |difference| in train and held-out error {m:.3e} %; same moves in every seed: {same}")

print("\n== 4.8, cost-based revival on the tabular data (printed: cross-path failure 0.15 to 9 %; mass-based raises in "
      "every configuration; Shuttle and KDD: cost lowers by 46 to 79 %, mass raises by 19 to 227 %; Covertype factors "
      "6.7, 12, 16, at least one seed without increase at k = 1,024 and 4,096; 39 to 77 % below HK on Shuttle and KDD; "
      "KDD k = 256 with b14b3d69: 71 in place of 69)")
T = jl('results/2026-11-29_cost_revival_tabular/runs.jsonl', lambda r: (r['dataset'], r['k'], r['variant'], r['seed']))
SN = jl('results/2026-11-23_sn_negative/runs.jsonl', lambda r: (r['dataset'], r['k'], r['arm'], r['seed']))
xp = []
for d, k in sorted({(d, k) for d, k, _, _ in T}):
    g = lambda v, s, f='test_mse_test': T[(d, k, v, s)][f]                    # noqa: E731
    xp.append(max(abs(rel(g('C_none', s, 'train_mse'), SN[(d, k, 'L_norev', s)]['train_mse'])) for s in S))
    cc = [rel(g('C_cost', s), g('C_none', s)) for s in S]
    hh = [rel(Hh[(d, k, 'C_cost_head', s)]['test_mse_test'], Hh[(d, k, 'C_none_head', s)]['test_mse_test']) for s in S]
    print(f"{d:<9} k={k:<5} cross-path {xp[-1]:.4f} %; test, medians: C_cost/C_none {st.median(cc):+.3f} % "
          f"(min {min(cc):+.1f}), factor {st.median(g('C_cost', s) / g('C_none', s) for s in S):.4f}; R_mass/R_none "
          f"{st.median(rel(g('R_mass', s), g('R_none', s)) for s in S):+.3f} %; C_mass/C_none "
          f"{st.median(rel(g('C_mass', s), g('C_none', s)) for s in S):+.3f} %; C_cost/H_norev "
          f"{st.median(rel(g('C_cost', s), SN[(d, k, 'H_norev', s)]['test_mse_test']) for s in S):+.3f} %; "
          f"C_cost_head/C_none_head {st.median(hh):+.3f} %")
print(f"cross-path range over the configurations: {min(xp):.4f} to {max(xp):.4f} %")

print("\n== Ten corrected places")
R3 = {(r['variant'], r['T'], r['seed']): r for r in map(json.loads, open('results/2026-11-22_s3_table/runs.jsonl'))}
own = {v: sorted(s for (vv, T, s) in R3 if vv == v and T == 3) for v in ('wl_rev', 'mb_rev')}
common = sorted(set(own['wl_rev']) & set(own['mb_rev']))
print("C5 seeds at T = 3:", {v: len(s) for v, s in own.items()}, "common", common)
for label, sw, sm in (("own seeds", own['wl_rev'], own['mb_rev']), ("common seeds", common, common)):
    for f in ('train_mse', 'test_mse'):
        w = st.median(rel(R3[('wl_rev', 3, s)][f], R3[('lloyd25', 0, s)][f]) for s in sw)
        m = st.median(rel(R3[('mb_rev', 3, s)][f], R3[('lloyd25', 0, s)][f]) for s in sm)
        print(f"C5 (line 775, 'at three epochs ... at least as much'), {label}: {f} vs lloyd25 wl_rev {w:+.4f} mb_rev {m:+.4f} -> {w <= m}")
    print(f"C5 revivals at T = 3, {label}: wl_rev", st.median(R3[('wl_rev', 3, s)]['revivals']['total'] for s in sw),
          "mb_rev", st.median(R3[('mb_rev', 3, s)]['revivals']['total'] for s in sm))
d3 = [json.loads(l) for p in ('results/2026-11-23_dgx_d3/runs.part1.jsonl', 'results/2026-11-23_dgx_d3/runs.part2.jsonl')
      for l in open(p)]
print("A1 (line 813, 30.9):", 100 * st.median(r['final']['starved'] for r in d3 if r['variant'] == 'L_norev') / 262144)
print("A2 (line 947, 0.20):", st.median(rel(HD[('H_cnt_norev', s)]['test_mse_aux'], HD[('H_norev', s)]['test_mse_aux']) for s in S))
print("A3 (line 1070, 0.55 to 0.90): W_c(32)/32 and W_c(64)/64 from the analysis's 17.71 and 57.28:", 17.71 / 32, 57.28 / 64,
      "(full precision in results/2026-11-29_text_numbers/agents/C)")
s0 = [json.loads(l) for l in open('results/2026-11-21_s0_paper_row/runs.jsonl')]
for arm in ('bf16', 'fp32'):
    R0 = {(r['revival'], r['seed']): r for r in s0 if r['arm'] == arm and 'revival' in r}
    print(f"B2 (lines 553-554, 2.27 bf16, 2.30 single precision): {arm}",
          st.median(rel(R0[(False, s)]['test_mse'], R0[(True, s)]['test_mse']) for s in range(1, 31)))
lc = [r for r in map(json.loads, open('results/2026-11-23_landscape_certificate/runs.jsonl')) if r['version'] == 'lloyd20']
print("C1 (line 1477, at most 0.018): largest d_L", max(100 * r['d_L'] for r in lc))
aux = [100 * (r['end']['test_mse_aux'] / r['start']['test_mse_aux'] - 1) for r in lc]
print("C2 (line 1486, 0.018 to 2.3): smallest and largest decrease", -max(aux), -min(aux), "all negative", all(a < 0 for a in aux))
print("C4 (line 1472, at most 9.4e-7 F): largest first-move barrier of Hartigan 25",
      max(r['curve'][-1]['b_seq'] for r in lc if r['arm'] == 'Hartigan25'))
print("C3 (line 1113, never more than 0.06): largest median HK vs Lloyd, test", max(
    st.median(rel(SN[(d, k, 'H_norev', s)]['test_mse_test'], SN[(d, k, 'lloyd25', s)]['test_mse_test']) for s in S)
    for d, k in {(d, k) for d, k, _, _ in SN}))
print("B1 (line 733): cold-start sweep 10 seeds per point, sweep without cold start 5 per point (counted in the agents' "
      "check of the afternoon); the plotted recipe point 8.65 is the five-seed median")
