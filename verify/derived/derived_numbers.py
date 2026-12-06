"""Ratios quoted in main.tex that are not printed as such in a stored analysis file.

Each input below is a median copied from the stored output named beside it (results/ of the
emeans_fm_tda folder). The script only divides them; it reads no data. Run: python derived_numbers.py
Written 23 Nov 2026 (chat); the block on Section 5 and on Table 3 added on 24 Nov 2026.
Table numbers are those of the third draft (24 Nov 2026, evening): Table 6 was Table 5, and Table 4
before that. The per-seed statistics of Sections 4.5 and 4.7 are in derived_pairs.py, which reads the
stored runs.
'Ratio of medians' is not a paired per-seed statistic: main.tex says so wherever one of these
numbers is used.
"""
def rel(a, b):
    return 100.0 * (a - b) / b

print("Table 6 (methods at the paper's setting), ratio of medians against Lloyd, %: train / test 5k / aux 100k")
# results/2026-11-22_baselines_cpu/analysis.txt (seeds 1-5, CPU)
faiss = (0.362093, 0.389476, 0.385563)
rows = {
    "e-means (CPU, seeds 1-5)": (0.360684, 0.387553, 0.384065),
    "PISCES (seeds 1-5)":       (0.359547, 0.386653, 0.382991),
    "h-means (seeds 1-5)":      (0.358964, 0.387808, 0.383862),
}
for name, v in rows.items():
    print(f"  {name:28s}", "  ".join(f"{rel(x, y):+.3f}" for x, y in zip(v, faiss)))
# results/2026-11-22_sh_decompose/analysis.txt (GPU; seeds 1-10, or 1-5 for the decayed count)
lloyd = (0.362077, 0.389473, 0.385563)
rows = {
    "e-means (GPU path, 10 seeds)":    (0.360697, 0.387785, 0.384132),
    "HK, no revival (10 seeds)":       (0.359516, 0.387438, 0.383726),
    "decayed count, no revival (5)":   (0.360786, 0.387164, 0.382911),
    "h-means' size + revival (10)":    (0.359840, 0.387120, 0.383377),
    "Hartigan exact, 25 passes (10)":  (0.356023, 0.386837, 0.383132),
    "Hartigan exact, 3 passes (10)":   (0.361492, 0.388975, 0.385042),
}
for name, v in rows.items():
    print(f"  {name:28s}", "  ".join(f"{rel(x, y):+.3f}" for x, y in zip(v, lloyd)))

print("  PISCES, test rows, to four decimals: %+.4f (so -0.72 in Table 6; the second draft had -0.73, rounded twice)"
      % rel(0.386653, 0.389476))
print("\nPISCES against HK on the auxiliary rows, ratio of medians (5 against 10 seeds): %+.3f %%" % rel(0.382991, 0.383726))

print("\nk = 65,536 on the A100 (results/2026-11-23_dgx_d2/analysis.txt), ratio of medians against Lloyd, %: train / test 5k / aux")
l2 = (0.326201, 0.351035, 0.347752)
for name, v in {"e-means": (0.324904, 0.349258, 0.346331), "NC, no revival": (0.334761, 0.357046, 0.354185),
                "HK, no revival": (0.323724, 0.348780, 0.345975)}.items():
    print(f"  {name:28s}", "  ".join(f"{rel(x, y):+.3f}" for x, y in zip(v, l2)))

print("\nNo cold start, no revival (results/2026-11-22_s1b_cold_start/analysis.txt, warm_lloyd) against Lloyd 25 "
      "(results/2026-11-22_sh_paper/analysis.txt), ratio of medians: train %+.3f %%, test %+.3f %%"
      % (rel(0.362998, 0.362077), rel(0.390359, 0.389472)))

print("\nCritical window on DEEP against D: 54.7 and 56.3 rows; D = 31.2 (plug-in, clusters of 200+ rows, k = 16,384) "
      "to 43.6 (U-statistic, clusters of 20+ rows): ratios %.2f to %.2f" % (54.7 / 43.6, 56.3 / 31.2))
print("Window per centroid of the recipe at its peak step: (2 - a) B / (a k) with a = 0.360899, B = 65,536, k = 16,384: %.1f"
      % ((2 - 0.360899) * 65536 / (0.360899 * 16384)))
print("Derived band for the instability of an even split, in units of D: 1/pi = %.2f to pi/2 = %.2f" % (1 / 3.141592653589793, 3.141592653589793 / 2))
print("Share of the final starvation already present after update 1: 33,174 / 46,892 = %.1f %%" % (100 * 33174 / 46892))
print("Cost per update, HK against NC on the same path: laptop %.0f %%, A100 %.0f %%" % (rel(358.4, 297.8), rel(38.1, 31.6)))

# ---------------------------------------------------------------------------------------------
# Added 24 Nov 2026: Section 5 (how deep are the minima) and Section 4.4 (scale).
print("\nSection 5, from results/2026-11-23_landscape_certificate/ (analysis.txt, paired.txt, resolution.json), version lloyd20")
k = 16384
row = 1.3571892837209697e-07      # resolution.json, one_row_delta_median_over_F
print("  mean error of one cluster, F/k: %.2e F, that is %.0f in units of 1e-7 F; term of one median row: %.2e F, that is %.1f"
      % (1 / k, 1e7 / k, row, row * 1e7))
print("  largest barrier over all methods and seeds (h-means, paired.txt): 1.567e-04 F = %.1f F/k" % (1.567e-4 * k))
print("  largest barrier of Lloyd, NC without revival and Hartigan (Hartigan, 9.343e-07 F): %.1f median rows, %.1f %% of F/k"
      % (9.343e-7 / row, 100 * 9.343e-7 * k))
print("  barrier of Lloyd's codebook, median 6.17e-07 F: %.1f median rows; of NC without revival, largest 2.235e-07 F: %.1f median rows"
      % (6.17e-7 / row, 2.235e-7 / row))
print("  depth below Hartigan's minima, 0.0780 to 0.0971 %% of F: %.0f to %.0f F/k" % (0.000780 * k, 0.000971 * k))
print("  smallest ratio depth / barrier over the 35 codebooks (PISCES, b_seq / d = 0.217): %.1f" % (1 / 0.217))
print("  cheapest certified move against Lloyd's (medians 8.02e-07, 7.43e-07 against 6.17e-07): HK %.2f, Hartigan %.2f"
      % (8.02e-7 / 6.17e-7, 7.43e-7 / 6.17e-7))
F0 = {"NC, no revival": 0.369559, "Lloyd 25": 0.361903, "e-means": 0.359430, "HK, no revival": 0.358787,
      "Hartigan 25": 0.356027, "PISCES": 0.358213, "h-means": 0.358458}      # medians of F(C_0), analysis.txt
names = list(F0)
gaps = sorted((100 * abs(F0[a] - F0[b]) / min(F0[a], F0[b]), a, b) for i, a in enumerate(names) for b in names[i + 1:])
print("  training errors of the seven codebooks (medians): smallest gap %.2f %% (%s, %s), largest %.2f %% (%s, %s)"
      % (gaps[0][0], gaps[0][1], gaps[0][2], gaps[-1][0], gaps[-1][1], gaps[-1][2]))
print("  Hartigan's persistence bound: largest barrier 9.343e-07 F plus F(C_0) - F(M) <= 3.0e-14 F (results/2026-11-24_lcert_fixed_point/summary.txt)")

print("\nSection 4.4, k = 262,144 (results/2026-11-23_dgx_d3/runs.part*.jsonl): starved clusters under HK without revival 0, 2, 3 of 262,144;")
print("  under NC without revival 81,102 to 81,200: %.2f to %.2f %% of k; clusters revived at the first check with at most one row"
      % (100 * 81102 / 262144, 100 * 81200 / 262144))
print("  in the first batch (field revivals.first_check_nj_le1, seeds 1-3): 0.890, 0.891, 0.892")
