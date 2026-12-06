# A landscape certificate at scale: how deep are the minima in which each method ends?

*23-24 November 2026 (Claude Code, Davide's brief of 23 Nov, afternoon). Status labels: derived, measured (scale,
implementation), conjecture. Every number below is traced to a stored file. Settings, predictions and decision rules
were fixed in the docstrings of `probes/probe12_certificate_toy.py`, `probes/probe12b_certificate_toy.py` and
`at_scale/landscape_certificate.py` before each ran.*

## 0. Summary

The question (Davide's brief): how deep, at most, are the minima in which each method ends at k = 16,384?

Registered run: `results/2026-11-23_landscape_certificate/`.
- Scale: DEEP* 1M, k = 16,384, seeds 1-5, seven arms, two versions (70 codebooks).
- Laptop GPU, 23 Nov 16:31 to 24 Nov 05:13. Every assertion passed in all 735 rounds.

1. **The certificate works at scale and is cheap to state** [derived; measured, laptop GPU, our code]. Each method's
   codebook after 20 further Lloyd iterations (C_0) is joined to codebooks lower by d along a path that never rises
   more than b_seq above F(C_0). Medians over the seeds:

   | arm | d / F0 | b_seq / F0 |
   |---|---|---|
   | nearest, no revival | 3.16 % | 9.3e-8 |
   | Lloyd 25 | 0.60 % | 6.2e-7 |
   | e-means (our code) | 0.28 % | 7.7e-6 |
   | weighted rule (H), no revival | 0.16 % | 1.1e-4 |
   | Hartigan 25 | 0.086 % | 7.4e-7 |
   | h-means | 0.11 % | 1.4e-4 |
   | PISCES | 0.064 % | 1.2e-4 |

   For comparison:
   - a median row's deletion term is 1.4e-7 F;
   - plain Lloyd with as many iterations descends at most 0.018 %.
2. **For Hartigan's exact algorithm the bound is a persistence bound** [derived from measured]. Its +20 codebooks are
   strict local minima: one float64 Lloyd step moves no row, and no row is near a tie (checked after the run,
   section 4.4). So the H0 bar of the minimum Hartigan's algorithm ends in has persistence ≤ 9.4e-7 F in every seed.
   Below that level the minimum is joined to codebooks 0.078-0.097 % lower.
3. **The minima are shallow relative to the gaps between methods.**
   - Every certified barrier is ≤ 1.6e-4 F.
   - For Lloyd 25, Hartigan 25 and nearest without revival it is ≤ 9.3e-7 F, the deletion terms of about seven
     median rows.
   - The methods' training errors differ by 0.07 to 3.8 %.
4. **What separates the methods is the depth left below them, not the barrier.**
   - Outcomes as registered:
     - T3 holds: the depths order as the training errors for nearest without revival > Lloyd > e-means > H >
       Hartigan, with PISCES at or below H.
     - PISCES and h-means do not quite fit: PISCES has less depth than Hartigan 25, whose error is lower.
     - The decision rule reads **INFORMATIVE**: lloyd25, e-means and H have pairwise disjoint seed ranges of d at
       θ ≥ 1e-5 on the primary version, and at θ ≥ 1e-4 on the raw one.
   - The same ordering was already in the paper, through the split-merge counts of section 4.3. What is new is the
     barrier, the depth in loss units, and the persistence bound of point 2.
5. **Failed predictions.**
   - T2: the cheapest certified move of H and Hartigan costs only 1.2-1.3 times Lloyd's (predicted ≥ 3).
   - T7: the cheapest move deletes a cluster among the 1 % smallest only in 8 of 35 codebooks, all five of nearest
     without revival among them.
   - Cheap deletions are not starved clusters: endpoints without any starvation have them too.
6. **Test error falls along every chain.** On the auxiliary rows it drops by 0.025 % (PISCES) to 2.3 % (nearest
   without revival), and by 0.45 % for Lloyd 25. Not registered: nearest without revival plus the chain ends 0.42 %
   below e-means' C_0 in training and 0.21 % on the auxiliary rows.

Paper: a proposal of a subsection with one table is in section 6, not inserted into `paper/main.tex`. The certificate
is one-sided: it gives upper bounds on barriers and persistence and lower bounds on depth, and says nothing about how
deep any minimum is at least (section 5).

## 1. The question and what is certified

Davide's remark: the draft paper has lost every link to topology and persistence. The topological results of this
line are on toys (exact H0 barcode of the 1-D k-means loss, escapes against persistence, the delete-insert bound of
probe 5). This step asks whether one of them gives a statement about real embeddings: how deep, at most, are the
minima in which each method ends at k = 16,384?

F(C) is the training MSE of codebook C. [derived]
- L1. Adding a centroid never raises F.
- L2. Moving one centroid c_j along any path, the others fixed, keeps F ≤ F(C \ c_j) = F(C) + δ_j, where δ_j, the
  deletion cost, is the sum over the rows of cluster j of (second-nearest − nearest squared distance), over n.
- L3. If no row of a deleted cluster has another deleted centroid as its second nearest, deleting a set S costs
  exactly Σ_S δ_j.
- L4. On the segment from C to its Lloyd update, F ≤ Q_a ≤ F(C): F ≤ Q_a, and Q_a is a convex quadratic minimised at
  the update.

A round moves a set S of non-adjacent centroids to new positions, then runs Lloyd iterations. It joins its start C_s
to its end inside {F ≤ F(C_s) + Σ_S δ}. Chaining rounds from C_0, let b be the highest level reached above F(C_0), and
d = F(C_0) − F(C_final). Then C_0 and C_final lie in one component of {F ≤ F(C_0) + b}. Every local minimum of that
component with value above F(C_final) therefore has an H0 bar that dies by F(C_0) + b. Its persistence is at most
b + d, and at most b if C_0 is itself a minimum.

Two levels are reported:
- b, the brief's: F(C_s) + Σ δ per round;
- b_seq, added here: the moves of a round made one at a time, each level being the exact loss of the configuration
  without the moving centroid, computed by L3. b_seq ≤ b.

Both are upper bounds on barriers, and d is a lower bound on reachable depth.

## 2. Validation on a toy (rule 7: it tests the certificate, not the embeddings)

**Probe 12** (`probes/probe12_analysis.txt`; 1-D, k = 3, n = 600, 40 data sets; 2.4 min).
- Setting:
  - starts: Lloyd endpoints from five random starts per data set, and every spurious minimum of the exact tree
    (222 cases);
  - the chain of the at-scale script in miniature, with thresholds 1e-3 to 10 times F(C_0) (one row is about
    2e-3 F at n = 600).
- Kill not triggered: in every case C_0 and C_final are connected at F(C_0) + b and at F(C_0) + b_seq, and on the
  spurious minima the exact persistence never exceeds Q1's P_ub.
- **V1 failed** (registered as "the test is too weak"): only 3 of the 40 data sets had a chain that accepted a round
  (9 chains).
  - Cause [derived]: in 1-D with k = 3 only the two outer centroids are non-adjacent, so most spurious minima admit
    no allowed move.
  - Also, a round holds at most one pair, so L3 with |S| ≥ 2 and the gap between b and b_seq were not exercised.
- On the 9 chains, (exact merge level − F(C_0)) / b had a median of 0.118 (max 0.328). On the 5 spurious minima with
  a certified move, exact persistence / P_ub had a median of 0.043 (max 0.328).

**Probe 12b** (`probes/probe12b_analysis.txt`; written after probe 12 and before it ran; 50 min).
- The same code on new data sets, in two parts:
  - part 1: k = 3, n = 600, 400 data sets;
  - part 2: k = 5, n = 60, 60 data sets. With k = 5 two disjoint non-adjacent pairs exist in 1-D, so a round can
    hold two pairs.
- Exact merge levels come from the minimum spanning tree of the graph, checked against probe 12's union-find on 20
  cases per part.
- **Kill not triggered:** 0 violations in 3,113 cases (2,147 + 966). 630 chains accepted at least one round.
- **V1 holds:** 92 data sets have a non-trivial chain (35 + 57).
- **V2 holds**, at its threshold: 5 accepted rounds of two pairs, all in part 2. There b_seq < b (b_seq / b from 0.28
  to 0.48 in those chains), and the start and end were connected at F(C_0) + b_seq in each.
- Looseness [measured, toy]:

  | | part 1 (k = 3) | part 2 (k = 5) |
  |---|---|---|
  | (exact merge level − F(C_0)) / b, median (quartiles) | 0.137 (0.038-0.209), max 0.536, 85 chains | 0.200 (0.039-0.474), max 0.889, 545 chains |
  | exact persistence / P_ub on the spurious minima, median (quartiles) | 0.066 (0.029-0.164), max 0.263, 24 cases | 0.058 (0.019-0.346), max 0.889, 361 cases |

  The bound is valid and loose: the true barriers are typically 5-20 % of the certified ones. Probe 5 found 0.105
  for its best delete-insert bound.
- What the toy does not test:
  - rounds of hundreds of pairs: in 1-D at most two;
  - the float32 assignment of the at-scale code;
  - dimension above 1.

  L3 with many pairs and the rounding are checked at scale by the assertions of section 3, not against an exact tree.

## 3. Set-up at scale

Script `at_scale/landscape_certificate.py`. Settings, the predictions T1-T7 and the decision rule are in its docstring,
committed at adf4f39 before the code test.

- **Codebooks.**
  - Data: DEEP* 1M, n = 10⁶, k = 16,384, seeds 1-5. All arms start from the laptop's starts of S-H, except h-means,
    whose own warm start replaces the start.
  - lloyd25, L_rev (e-means in our code path), H_norev (the weighted rule) and Hartigan25 come from
    `centroids/2026-11-22_sh_decompose/`.
  - L_norev (nearest centroid, no revival) comes from `centroids/2026-11-23_dgx_d1/`: trained on the A100 from the
    laptop's starts.
  - PISCES and h-means come from `centroids/2026-11-22_baselines_cpu/`.
  - No arm was missing; nothing was retrained.
  - Each codebook is loaded and its train MSE checked against the stored one.
- **Versions.** Two of each codebook:
  - raw;
  - lloyd20, 20 iterations of `gpu_driver.lloyd`, as the "+20" of the earlier steps. This is the primary version: it
    is close to a Lloyd fixed point, so the persistence statement applies to C_0 itself.
- **Exact assignment.**
  - float32 top-4 candidates, then float64 squared distances by direct difference, re-ranked;
  - δ_j from it;
  - the split gains and children as in the audit (`gpu_driver.audit`).
- **Q1.** The cheapest certified move, giving P_ub.
- **Q2.** The chain:
  - thresholds θ = 1e-7 to 1e-3 times F(C_0), at most five rounds each;
  - pairs accepted while split gain > δ;
  - the audit's blocking plus two conditions that make L3 hold;
  - two Lloyd iterations on the exact assignment per round.
- **Assertions in every round**, within 1e-9 F(C_0) (a failure stops the run):
  - L3;
  - L1-L2;
  - the incremental loss equals the exact loss;
  - b_seq ≤ b;
  - L4: each Lloyd iteration, and the midpoint of the first.
- **Control.** d_L, the decrease under plain Lloyd with as many iterations as the chain ran.
- **Machine.** The laptop GPU (RTX 3050 Ti, 4 GB). Davide's answer: no A100 for this step.

**Code tests** (reduced configuration, n = 250,000, k = 4,096, seed 99; stored codebooks; Hartigan25 has none at
that size).
- Code test 1 (`results/2026-11-23_lcert_codetest_seed99/`): 12 codebooks, every assertion passed, 7.6 min.
- Then one change: the sequential levels were computed for all the moves of a round at once. At the paper's scale
  the per-move loop cost 28.6 ms per move.
- Code test 2 (`results/2026-11-23_lcert_codetest2_seed99/`): the same pairs in every round, sequential levels equal
  to 7e-12 F.
- Resolution on the code test's first codebook:
  - exact2 is repeatable bit for bit;
  - it agrees with a full float64 assignment on every row (0 rows differ, ΔF = 0, max |Δδ_j| = 1e-19 F);
  - the float32 nearest centroid agrees too (ΔF = −1.4e-16 F);
  - one Lloyd step repeated on the GPU differs by 1.9e-13 F (float32 sums);
  - a median row's deletion term is 5.9e-7 F.
- Timing at the paper's scale (`results/2026-11-23_lcert_codetest2_seed99/time_paper_scale.txt`):
  - exact assignment 3.7 s;
  - split gains 17.6 s;
  - one Lloyd iteration 2.8 s;
  - estimate about 11 min per codebook and 13 h for all 70.
  - Measured in the registered run: 10.8 min per codebook on average, 12.6 h in all.
    - At 19:00, after 10 codebooks at 14.5 min each, I revised the end to about 09:30.
    - That revision was wrong: the later arms needed fewer rounds.
- No setting, prediction or decision rule changed after the code tests.
  - One prediction was already in doubt: on the code test, Q1's deleted cluster was among the 1 % smallest only for
    L_norev (T7).
  - The code-test numbers are not evidence: one seed, reduced size.

## 4. Results of the registered run

Sources:
- `results/2026-11-23_landscape_certificate/`:
  - `runs.jsonl`, one record per codebook;
  - `analysis.txt`, from `at_scale/landscape_certificate_analyse.py`: the outcomes as registered and the descriptive
    tables, two of which were added mid-run (commit 4a5f16f);
  - `paired.txt`, from `at_scale/landscape_certificate_paired.py`, written after the run, descriptive;
  - `figure_lloyd20.png`.
- `results/2026-11-24_lcert_fixed_point/`, the check of section 4.4.

All numbers are measured, laptop GPU, our code, DEEP* 1M, k = 16,384, seeds 1-5. "Median (range)" is over the five
seeds. Barriers and depths are divided by F0 = F(C_0).

### 4.1 Validity and resolution

- **Run.** 70 codebooks, 735 rounds, 73,477 moves; the largest round held 4,705 pairs (nearest without revival).
  - The run ended with status 0. A failed assertion would have stopped it.
  - So in every round these held within 1e-9 F0: L3, L1-L2, the incremental loss equal to the exact one, b_seq ≤ b,
    and L4 (each Lloyd iteration and the midpoint of the first).
  - No round was undone. Q1 found a certified move at the first try in every codebook.
- **Resolution** (`resolution.json`: lloyd25, seed 1, lloyd20):
  - exact2 is repeatable bit for bit;
  - it agrees with a full float64 assignment on every row (ΔF = 0, max |Δδ_j| = 1.9e-20 F);
  - a float32 assignment differs by 3.1e-16 F;
  - one GPU Lloyd step repeated differs by 9.0e-14 F;
  - a median row's deletion term is 1.36e-7 F.

  The resolution is therefore about seven orders of magnitude below the smallest barrier reported (6.5e-8). **T6
  holds.**
- **Fingerprints.** Every loaded codebook reproduces its stored train MSE (max |rel| 1.7e-15).
  - The +20 codebooks reproduce the stored +20 values within 6.5e-9, except nearest without revival: 2.5e-6. Its
    stored +20 was computed on the A100 (`paired.txt`, item 5).

### 4.2 Q1: the cheapest certified move

| arm (lloyd20) | P_ub / F0 | deleted cluster, rows | its size quantile |
|---|---|---|---|
| nearest, no revival | 9.3e-8 (6.5e-8 to 2.2e-7) | 1 (1 to 1) | 0.0000 |
| Lloyd 25 | 6.2e-7 (4.9e-7 to 7.7e-7) | 29 (18 to 45) | 0.10 (0.03 to 0.30) |
| e-means (our code) | 4.7e-7 (3.0e-7 to 5.3e-7) | 22 (11 to 28) | 0.027 (0.002 to 0.062) |
| H, no revival | 8.0e-7 (6.8e-7 to 9.7e-7) | 52 (49 to 58) | 0.43 (0.37 to 0.54) |
| Hartigan 25 | 7.4e-7 (7.3e-7 to 9.3e-7) | 55 (37 to 86) | 0.47 (0.10 to 0.87) |
| PISCES | 1.3e-6 (1.1e-6 to 1.7e-6) | 77 (57 to 123) | 0.78 (0.51 to 0.97) |
| h-means | 3.7e-6 (3.0e-6 to 4.6e-6) | 23 (14 to 85) | 0.012 (0.0002 to 0.85) |

- **T1 holds:** P_ub < 1e-5 F0 for Lloyd 25 and nearest without revival in every seed (max 7.7e-7).
- **T2 fails:** the median P_ub of H is 1.30 times Lloyd's, and Hartigan 25's 1.20 times (predicted ≥ 3).
- **T7 fails:** the deleted cluster is among the 1 % smallest in 8 of 35 codebooks. Those are:
  - all five of nearest without revival (single-row clusters);
  - e-means seed 1;
  - h-means seeds 4 and 5.

What the two failures say [measured]. The cheapest deletion is a cluster whose rows have a close second-nearest
centroid, not a small one.
- Clusters of median size or above are as cheap to delete in the endpoints of H and Hartigan's algorithm as small ones
  are in Lloyd's.
- So cheap moves exist whether or not the method starves clusters. Only the endpoint of nearest without revival has
  cheaper ones: its single-row centroids.

### 4.3 Q2: the curve per arm

Figure: `results/2026-11-23_landscape_certificate/figure_lloyd20.png`.
- Left panel: depth d after each threshold.
- Right panel: barrier b_seq after each threshold.
- Medians, with bars from the smallest to the largest seed.

The full tables (d, b_seq and b after each θ, both versions) are in `analysis.txt`. The curve is flat above
θ = 1e-5 in every arm: at 1e-4 and 1e-3 the chain finds few pairs or none.

Primary version (lloyd20), medians (range):

| arm | d at b_seq ≤ 1e-6 F0 | final d | final b_seq | brief's b | d_L (plain Lloyd) | pairs moved | rounds |
|---|---|---|---|---|---|---|---|
| nearest, no revival | 3.16 % (3.10-3.20) | 3.16 % (3.10-3.20) | 9.3e-8 (6.5e-8 to 2.2e-7) | 6.4e-3 | 0.016 % | 5,022 | 13 |
| Lloyd 25 | 0.60 % (0.58-0.63) | 0.60 % (0.58-0.63) | 6.2e-7 (4.9e-7 to 7.7e-7) | 2.6e-3 | 0.0044 % | 951 | 14 |
| e-means (our code) | 0.030 % (0.020-0.28) | 0.28 % (0.25-0.28) | 7.7e-6 (3.0e-7 to 7.5e-5) | 1.5e-3 | 0.0032 % | 515 | 13 |
| H, no revival | 0.0046 % (0.0023-0.012) | 0.16 % (0.15-0.16) | 1.1e-4 (8.3e-5 to 1.3e-4) | 1.1e-3 | 0.0015 % | 275 | 10 |
| Hartigan 25 | 0.086 % (0.078-0.097) | 0.086 % (0.078-0.097) | 7.4e-7 (7.3e-7 to 9.3e-7) | 4.6e-4 | 0 | 161 | 11 |
| PISCES | 0 | 0.064 % (0.061-0.073) | 1.2e-4 (1.1e-4 to 1.3e-4) | 5.5e-4 | 0.0009 % | 137 | 8 |
| h-means | 0 | 0.11 % (0.10-0.12) | 1.4e-4 (1.3e-4 to 1.6e-4) | 1.1e-3 | 0.0007 % | 222 | 4 |

The column "d at b_seq ≤ 1e-6" comes from `paired.txt`, item 6: d at the largest θ whose b_seq is still below
1e-6 F0.

Reading [measured].
- **Two groups at a barrier of 1e-6 F0, about seven median rows' deletion terms.**
  - Nearest without revival, Lloyd 25 and Hartigan 25 reach their whole depth below that barrier.
  - So does e-means in two seeds (b_seq 3.0e-7 and 4.7e-7).
  - H, PISCES and h-means reach little or nothing below it.
  - Their barrier jumps to about 1e-4 at θ = 1e-5. That round moves dozens to hundreds of pairs, one at a time,
    before any Lloyd step. Each insertion with the split cluster's centroid left in place recovers less than its
    deletion cost, so the sequential level climbs until the Lloyd steps collect the split gains.
  - This barrier belongs to the chain as built. A chain with smaller rounds might certify a lower one (not tested).
- **The brief's b is 10² to 10⁴ times looser than b_seq.** b sums the deletion costs of a whole round, up to
  6.4e-3 F0 for nearest without revival. Every statement below uses b_seq, which is also a valid level (section 1)
  and was asserted ≤ b in every round.
- **d is not Lloyd's continued descent.**
  - The control d_L is 0.0007-0.016 % against d of 0.064-3.16 %.
  - T5 holds: for nearest without revival (d − d_L) / d = 0.995.
- **T4 holds:** nearest without revival reaches 3.16 % (min 3.10 %), predicted ≥ 1.5 %.
- **b_seq < d in every codebook.** b_seq / d is at most 0.22 (PISCES). For Lloyd 25 it is 1e-4, for nearest without
  revival 3e-6 (`paired.txt`, item 1).

Raw version (no extra Lloyd iterations).
- Its codebooks are further from Lloyd fixed points: d_L is 0.35 % for e-means, 0.37 % for PISCES, 0.57 % for nearest
  without revival.
- d − d_L is nearly the depth of the primary version: 3.11, 0.60, 0.27, 0.16, 0.086, 0.071 and 0.11 % in the order of
  the table above.
- b_seq stays at the first move (≤ 9.5e-7) for every arm except PISCES and h-means. At the raw starts the Lloyd
  steps of the first rounds already lower F, so later climbs stay below F(C_0).

### 4.4 Are the starts local minima? (check after the run)

Prompted by d_L = 0 for Hartigan 25. Script `at_scale/landscape_certificate_fixed_point.py`, settings and prediction in
its docstring, committed before the run (19dcb5d).
- Outputs: `results/2026-11-24_lcert_fixed_point/` (`runs.jsonl`; `summary.txt`, from `summary_command.py` stored
  next to it).
- `meta.json` marks the tree dirty: `at_scale/landscape_certificate_paired.py` was not yet committed. That script
  plays no part in the check.

For each +20 codebook C:
- M is the float64 Lloyd update of C;
- the check counts the rows whose nearest centroid changes at M rounded to float32 (M32), and the smallest gap
  between nearest and second-nearest squared distance at M32.

| arm | rows changed | (F(M32) − F) / F | smallest gap at M32 | rows with gap < 1e-6 |
|---|---|---|---|---|
| Hartigan 25 | 0 in every seed | −3.0e-14 to −2.9e-14 | 5.1e-6 to 3.3e-5 | 0 |
| all other arms | 50 to 674 | −2.4e-5 to −1.1e-6 | 2.4e-8 to 1.9e-6 | 0 to 5 |

- The prediction holds for every arm.
- Rounding M to float32 moves no coordinate by more than 1.5e-8. That shifts a squared-distance gap by well under
  1e-6, below Hartigan's smallest gap of 5.1e-6.
- Hence [derived], for Hartigan 25:
  - M has the same assignment as C, with no tie, and is the minimiser of that assignment's quadratic: a strict local
    minimum of F (no cluster is empty);
  - the segment from C_0 to M descends (L4);
  - its H0 bar dies by F(C_0) + b_seq;
  - its persistence is at most b_seq + (F(C_0) − F(M)) ≤ 9.34e-7 + 3e-14, that is ≤ 9.4e-7 F, in every seed.
- For the other arms C_0 is not a minimum.
  - The minimum m below C_0 has persistence at most b_seq + (F(C_0) − F(m)).
  - F(C_0) − F(m) is at least the one-step drop (1.1e-6 to 2.4e-5) and at least d_L. It is not bounded above here.

### 4.5 Training and test error at the end of the chains

From `analysis.txt` (lloyd20, change from C_0 to the chain's end, %):

| arm | train | paper's test rows | auxiliary rows |
|---|---|---|---|
| nearest, no revival | −3.16 | −2.30 | −2.30 |
| Lloyd 25 | −0.60 | −0.55 | −0.45 |
| e-means (our code) | −0.28 | −0.17 | −0.16 |
| H, no revival | −0.16 | −0.16 | −0.12 |
| Hartigan 25 | −0.086 | −0.11 | −0.077 |
| PISCES | −0.064 | −0.022 | −0.025 |
| h-means | −0.11 | −0.11 | −0.11 |

Paired by seed (`paired.txt`, items 3-4; descriptive, not registered):
- Lloyd 25's chain closes 89 % (83-92 %) of the gap to e-means' C_0. It ends 0.35 % above e-means' chain end.
- e-means' chain goes past H's C_0, by 1.57 times the gap between them.
- Nearest without revival plus its chain ends:
  - below e-means' C_0 by 0.42 % in training and 0.21 % on the auxiliary rows;
  - below e-means' chain end by 0.15 % and 0.05 %;
  - level with PISCES' chain end in training (−0.025 %), but above it on the auxiliary rows (+0.08 %).

  Relocating the single-row centroids of nearest-centroid e-means after training, to split children chosen by split
  gain, ends lower than revival during training followed by the same chain. This is one configuration, with the
  chain's extra Lloyd iterations, and no claim of a method.

### 4.6 Outcomes as registered

| | primary (lloyd20) | raw |
|---|---|---|
| T1 P_ub < 1e-5 F0, Lloyd 25 and nearest without revival | holds (max 7.7e-7) | holds (max 7.6e-7) |
| T2 median P_ub of H and Hartigan 25 ≥ 3 × Lloyd's | **fails** (1.30, 1.20) | **fails** (1.26, 1.19) |
| T3 d: nearest w/o revival > Lloyd > e-means > H > Hartigan; PISCES ≤ H | holds | order holds; PISCES ≤ H **fails** (PISCES raw is far from a Lloyd fixed point) |
| T4 nearest without revival d ≥ 1.5 % | holds (3.16 %) | holds (3.65 %) |
| T5 nearest without revival d − d_L ≥ d / 2 | holds (0.995) | holds (0.846) |
| T6 exact2 = full float64 to 1e-12 | holds (ΔF = 0, Δδ ≤ 1.9e-20) | (same check) |
| T7 Q1 deletes a 1 %-smallest cluster | **fails** (8 of 35) | **fails** (11 of 35) |
| Decision rule | **INFORMATIVE** | **INFORMATIVE** |

Separations behind the decision rule:
- primary: all three pairs from θ = 1e-5 on, and e-means / H already at 1e-6;
- raw: lloyd25 / H and e-means / H from 1e-5, and all three pairs from 1e-4.

KILL needed a failure of the toy, and the toy did not fail (section 2).

## 5. What is shown and what is not

Shown [derived from the lemmas; measured at the paper's scale, laptop GPU, our code, DEEP* 1M, k = 16,384, five
seeds]:
- **A path for every codebook.** Each of the 35 endpoints (+20) and 35 raw codebooks is joined to a codebook lower by
  d through codebooks never above F(C_0) + b_seq. The path is explicit and its levels are computed exactly in float64.
  So every local minimum in the component of C_0 in {F ≤ F(C_0) + b_seq}, with value above the chain's end, has an H0
  bar of persistence at most F(C_0) + b_seq minus its value.
- **A persistence bound for Hartigan's minima.** Hartigan's exact algorithm (25 passes) ends in a strict local minimum
  whose bar is shorter than 9.4e-7 F, in all five seeds.
- **Shallow minima.**
  - The barriers (≤ 1.6e-4 F; ≤ 9.3e-7 F for three arms) are one to four orders of magnitude below the differences
    in training error between the methods (0.07 to 3.8 %).
  - In the sense of the merge tree, none of the endpoints sits at the bottom of a deep well. Each is joined at low
    level to much lower codebooks, which the method did not reach.
- **The ordering.** The certified depth below each endpoint orders as the errors of the five arms of T3. PISCES is
  the exception: less depth than Hartigan 25, at a higher error. At a fixed barrier of
  1e-6 F it splits them in two groups: nearest without revival, Lloyd and Hartigan on one side; H, PISCES, h-means and
  e-means in three of five seeds on the other.

Not shown:
- **Lower bounds.** The certificate is one-sided: upper bounds on barriers and persistence, lower bounds on depth.
  - It cannot show that any minimum is deep, nor that one method ends in deeper minima than another.
  - T2 was the attempt to see such a difference through P_ub, and it failed.
  - On the toy the true barriers were a median 5-20 % of the certified ones (section 2). The real barriers may be
    much lower still.
- **That the barrier is a property of the landscape.** The jump of b_seq to 1e-4 for H, PISCES and h-means comes
  from rounds of many moves made before any Lloyd step (section 4.3). A different chain might certify less.
- **Persistence for the other arms.** Their starts are not local minima. The bound includes F(C_0) − F(m), which is
  only bounded below here.
- **Which paths the methods take.** Nothing here shows that e-means or H descend along such paths. That revival is a
  stream of cheap delete-insert moves (the reading of paper section 4.3) is still a conjecture.
  - The chain does make that reading quantitative: from Lloyd's endpoint, delete-insert moves of 4.5 median rows'
    cost lead 0.60 % lower.
  - But the cheapest deletions are not starved clusters (T7), whereas revival moves starved ones.
- **Anything global.** Nothing about the global minimum, the number of minima, or the merge tree away from these
  endpoints.
- **Scope.**
  - One data set (DEEP*, 96 dimensions), one k, n = 10⁶, training loss.
  - The test errors are reported but are not part of the certificate.
  - The toy (1-D) validated the logic of the certificate, not anything about embeddings (rule 7).

Is the answer to Davide's question informative or trivial? By the rule registered before the run it is informative.
My reading:
- The informative parts are the Hartigan persistence bound and the barrier against depth.
- The ordering of the methods by depth repeats what the split-merge counts of paper section 4.3 already show
  (468 / 268 / 100 for Lloyd / e-means / H).
- A paper section built on it should lead with the barrier, not the ordering.

## 6. Proposal for the paper (not inserted; `paper/main.tex` is untouched)

Section it would become: a new subsection after section 4.6 ("Other methods at the same setting", `sec:others`),
**"How deep the minima are"**, label `sec:depth`.
- It uses every method of Table `tab:others`, so it cannot sit with section 4.3.
- Section 4.3's sentence "Why the pair gains is not established here" could point to it.
- The Discussion's "What it does not explain" would keep its first item, since the paths are not shown to be the
  methods' paths.

Text (146 words):

> Deleting centroid $j$ raises the loss $F$ by its deletion cost $\delta_j$; moving $c_j$ anywhere therefore keeps
> $F \le F(C)+\delta_j$, and a Lloyd step never raises $F$. Moving cheap centroids one at a time to split children of
> clusters whose split gain exceeds that cost, with two Lloyd steps per round, joins a codebook $C_0$ to one lower by
> $d$ along a path never above $F(C_0)+b$. Every local minimum joined to $C_0$ below that level and above the end has
> a persistence (length of its H$_0$ bar) of at most $F(C_0)+b$ minus its value. Table~\ref{tab:depth} applies this to
> each method's codebook after 20 Lloyd iterations. All are joined to codebooks 0.06--3.2\,\% lower through barriers
> below $1.6\times10^{-4}F$; plain Lloyd gains at most 0.02\,\%. Hartigan's endpoints are strict local minima, with
> bars shorter than $10^{-6}F$. The minima are shallow; the methods differ in how much lies below them.

Table (all numbers from `results/2026-11-23_landscape_certificate/analysis.txt`, version lloyd20, except the barrier
maxima, which are in `paired.txt`, item 2):

```latex
\begin{table}[t]
\centering\small
\caption{DEEP1M, $k = 16{,}384$, five seeds; each method's codebook after 20 further Lloyd iterations. Barrier: the
highest loss on the certified path above the start, over $F$, median (largest). Depth: how far below the start the
path ends. Lloyd: plain Lloyd with as many iterations. Aux.: change of the error on the 100{,}000 auxiliary rows at
the end of the path. Medians (range), \%.}
\label{tab:depth}
\begin{tabular}{@{}lrrrr@{}}
\toprule
method & barrier & depth & Lloyd & aux.\\
\midrule
Lloyd, 25 iterations & $6.2\cdot10^{-7}$ ($7.7\cdot10^{-7}$) & 0.60 (0.58--0.63) & 0.004 & $-0.45$\\
\NC{}, no revival & $9.3\cdot10^{-8}$ ($2.2\cdot10^{-7}$) & 3.16 (3.10--3.20) & 0.016 & $-2.30$\\
\NC{} (e-means) & $7.7\cdot10^{-6}$ ($7.5\cdot10^{-5}$) & 0.28 (0.25--0.28) & 0.003 & $-0.16$\\
\HK{}, no revival & $1.1\cdot10^{-4}$ ($1.3\cdot10^{-4}$) & 0.16 (0.15--0.16) & 0.002 & $-0.12$\\
Hartigan, 25 passes & $7.4\cdot10^{-7}$ ($9.3\cdot10^{-7}$) & 0.086 (0.078--0.097) & 0 & $-0.077$\\
PISCES & $1.2\cdot10^{-4}$ ($1.3\cdot10^{-4}$) & 0.064 (0.061--0.073) & 0.001 & $-0.025$\\
h-means & $1.4\cdot10^{-4}$ ($1.6\cdot10^{-4}$) & 0.11 (0.10--0.12) & 0.001 & $-0.11$\\
\bottomrule
\end{tabular}
\end{table}
```

Notes for whoever inserts it:
- "barrier" is b_seq, not the brief's b.
- The Hartigan sentence rests on section 4.4: a check after the run, not a registered outcome.
- PISCES and h-means are the public CPU implementations of Table `tab:others`. The other rows are our GPU code path.
- If the barrier column is judged too construction-dependent (section 5), the fallback is two sentences in
  section 4.3 instead:

  > From the endpoint of Lloyd's algorithm, a path of delete-and-insert moves that never rises more than
  > $7.7\cdot10^{-7}F$ above it reaches codebooks 0.6\,\% lower; from e-means' endpoint, 0.28\,\% lower. The minima
  > at which the methods stop are shallow; what separates them is how much lies below.

## 7. Settings changed, failures, and what was added after the run

- No setting, prediction or decision rule changed after either code test or during the registered run.
- Failed as registered: T2 (both versions); T7 (both versions); the PISCES clause of T3 on the raw version.
- Probe 12's V1 failed on the toy (section 2). Probe 12b was then written and run before the run at scale.
- Added during the run, descriptive only:
  - two tables of the analysis script (commit 4a5f16f, 19:00, with 10 of 70 codebooks done);
  - the figure script (3c9ddb7).
- Added after the run, not registered outcomes:
  - the paired comparisons (`at_scale/landscape_certificate_paired.py`);
  - the fixed-point check (`at_scale/landscape_certificate_fixed_point.py`, prediction in its docstring before it
    ran).
- Mistakes of time:
  - My estimate at 19:00 of the run's end (09:30) was wrong; it ended at 05:13 (section 3).
  - The docstrings of the two scripts written after the run first gave wrong times of writing (05:30 and 05:45 for
    about 05:16 and 05:17). They were corrected, and the fixed-point docstring says so.
- The laptop went into standby during the fixed-point check, from about 05:19 to 08:06.
  - Both keep-awake guards released their requests at 05:18: the registered run had ended at 05:13, and the check
    (started 05:18:47) does not match their pattern.
  - Within a minute the laptop went into standby, during the check's data loading. The second guard's last line is
    stamped 08:06, on resume, and the check ran after that. Its results do not depend on time, and its per-codebook
    times (6.6-26 s) show no gap.
  - My mistake: the check should have had its own guard.
