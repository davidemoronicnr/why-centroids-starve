# What in Hartigan's rule does the work: the decomposition of H (block 2)

*23 November 2026, night. Claude Code on the laptop (WSL 2), the authors' GPU class on the laptop GPU (RTX 3050 Ti,
4 GB). Block 2 of the session of 22-23 November (`AT_SCALE_PLAN.md`, section 4c). Script `at_scale/sh_decompose.py`
(settings, arms and decision rules in its docstring), analysis `at_scale/sh_decompose_analyse.py`. Stored outputs:
`results/2026-11-22_sh_decompose/` (`runs.jsonl`, `meta.json`, `analysis.txt`); final centroids in
`centroids/2026-11-22_sh_decompose/` (out of git). The repeat comparison of section 5 is in
`results/2026-11-23_repeatability/analysis.txt` (`at_scale/repeat_compare.py`).*

Status labels as in the other documents. Unless stated otherwise, "measured" means:
- DEEP* 1M: n = 10⁶, k = 16,384, T = 3, the fitted recipe (B = 65,536, α₀ = 0.360899, 48 updates);
- the authors' `QuantizedEmeans` in FP32 on the laptop GPU, driven batch by batch;
- our float32 assignment on the library's shuffles, the starts of S-H;
- medians over the seeds (10, or 5 where marked).

"Test" is the paper's 5,000 test rows; "aux" is the auxiliary 100,000 rows (rows 1,010,000-1,109,999). Every number
below is in `analysis.txt` unless another file is named.

## 0. In short

1. **The specific size is not what removes starvation (DR1).** The rule of h-means' EMA passes, without revival
   (`H_hm_norev`), ends with 0.64 % of the clusters starved, against 28.66 % for nearest-centroid assignment (S-H).
   That is below the registered fifth (5.73 %), so by the rule Kish's m is not what removes starvation.
   - The decayed count as size (`H_cnt_norev`, 5 seeds) also ends with none.
   - The three sizes differ in speed. After update 4, 0.12 % of the clusters are starved under Kish's m and 9.42 %
     under the decayed count. h-means' rule waits for the second epoch by construction: 29.21 % at update 16, then
     15.40 % at update 24 and 0.41 % at update 32.

   **[measured]**
2. **Hartigan's exact rule: more than H with 25 passes, much less with 3 (DR2, DR2b).** Train gain over Lloyd 25:

   | variant | train gain over Lloyd 25 |
   |---|---|
   | H | 0.712 % |
   | Hartigan's k-means, 25 passes | 1.669 % |
   | Hartigan's k-means, 3 passes | 0.167 % |

   - Both registered readings stand. DR2: the noise-free Hartigan rule gets most of H's gain. DR2b: at about equal
     passes it accounts for at most half of it.
   - Together [derived]: Hartigan's rule is a better local search than Lloyd's in any case. At three passes, the
     mini-batch version with Kish's weight gets four times what the exact rule gets.

   **[measured]**
3. **H has to act after the cold start (DR3, 5 seeds).** Arms that use H's weights for the first updates only, then
   nearest-centroid assignment:

   | variant | share of H's train gain over L_rev kept |
   |---|---|
   | H until update 5, no revival | −0.81 (ends 0.26 % above L_rev) |
   | H until update 16 (the first epoch), no revival | 0.70 |
   | H until update 5, then revival | 0.21 |

   After the switch to nearest centroid without revival, starvation comes back. The starved fraction is 0.10 % at
   update 4, 1.42 % at update 16, 3.70 % at update 24 and 4.01 % at the end. So starvation under nearest-centroid
   assignment is not only an event of the cold start. **[measured]** This agrees with the window law of S1b: the
   recipe's window, about 18 rows per centroid, is below the critical window of 55-56 rows. **[derived]**
4. **Two arms end lower than H on fresh rows, though higher in train.** Against L_rev, same starts:

   | variant | train | test | aux | imbalance |
   |---|---|---|---|---|
   | decayed count, no revival (5 seeds) | +0.035 % | −0.123 % | −0.311 % | 1.050 |
   | h-means' rule with revival | −0.236 % | −0.190 % | −0.190 % | 1.162 |
   | H (Kish), no revival | −0.326 % | −0.129 % | −0.120 % | 1.185 |

   - The decayed count has the lowest aux MSE of the twelve arms (0.382911), below Hartigan's 25 passes (0.383132).
   - Paired with H on the same seeds (`results/2026-11-23_block2_pairs/paired.txt`, `at_scale/paired_compare.py`,
     written after the run):
     - the decayed count is 0.195 % below H on the aux rows, in 5 of 5 seeds (range −0.255 to −0.146 %), and 0.354 %
       above it in train;
     - h-means' rule with revival is 0.065 % below H on the aux rows, in 10 of 10 seeds, and 0.089 % above it in
       train.
   - It is the same direction as PISCES (block 3: level with H in train, 0.19 % lower in test).

   **[measured]** The lower test MSE goes with the more balanced codebook. **[conjecture]**
5. **Cost per update** (laptop GPU, same code path). H costs 20 % more than L: 358 ms against 298 ms. The library's
   Triton path runs L in 95 ms. H has no Triton kernel, so there is still no wall-clock claim for H against the
   library. **[measured]**
6. **Repeatability.** Runs with revival are not repeatable bit for bit on the GPU.
   - L_rev in block 2 against the same runs in S-H (same code, same starts): within 0.013 % in train per seed, and up
     to 0.27 % in test.
   - H without revival and Lloyd agree within 0.0013 %.
   - The library's own path (`L_rev_lib`) is +0.013 % from ours in train (range −0.008 to +0.018 %), inside that
     spread.

   **[measured]**

---

## 1. Design and what was seen before the run

- **Settings.** The docstring of `sh_decompose.py` fixed the arms, measurements and decision rules DR1-DR3 on
  22 Nov, afternoon, before the code test. The arms:
  - (a) L_rev and H_norev as in S-H;
  - (b) h-means' rule with and without revival;
  - (c) the decayed count as size;
  - (d) H only until update 5 or 16;
  - (e) Hartigan's exact algorithm and Lloyd 25;
  - the library's Triton path as the timing reference.

  h-means' rule is our reading of its code at commit f7a11428 (size N̂ = N n/B, applied from the second epoch on). It
  runs without h-means' warm start, SSE allocation or exact tail passes.
- **Code test** (seed 99, reduced configuration; `results/2026-11-22_shd_codetest_seed99/`, quoted in the docstring).
  Hartigan25 gained 1.55 % over Lloyd against H's 0.65 %, with 25 passes against 3. Hartigan3 and DR2b were therefore
  added before the registered run, for the comparison at about equal passes. Nothing else was changed.
- **The run.** 95 runs, from 22 Nov 21:28 to 23 Nov 03:32, on the laptop GPU.
  - `meta.json` records git e3e6ff2 with uncommitted changes. They were in files the run does not import: the S3
    results, `sn_negative.py`, `s4_synthetic_window.py` and documents (`git diff --stat e3e6ff2 bf85f7a`).
  - `sh_decompose.py` and `gpu_driver.py` have not changed since faaccb8.
  - No setting was changed after the start.
- **Hartigan's algorithm here** (`gpu_driver.hartigan_full`) moves rows in chunks of 4,096 and updates means and
  counts after each chunk. It is a blocked form of the sequential rule, not the one-row-at-a-time original.

---

## 2. Results

| arm | seeds | starved at the end | revivals | train MSE | test MSE | aux MSE | imbalance | audit r | r_P | ms per update |
|---|---|---|---|---|---|---|---|---|---|---|
| L_rev (e-means, our path) | 10 | 0.01 % | 6,895 | 0.360697 | 0.387785 | 0.384132 | 1.186 | 792 | 270 | 297.8 |
| H_norev (Kish) | 10 | 0.00 % | 0 | 0.359516 | 0.387438 | 0.383726 | 1.185 | 316 | 100 | 358.4 |
| H_hm_norev (h-means' rule) | 10 | 0.64 % | 0 | 0.365129 | 0.389448 | 0.385561 | 1.210 | 1,405 | 558 | 310.6 |
| H_hm_rev | 10 | 0.00 % | 6,405 | 0.359840 | 0.387120 | 0.383377 | 1.162 | 444 | 126 | 315.1 |
| H_cnt_norev (decayed count) | 5 | 0.00 % | 0 | 0.360786 | 0.387164 | **0.382911** | **1.050** | | | 303.5 |
| H_until5_norev | 5 | 4.01 % | 0 | 0.361586 | 0.389396 | 0.385844 | 1.349 | | | 244.8 |
| H_until16_norev | 5 | 0.11 % | 0 | 0.359852 | 0.388007 | 0.384187 | 1.241 | | | 251.1 |
| H_until5_rev | 5 | 0.00 % | 1,401 | 0.360393 | 0.387974 | 0.384461 | 1.239 | | | 243.9 |
| Hartigan25 | 10 | 0.00 % | | **0.356023** | 0.386837 | 0.383132 | 1.158 | 173 | 47 | |
| Hartigan3 | 10 | 0.00 % | | 0.361492 | 0.388975 | 0.385042 | 1.182 | 574 | 177 | |
| lloyd25 | 10 | 0.45 % | | 0.362077 | 0.389473 | 0.385563 | 1.230 | 994 | 468 | |
| L_rev_lib (library's Triton path) | 5 | 0.01 % | 6,872 | 0.360667 | 0.387989 | 0.384024 | 1.186 | | | 94.7 |

Per-seed differences against Lloyd 25 (same starts), median and range, in %:

| arm | train | test | aux |
|---|---|---|---|
| L_rev | −0.388 (−0.396 to −0.347) | −0.419 (−0.532 to −0.049) | −0.372 (−0.420 to −0.327) |
| H_norev | −0.712 (−0.717 to −0.684) | −0.514 (−0.797 to −0.258) | −0.491 (−0.566 to −0.428) |
| H_hm_norev | +0.851 | −0.016 | −0.012 |
| H_hm_rev | −0.621 | −0.589 | −0.570 |
| H_cnt_norev | −0.361 | −0.592 | −0.682 (−0.730 to −0.664) |
| Hartigan25 | −1.669 (−1.694 to −1.655) | −0.701 | −0.641 |
| Hartigan3 | −0.167 (−0.183 to −0.154) | −0.144 | −0.149 |

The time courses of the starved fraction (median, % of k, at updates 1-48) are at the end of `analysis.txt`. The
Kish size at the end has a median of 91 for H_norev (median over the seeds of the field `kish_m_median` in
`runs.jsonl`), against 61 rows per cluster, as in S-H.

---

## 3. The decision rules

- **DR1** (does the specific size matter?). H_hm_norev ends with 0.64 % starved. The registered thresholds are
  5.73 % (a fifth of 28.66 %) and 14.33 % (a half). The verdict is "Kish's m is not what removes starvation".
  **[measured]**
  - The time course qualifies this. Under h-means' rule the first epoch is assigned by nearest centroid, as in
    h-means' code, and starvation follows L's course: 25.42 % at update 4, 29.21 % at update 16. The rule then
    undoes it: 15.40 % at update 24, 0.41 % at update 32, 0.64 % at the end.
  - The decayed count, whose weights are active from update 1, is slower than Kish's m but also complete:
    19.42 % starved at update 2, 9.42 % at update 4, 1.54 % at update 8, 0.12 % at update 12, 0.00 % at the end.
  - The reading [derived]: a join cost discounted for small clusters undoes starvation, whichever size is used. Kish's
    m has done it by update 4 (0.12 %). What is specific to Kish's m is the speed, and the lowest train MSE among the three
    sizes (0.359516 against 0.360786 and 0.365129 without revival).
- **DR2** (does H's gain need the reading of bias under noise?). G(Hartigan25) = 1.669 % > G(H_norev)/2 = 0.356 %. The
  verdict is that the noise-free Hartigan rule gets most of it. **[measured]**
- **DR2b** (the same at about equal passes, added after the code test). G(Hartigan3) = 0.167 % < 0.356 %. The verdict
  is that the noise-free rule accounts for at most half of H's gain. **[measured]**
  - Reading the two together [derived]. Hartigan's rule improves on Lloyd's whatever the noise; the literature knows
    this (Telgarsky and Vattani 2010; Slonim, Aharoni and Crammer 2013; `bibliography/RELATED_WORK.md`). With the
    passes of a three-epoch run, the mini-batch rule with Kish's weight gains 0.712 % against 0.167 % for the exact
    rule.
  - So H's gain at the paper's budget is not simply Hartigan's rule. Whether the remainder is the bias correction of
    the account or some other effect of noise plus weighting, this block does not separate. **[conjecture]**
  - Hartigan3 is not cost-matched: its wall-clock (24.5 s per run) and H's per-update time come from different code.
- **DR3** (when does H act?). Shares of H_norev's train gain over L_rev, seeds 1-5, with ranges:
  - until update 5: −0.81 (−0.86 to −0.75);
  - until update 16: +0.70 (+0.69 to +0.72);
  - until update 5, then revival: +0.21 (+0.21 to +0.26).

  **[measured]** Read with the time course: H repairs the cold start within updates 2-4, but nearest-centroid
  assignment then starves 4 % of the clusters again, mostly between updates 12 and 24. Revival can mop those up, but
  that keeps only a fifth of the gain. Most of the gain (0.70) is earned when H acts through the first epoch.

---

## 4. What this changes

- **The account** (`EXPLAINING_EMEANS.md`). Starvation is not only a cold-start event: under nearest-centroid
  assignment it continues after the cold start has been repaired (DR3). That fits the window law (S1b) better than the
  cold-start story alone. **[measured; the fit is derived]**
- **The outline's open item** "whether H's gain is the bias of the account or simply Hartigan's rule" has its answer.
  At the paper's budget it is not simply Hartigan's rule (DR2b). With eight times the passes, Hartigan's exact rule
  does better than H (DR2).
- **Novelty against h-means** (open risk 5 of the outline).
  - h-means' own rule removes starvation too, without revival or warm start, but only from the second epoch and ending
    0.85 % above Lloyd in train MSE.
  - With revival it ends lower than H on fresh rows (−0.190 % against −0.120 % for H, aux, against L_rev).
  - So the claim "the count that matches the reason (Kish's effective size, not the decayed mass)" must be weakened.
    Kish's count is the fastest and the lowest in train, but not the lowest in test.
- **The case for H** narrows to two points: no revival is needed, and it has the lowest train MSE among the mini-batch
  arms. On fresh rows, the decayed count and PISCES both end lower.

---

## 5. Repeatability (added on 23 Nov after the DGX code test)

The DGX code test (`at_scale/dgx_scale.py`, docstring) ran each arm twice in one process. All agreed to 1e-11 except
L_rev. Block 2 repeats seeds 1-10 of S-H for L_rev, H_norev and lloyd25 with the same code path and starts, so it
measures the same thing on the laptop (`results/2026-11-23_repeatability/analysis.txt`):

| arm | train, largest per-seed difference | test, largest per-seed difference | medians over seeds 1-5, train / test |
|---|---|---|---|
| L_rev | 0.0129 % | 0.2714 % | +0.0044 % / −0.0795 % |
| H_norev | 0.0001 % | 0.0043 % | +0.0000 % / +0.0000 % |
| lloyd25 | 0.0013 % | 0.0089 % | +0.0000 % / +0.0005 % |

- L_rev's revival counts differ by up to 24 between the two runs of a seed. **[measured]**
- The cause [conjecture, consistent with the code]: `gpu_driver.stats` sums in float32 with `index_add_`, whose
  atomic additions come in a varying order. The roundoff then flips some of revival's threshold decisions.
- Consequence for the earlier documents: their L_rev figures carry a spread of about 0.01 % in train and 0.1-0.3 % in
  test per seed from this alone. No comparison in them rests on smaller differences. The closest is block 3's P2,
  which failed by 0.009 points in test (`FINDINGS_baselines_cpu_2026-11-22.md`).

---

## 6. Limits

- One data set and one size (DEEP1M, k = 16,384). S7 at larger k is the DGX's D2.
- Five seeds for arms c and d.
- h-means' rule is our reading of its code, without the rest of h-means. Block 3 ran the full package.
- Hartigan's algorithm is the blocked form of section 1.
- Timing is on a 4 GB laptop GPU and our PyTorch assignment, except L_rev_lib.
