# The 2 × 2 table (S3) and the Hartigan control at the paper's setting (S-H)

*22 November 2026, Claude Code on the laptop (WSL 2); the authors' GPU class on the laptop GPU. Steps S3 and S-H of
`AT_SCALE_PLAN.md`, run after Davide agreed (22 Nov, morning) to the GPU route for S-H and to two more arms in S3: one
without the cold start and with revival, one with Hartigan's rule. Scripts: `at_scale/gpu_driver.py`,
`at_scale/sh_paper.py`, `at_scale/s3_table.py` and their `*_analyse.py`. Stored outputs: `results/2026-11-22_sh_paper/`,
`results/2026-11-22_s3_table/`.*

Status labels as in the other documents. Unless stated, "measured" means DEEP* 1M (n = 10⁶, k = 16,384), the authors'
`QuantizedEmeans` in FP32 on the laptop GPU, driven batch by batch.

## 0. In short

1. **S-H at the paper's setting** (section 2, ten seeds). Hartigan's weighting with the Kish size (H) leaves no
   cluster starved without revival, where nearest-centroid assignment (L) leaves 28.66 %. It fires 14 revivals per
   run instead of 6,877, and it ends below e-means in train (−0.33 %) and test (−0.14 %) MSE in every seed.
   **[measured]**
2. **S3: the gain over Lloyd needs both sampling noise and revival** (section 3, five seeds, T = 3 and 5).
   Prediction 1 holds and its kill is not triggered:
   - only mini-batches with revival end below Lloyd at 25 iterations;
   - the same schedule on the full data with revival ends above Lloyd (+0.38 %, +0.14 %), and 0.77 % (T = 3) and
     1.19 % (T = 5) above e-means in train MSE.

   **[measured]**
3. **The gain does not need the cold start** (decision rule 5). Without the cold start (one Lloyd step, masses at
   their stationary values) and with revival, e-means gains 0.47 % over Lloyd at T = 3 against 0.39 % with it, with
   a third of the revivals. The reading of note 7.6 of the account, that part of the gain comes from re-seeding the
   clusters starved by the cold start, is not supported. **[measured]**
4. **H with revival has the largest gain of the table in train MSE:** −0.72 % (T = 3) and −1.28 % (T = 5) against
   Lloyd. In test MSE it gains −0.61 %, the largest at T = 3, and −0.65 % at T = 5, level with the arm without the
   cold start (−0.65 %). It needs 13 and 11 revivals per run. Prediction 6 fails in the
   favourable direction: its test MSE is below e-means' by more than the registered 0.1 %. **[measured]**
5. **Two predictions fail.**
   - Independent batches end above Lloyd at both T (prediction 3), yet below Lloyd at 45 iterations after 20 more
     Lloyd iterations.
   - At T = 3 the e-means codebook leaves 770 beneficial split-merge moves against Lloyd's 997 (prediction 4). The kill
     of the audit's reading is triggered there; at T = 5 the prediction holds (456).

   **[measured]**

---

## 1. Design and what was seen before the runs

- **Shared driver.** `at_scale/gpu_driver.py` drives the authors' class as S1 did. It adds:
  - Hartigan's rule with the Kish effective size, its Q_j tracked next to the library's masses and divided by four at
    a split;
  - the start without cold start (one Lloyd step, masses at their stationary values);
  - the split-merge audit defined in the plan.

  The audit was checked on a small mixture against a brute force and against PISCES's own function `swap_audit`,
  copied from their repository: deletion costs, split gains, r and r_P agree exactly
  (`results/2026-11-22_audit_check/check.txt`).
- **S-H** (`sh_paper.py`, ten seeds) carries the plan's predictions 1-3 and its kill. Prediction 5 was added after the
  reduced pass, which it extrapolates: H with revival below L with revival in train MSE, level in test MSE.
- **S3** (`s3_table.py`, five seeds, T = 3 and 5) has the cells of the plan:
  - mini-batches and full data, each with and without revival;
  - independent batches with revival;
  - the two arms (`wl_rev`, `H_rev`).

  The plan's prediction was reworded before the run, because on DEEP the gain over Lloyd is 0.3-0.5 %, not probe 9's
  3.8 %. Predictions 1-6 and two kill criteria are in the docstring.
- **Code tests.** Both scripts were run on seed 99 at the reduced configuration after their predictions were written;
  the docstrings quote the results. Three things in S3's code test may well recur at scale:
  - independent batches with revival ended above Lloyd (prediction 3);
  - the e-means codebook left almost as many beneficial moves as Lloyd's (prediction 4);
  - the arm without the cold start gained as much as e-means.

  No setting or prediction was changed after them.

---

## 2. S-H at the paper's setting

Every number is in `results/2026-11-22_sh_paper/analysis.txt`. n = 10⁶, k = 16,384, T = 3, the fitted recipe; ten
seeds; both rules use our float32 assignment on the library's shuffles, with the library's update and revival.
Medians over the seeds, ranges in brackets.

| variant | starved at the end | revivals | train MSE | test MSE | train vs Lloyd | test vs Lloyd | audit r | r_P |
|---|---|---|---|---|---|---|---|---|
| L with revival (e-means) | 0.00 % | 6,877 | 0.360685 | 0.388037 | −0.384 % | −0.360 % | 782 | 268 |
| L without revival | 28.66 % | 0 | 0.371518 | 0.396653 | +2.611 % | +1.827 % | 5,330 | 4,928 |
| H with revival | 0.00 % | 14 | **0.359518** | **0.387521** | **−0.713 %** | **−0.526 %** | 318 | 100 |
| H without revival | 0.00 % | 0 | 0.359515 | 0.387438 | −0.712 % | −0.514 % | 316 | 100 |
| Lloyd, 25 iterations | 0.45 % | | 0.362077 | 0.389472 | | | 995 | 468 |

- **Prediction 1 holds and the kill is not triggered.** H leaves no starved cluster without revival, where L leaves
  28.66 %. Update 1 starves 22.6 % under both rules: every start then has m = 1 and the same weight. Under H those
  clusters recover: 4.60, 0.56, 0.12, 0.02 % after updates 2, 3, 4, 6. **[measured]**
- **Prediction 2 holds.** H fires 14 revivals per run (7, 5, 2, 2 and 1 at the checks that fire), against 6,877 for L.
  Of L's first-check revivals, 86.9 % had received at most one row in the first batch.
- **Prediction 3 holds.** Removing revival costs H +0.001 % of train MSE (−0.010 to +0.011), against +3.012 % for L.
- **Prediction 5 fails, in the favourable direction.** It asked for H below L in train MSE and level in test MSE. H is
  below in both, in every seed: train −0.329 % (−0.367 to −0.306), test −0.142 % (−0.356 to −0.031). The test
  difference exceeds the 0.1 % band of "level". **[measured]**
- **Against Lloyd:** H ends 0.71 % below in train and 0.53 % below in test, where e-means ends 0.38 % and 0.36 % below.
  After 20 more Lloyd iterations the order holds: H 0.85 % below Lloyd at 45 iterations in train, e-means 0.68 %.
- **The audit.** The e-means codebook leaves r = 782 beneficial split-merge moves and r_P = 268 by PISCES's procedure.
  PISCES reports 282 for e-means on the same data set and k, with one seed and other starts, so the two counts agree.
  H leaves 318 and 100, Lloyd 995 and 468. H's first-order gain from the remaining moves is 0.07 % of the SSE,
  e-means' 0.17 %, Lloyd's 0.23 %.
- **The effective size.** At the end the median cluster under H has averaged an effective 91 rows (Kish), with a 10 %
  quantile of 57; under L without revival the 10 % quantile is 1.5, the starved clusters.

What this says. At the paper's ablation setting, on real embeddings and inside the authors' code, one change makes
revival unnecessary and ends below e-means in both train and test MSE in every seed. The change: the assignment
cost |x − c_j|² weighted by m_j/(m_j + 1), with m_j the effective number of points behind centroid j, tracked at
the cost of one more number per cluster. It removes the bias toward better-averaged centroids that starves them.
**[measured: DEEP* 1M, k = 16,384, T = 3, ten seeds]** Not shown: other data sets, other k or T, and the wall-clock
cost. The weighted assignment ran in our PyTorch code, not in the authors' Triton kernels; it adds one multiply per
distance.

---

## 3. S3 at the paper's setting

Every number is in `results/2026-11-22_s3_table/analysis.txt`.
- Setting: n = 10⁶, k = 16,384, the fitted recipes (T = 3: B = 65,536, α0 = 0.360899, 48 updates; T = 5:
  α0 = 0.341929, 80 updates).
- Five seeds with the starts of S1 and S-H; the authors' GPU class in FP32, driven batch by batch. The run took 22 Nov,
  12:18 to 21:25, with the laptop's standby pausing it from 12:20 to 15:27.
- Medians of the per-seed relative differences against Lloyd at 25 iterations from the same starts, ranges in
  brackets. "+20" is after 20 further Lloyd iterations, against Lloyd at 45.

Lloyd at 25 iterations (the reference) has train MSE 0.362094 and test MSE 0.389484; 0.44 % of its clusters are
starved, and its codebook leaves audit r = 997 and r_P = 469.

**T = 3**

| cell | train vs Lloyd | test vs Lloyd | train +20 vs Lloyd 45 | starved | revivals | audit r | r_P |
|---|---|---|---|---|---|---|---|
| mini-batches, revival (e-means) | −0.394 % (−0.407 to −0.367) | −0.421 % (−0.587 to −0.246) | −0.679 % | 0.01 % | 6,875 | 770 | 263 |
| mini-batches, no revival | +2.619 % | +1.783 % | +2.107 % | 28.83 % | 0 | 5,348 | 4,947 |
| full data, revival | +0.376 % | +0.126 % | −0.020 % | 0.00 % | 188 | 1,130 | 455 |
| full data, no revival | +0.434 % | +0.185 % | +0.043 % | 0.44 % | 0 | 1,217 | 555 |
| independent batches, revival | +1.752 % | +1.018 % | −0.512 % | 0.11 % | 7,436 | 2,431 | 708 |
| no cold start, revival (`wl_rev`) | −0.468 % (−0.484 to −0.450) | −0.448 % (−0.701 to −0.238) | −0.743 % | 0.01 % | 2,466 | 809 | 290 |
| Hartigan–Kish, revival (`H_rev`) | **−0.716 %** (−0.721 to −0.699) | **−0.608 %** (−0.670 to −0.366) | −0.859 % | 0.00 % | 13 | 331 | 98 |

**T = 5**

| cell | train vs Lloyd | test vs Lloyd | train +20 vs Lloyd 45 | starved | revivals | audit r | r_P |
|---|---|---|---|---|---|---|---|
| mini-batches, revival (e-means) | −1.027 % (−1.041 to −1.017) | −0.738 % (−0.816 to −0.464) | −1.060 % | 0.00 % | 7,492 | 456 | 152 |
| mini-batches, no revival | +2.125 % | +1.579 % | +2.002 % | 30.10 % | 0 | 5,314 | 5,042 |
| full data, revival | +0.136 % | +0.034 % | −0.017 % | 0.00 % | 188 | 1,018 | 415 |
| full data, no revival | +0.203 % | +0.109 % | +0.040 % | 0.44 % | 0 | 1,105 | 519 |
| independent batches, revival | +1.065 % | +0.480 % | −0.784 % | 0.02 % | 8,417 | 1,805 | 470 |
| no cold start, revival (`wl_rev`) | −1.066 % (−1.080 to −1.058) | −0.652 % (−0.888 to −0.532) | −1.095 % | 0.00 % | 3,148 | 474 | 154 |
| Hartigan–Kish, revival (`H_rev`) | **−1.275 %** (−1.285 to −1.259) | −0.650 % (−0.900 to −0.615) | −1.264 % | 0.00 % | 11 | 183 | 53 |

**Predictions and kills, read as registered**
- **Prediction 1 holds at both T.** e-means ends below Lloyd in train and test MSE. Mini-batches without revival, and
  the full data with and without revival, end above it in train MSE.
- **Its kill is not triggered.** Full data with revival ends +0.769 % (T = 3) and +1.186 % (T = 5) above e-means in
  train MSE; the kill needed 0.1 %.
- **Prediction 2 holds.** After 20 more Lloyd iterations e-means is still below Lloyd at 45: −0.679 % and −1.060 %.
- **Prediction 3 fails at both T.** Independent batches end above Lloyd in train MSE (+1.752 % and +1.065 %).
- **Prediction 4 fails at T = 3; its kill is triggered there.** e-means leaves 770 beneficial moves against Lloyd's
  997, more than half and within a factor 1.5.
- **Prediction 4 holds at T = 5.** e-means leaves 456, at most half of Lloyd's. The full-data cells leave 1,018 and
  1,105, within a factor 1.5 of Lloyd's. Without revival 5,314 remain, more than its 4,932 starved clusters.
- **Decision rule 5 reads "the gain does not need the cold start".** The gain of `wl_rev` over Lloyd is 0.468 %
  against 0.394 % for e-means (ratio 1.19, above 0.8) at T = 3. It is 1.04 at T = 5 (reported).
- **Prediction 6 fails at both T, in the favourable direction.** H_rev is below e-means in train MSE (−0.320 % and
  −0.248 %). In test MSE it is not level but lower, by −0.120 % and −0.115 %, beyond the registered 0.1 %.

**What this says**
- **The 2 × 2 of the account holds on real embeddings with the authors' code.**
  - Neither sampling noise nor revival gains alone; the two together do, by 0.39 % (T = 3) to 1.03 % (T = 5) in
    train MSE.
  - The noise-free schedule with revival keeps a deficit of 0.38 % and 0.14 % against Lloyd.
  - **[measured: DEEP* 1M, five seeds, T = 3 and 5]**
- **The cold start is a source of starvation, not of the gain.**
  - Started without it, e-means with revival gains at least as much, with 2,466 revivals instead of 6,875 (T = 3).
  - It also uses one more pass, the Lloyd step.
  - Without the cold start and without revival, S1b's `warm_lloyd` (ten seeds, the same starts) ends at train MSE
    0.362998 and test MSE 0.390359. Lloyd's are 0.362077 and 0.389472 (S-H, ten seeds), so it ends 0.25 % and 0.23 %
    above them (`results/2026-11-22_s1b_cold_start/analysis.txt` and `results/2026-11-22_sh_paper/analysis.txt`).
  - Revival is therefore needed with or without the cold start. What it repairs without the cold start is the
    starvation that the window leaves (8.7 % in S1b).
  - **[measured; the comparison with S1b is across two runs with the same starts]**
- **H does better than repairing.** With Hartigan–Kish weighting nothing starves, revival fires a dozen times, and the
  gain over Lloyd is the largest of the table in train MSE. In test MSE it is the largest at T = 3, and level with
  `wl_rev` at T = 5 (−0.650 % against −0.652 %). **[measured]** Whether this is the bias of section 7.1 or simply
  Hartigan's rule is the question of block 2 (the decomposition).
- **Independent batches pay for their noise at the end.** At the same number of updates they end above Lloyd. After
  20 Lloyd iterations they are below Lloyd at 45 (−0.512 % and −0.784 %), so the basin they reach is good and the
  final codebook is noisy. [conjecture: the closing means of an epoch drawn with replacement miss a third of the rows
  and count others twice]
- **The audit's reading is half supported.**
  - At T = 3 e-means removes a quarter of Lloyd's beneficial moves (770 against 997), not half; at T = 5 it removes
    more than half (456).
  - H leaves the fewest at both T (331, 183); the full-data cells leave as many as Lloyd.
  - The starved clusters of the run without revival are deletable at almost no cost: r exceeds their count.
- **Not shown.** Other data sets, other k. The arm without the cold start was not run without revival in S3 itself;
  S1b supplies it.
