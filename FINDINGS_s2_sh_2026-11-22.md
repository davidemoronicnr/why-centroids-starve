# What revival deletes (S2), and the Hartigan control at scale (S-H, reduced configuration)

*22 November 2026, Claude Code on the laptop (WSL 2). Step S2 of `AT_SCALE_PLAN.md` with its addition of 22 Nov,
and the first pass of S-H (section 4b of the plan). Scripts: `at_scale/s2_revival_anatomy.py`,
`at_scale/sh_hartigan.py` and their `*_analyse.py`. Stored outputs: `results/2026-11-22_s2_*`,
`results/2026-11-22_sh_*`.*

Status labels as in the other documents. S2 is measured on DEEP* 1M (n = 10⁶, k = 16,384, T = 3) with the authors'
GPU class in FP32 on the laptop GPU, five seeds. S-H is measured on DEEP* at the reduced configuration (n = 250,000,
k = 4,096, T = 3) with `at_scale/emeans_np.py` and the library's choices, ten seeds.

## 0. In short

1. **Revival recycles the cold start** (S2, Q5 holds). 73 % of the revivals of a run come at the first check
   (update 5): about 5,000 of k = 16,384 clusters. 87 % of the clusters revived there had received at most one row
   in the first batch: the single-row centroids of S1b. **[measured: paper's setting, authors' code, 5 seeds]**
2. **What revival deletes is nearly empty, but not uniquely cheap** (Q1 fails). The median revived cluster holds
   0.033 of the mean size (2 rows) and costs 1.7 × 10⁻⁶ of the SSE to delete. The deletions forced without noise at
   τ = 0.3 cost 4.3 × 10⁻⁶ each: 2.5 times more, not the ten times predicted. **[measured]**
3. **Children of a split do not starve again** (Q4 fails, and its kill triggers). Only 2.1 % of the splits have a
   child below 5 % of the mean size within one window; 4.5 % have one below the revival threshold. The paper's
   near-coincident children are not a source of repeated revival on DEEP, contrary to the proposal in RELATED_WORK
   5.4. **[measured]**
4. **Without noise, revival hardly fires and brings little** (Q2 and Q3 fail narrowly). It fires 2.7 % as often
   (limit 2 %), almost all at the first check. Forced at τ = 0.3 it gains 0.12 % of train MSE (limit 0.1 %).
   **[measured]**
5. **Only noise with revival beats Lloyd** (descriptive, from S1 and S2 on their common seeds). Against Lloyd at 25
   iterations, train / test MSE: mini-batches with revival −0.38 % / −0.48 %; without revival +2.62 % / +1.77 %; full
   data with revival +0.38 % / +0.13 %; full data without revival +0.43 % / +0.19 %. This is the 2 × 2 of the account
   (section 7.3), measured on real embeddings with the authors' code, though not as the planned S3.
   **[measured; descriptive]**
6. **Hartigan's weighting makes revival unnecessary** (S-H at the reduced configuration; predictions 1-3 hold, the
   kill is not triggered). With the assignment cost m/(m + 1)|x − c|², m the Kish effective size:
   - no cluster is starved at the end without revival (L: 26.4 %);
   - revival fires twice per run instead of 1,620;
   - removing revival costs +0.001 % of train MSE instead of +2.9 %;
   - train MSE is 0.30 % below e-means' and 0.66 % below Lloyd's; test MSE is level with e-means'.
   The clusters starved by the first update recover within three updates. **[measured: reduced configuration,
   emeans_np.py, 10 seeds]**
7. **The duplicate criterion of the plan does not discriminate on DEEP**: 96-99 % of all live centroids meet it.
   **[measured]**

---

## 1. Design and what was seen before the runs

- **S2** observes every revival of the authors' class through a wrapper around its private `_choose_splits`, which
  sees donors and targets after the library has chosen them and before the split, and changes nothing. Variants:
  - `mb_0.1`: shuffled epochs with the library's statistics, `unused_threshold` 0.1 (the e-means update);
  - `mb_0.3`: the same with threshold 0.3;
  - `full_0.1` and `full_0.3`: the same schedule with full-data statistics passed to the library's `update()`, as
    in S1.
  At each revival, an exact assignment with nearest and second-nearest centroid gives, for every revived cluster:
  its share, its exact deletion cost, the distance to its nearest other centroid over that centroid's RMS radius,
  and its first-batch count. The two children of every split are followed for one window. Predictions Q1-Q5 are
  in the script's docstring. A code test on seed 99 at the reduced configuration ran after they were written; it
  is disclosed there, together with the calibration of the duplicate criterion added after it.
- **S-H** compares nearest-centroid assignment (L) with Hartigan's weighting m/(m + 1), m the Kish effective size
  (H), each with and without revival, with Lloyd at 25 iterations as reference. Its predictions are those of the
  plan's entry, written after probe 11 and before any run at scale. A code test on seed 99 ran before the
  registered run; it is disclosed in the docstring.
- `emeans_np.py` was changed for S-H after S0 had validated it (criteria C1 and C2b). The default is unchanged: the
  smoke test gives the numbers of 21 Nov (`results/2026-11-22_emeans_np_regression/`).
- S2 ran on the GPU and S-H on the CPU at the same time; this changes the run times, not the results.

---

## 2. S2: the anatomy of revival

Every number is in `results/2026-11-22_s2_revival_anatomy/analysis.txt`, except the 2 × 2 table, which is in
`derived_2x2_from_s1_s2.txt` in the same folder. Five seeds; medians over the seeds.

| variant | revivals | of which at update 5 | median share of revived | median cost (10⁻⁶ of SSE) | share ≤ 0.05 | n_j ≤ 1 | train MSE | test MSE |
|---|---|---|---|---|---|---|---|---|
| `mb_0.1` (e-means) | 6,875 | 5,020 | 0.033 | 1.70 | 0.675 | 0.722 | 0.360671 | 0.388031 |
| `mb_0.3` | 9,791 | 6,625 | 0.082 | 2.12 | 0.443 | 0.589 | 0.360839 | 0.387223 |
| `full_0.1` | 188 | 179 | 0.066 | 2.78 | 0.412 | 0.995 | 0.363476 | 0.390082 |
| `full_0.3` | 1,242 | 1,124 | 0.246 | 4.25 | 0.064 | 0.963 | 0.362991 | 0.389223 |

- **Q5 holds.** In `mb_0.1` 72.7 % of all revivals happen at the first check, and 87.0 % of the clusters revived there
  had received at most one row in the first batch (28.8 % of all clusters had). Later checks revive 906, 470, 225,
  164, 74, 25, 6, 1: what keeps starving after the cold start.
- **Q1 fails.** The revived clusters are nearly empty (median 2 rows; 67.5 % hold at most 3), as predicted, but each
  costs 1.70 × 10⁻⁶ of the SSE against 4.25 × 10⁻⁶ for the noise-free deletions at τ = 0.3. An average cluster
  carries 6.1 × 10⁻⁵ of the SSE, so both are cheap: 3 % and 7 % of an average cluster. All the deletions of an
  e-means run together cost 1.29 % of the SSE (at the moment of each deletion), those of `full_0.3` 0.53 %.
- **Q2 fails narrowly.** Without noise revival fires 188 times, 2.73 % of `mb_0.1`'s; the limit was 2 %. 179 of those
  come at the first check: centroids whose starting cell was too small to keep a tenth of the mean mass even after
  a full-data step (99.5 % of them had at most one row of expected first-batch count).
- **Q3 fails narrowly.** The noise-free deletions at τ = 0.3 are of real clusters (median share 0.246, as predicted).
  They lower the train MSE by 0.124 % (0.103 to 0.143) against τ = 0.1, beyond the 0.1 % allowed.
- **Q4 fails, and its kill triggers.** The children of a split starve again within one window in 2.1 % of the splits
  (0.020 to 0.024) by the size criterion, and 4.5 % by the mass criterion; the prediction was at least a fifth. So the
  near-coincidence of the two children (relative perturbation 10⁻⁴) does not make them starve each other on DEEP.
  The children split the donor's region along the direction of the perturbation and both keep a share. **[measured]**
  At τ = 0.3 the mass criterion fires in 19.4 % of the splits: the threshold is then close to a child's half mass.
- **The duplicate criterion** (distance to the nearest other centroid below that centroid's RMS radius) is met by
  96.4 to 99.3 % of all live centroids at the first check. On DEEP it says nothing about duplication. Revived clusters
  meet it less often (25.9 % at the first check in `mb_0.1`): single data points far from the centre of the
  neighbouring cluster. A test of duplication on real embeddings needs another criterion.

**The 2 × 2, from S1 and S2** (seeds 1-5, the same starts and code path):

| cell | train MSE | test MSE | train vs Lloyd | test vs Lloyd | starved at the end |
|---|---|---|---|---|---|
| mini-batches + revival (e-means) | 0.360671 | 0.388031 | **−0.382 %** | **−0.476 %** | 0.00 % |
| mini-batches, no revival | 0.371558 | 0.396513 | +2.620 % | +1.770 % | 28.83 % |
| full data + revival | 0.363476 | 0.390082 | +0.376 % | +0.126 % | 0.00 % |
| full data, no revival | 0.363683 | 0.390395 | +0.434 % | +0.189 % | 0.44 % |
| Lloyd, 25 iterations | 0.362090 | 0.389470 | | | 0.44 % |

Only the combination beats Lloyd. The noise-free variant with revival does not match the full algorithm: it ends
0.78 % above in train MSE. That outcome is the kill criterion of S3 not being met, here at T = 3 and in a table that
was not registered as S3.

---

## 3. S-H: the Hartigan control (reduced configuration)

Every number is in `results/2026-11-22_sh_hartigan_reduced/analysis.txt`. Ten seeds; medians over the seeds, ranges in
brackets.

| variant | starved after update 1 | starved at the end | revivals | train MSE | test MSE | train, +20 Lloyd |
|---|---|---|---|---|---|---|
| L with revival (e-means) | 20.86 % | 0.00 % | 1,620 | 0.403198 | 0.432469 | 0.401764 |
| L without revival | 20.86 % | 26.37 % (25.17 to 27.08) | 0 | 0.414918 | 0.442308 | 0.412591 |
| H with revival | 20.86 % | 0.00 % | 2 | 0.401960 | 0.432348 | 0.401153 |
| H without revival | 20.86 % | **0.00 %** | 0 | **0.401980** | 0.432271 | 0.401171 |
| Lloyd, 25 iterations | | 0.24 % | | 0.404552 | 0.434345 | 0.404361 |

- **Prediction 1 holds and the kill is not triggered.** H leaves no starved cluster without revival. At update 1 H and
  L coincide (every starting centroid has m = 1 and the same weight, 1/2), so H too has 20.9 % starved there. Under
  H those clusters recover: 3.65 %, 0.32 %, 0.06 % after updates 2, 3 and 4, and none from update 6 on. A single-row
  centroid has weight 1/2 against about 0.8 for a neighbour averaged from four rows, which offsets its bias.
- **Prediction 2 holds.** With revival H fires 2 revivals per run (at most 1 or 2 at a check), against 1,620 for L.
- **Prediction 3 holds.** Removing revival costs H +0.001 % of train MSE (−0.012 to +0.024), against +2.919 % for L.
- **No prediction, the loss.** H's train MSE is 0.30 % below L with revival in every seed (−0.25 to −0.42 %). Its test
  MSE is level (+0.01 %, range −0.40 to +0.10 %). Against Lloyd from the same starts H is 0.66 % below in train and
  0.47 to 0.50 % below in test, where e-means is 0.34 % and 0.42 % below. After 20 more Lloyd iterations the order
  stays: H 0.79 % below Lloyd in train, e-means 0.64 %.
- At the end, the median cluster under H has averaged an effective 91 rows (Kish), and the 10 % quantile is 58. Under
  L without revival the 10 % quantile is 1.5: the starved clusters.

---

## 4. What this does to the account

- **The mechanism, as measured on DEEP** [measured: S1, S1b, S2, S-H]:
  - Nearest-centroid assignment favours the better-averaged of two neighbouring centroids. On DEEP that bias acts
    mainly at the cold start, where the masses are near zero and the first batch leaves a quarter of the centroids
    as single data points.
  - Without revival those centroids starve and the loss ends 2.6 % above Lloyd's.
  - Revival's first check re-creates them by splitting clusters drawn in proportion to their mass. The later checks
    handle what starves while the window is small.
  - Hartigan's weighting by the effective number of points removes the bias. Then nothing starves and revival has
    nothing to do.
- **Why e-means beats Lloyd, in this light** [measured: descriptive 2 × 2; conjecture for the attribution]:
  - Noise alone loses (+2.6 %), revival alone does nothing (+0.4 %, as Lloyd), and both together gain 0.4-0.5 %.
  - The gain has two candidate sources: the re-seeding of a quarter of the centroids at update 5, which is
    density-adaptive since donors are drawn by mass; and escapes during the noisy part of the run.
  - Hartigan's weighting reaches a lower training loss without revival. This suggests the gain does not need the
    deletion-and-split step itself, since a better assignment rule gets there too.
  - Separating the two sources is S3's job, with an arm that removes the cold start and keeps revival.
- **Sections to revise in `EXPLAINING_EMEANS.md`, after Davide's review.**
  - Section 7.4 (probe 9b's "70 % duplicates") cannot be tested on DEEP with the plan's criterion.
  - The "children starve again" picture of the November follow-ups does not hold on DEEP.
  - The window criterion holds once the cold start is removed (`FINDINGS_s1_starvation_2026-11-21.md`).
  - S-H points to a fix of the algorithm, not only to an explanation. **[conjecture until the paper-size run]**

---

## 5. Limits

- S2: five seeds, one setting (T = 3, k = 16,384). The deletion cost is measured at the moment of each deletion and
  ignores what the run does afterwards. The children are followed with an exact assignment after every update, which
  sees a starvation lasting one update.
- S-H: the reduced configuration only (n = 250,000, k = 4,096), with our NumPy implementation. Its validation (S0)
  covered nearest-centroid assignment with the library's choices, not the weighted rule. The paper's setting is the
  next step, by either route of the plan (CPU at about 4 minutes a run, or the authors' GPU class driven with our
  statistics).
- The 2 × 2 is assembled from two registered runs; it is not S3 (T = 5 and the extra Lloyd iterations are missing).
- S2 and S-H ran in parallel; times are inflated, results are not affected.

---

## 6. Next

1. S-H at the paper's setting, with the S2 outcomes (revivals at each check, first-batch counts) and the S3 audit.
2. S3 as planned, plus an arm without the cold start and with revival, and an arm with Hartigan's rule.
3. A test of duplication on DEEP that discriminates (for instance, relative to the distribution of nearest-centroid
   distances among live centroids).

