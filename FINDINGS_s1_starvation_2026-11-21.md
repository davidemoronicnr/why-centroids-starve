# Starvation on real embeddings: S1, S1b and the effective dimension (S4)

*21-22 November 2026, Claude Code on the laptop (WSL 2), the authors' GPU class on the laptop GPU (Davide's decision
of 21 Nov). Steps S1 and S4 of `AT_SCALE_PLAN.md`, and S1b, a step added on 21 Nov to test a reading suggested by
S1's code test. Scripts: `at_scale/s1_starvation.py`, `s1b_cold_start.py`, `s4_effective_dimension.py` and their
`*_analyse.py`. Stored outputs: `results/2026-11-21_s1_*`, `results/2026-11-22_s1b_*`, `results/2026-11-22_s4_*`.*

Status labels as in the other documents: **[read]**, **[measured: scale, implementation]**, **[derived]**,
**[conjecture]**. Unless stated, "measured" means: DEEP* 1M (n = 10⁶, k = 16,384, T = 3, the paper's ablation
setting), the authors' `QuantizedEmeans` in FP32 on the laptop GPU, driven batch by batch, no revival.

## 0. In short

1. **Sampling noise is needed for starvation on DEEP** (S1). The e-means update without revival leaves 28.7 % of the
   clusters starved (below 5 % of the mean size), in every one of ten seeds. The same schedule on the full data
   leaves 0.45 %, Lloyd's level. **[measured]**
2. **Most of it is made by the first update** (S1, S1b). 22.6 % of the clusters are starved after update 1 of 48, and
   71 % of the clusters starved at the end were already starved then. The masses start near zero, so update 1 moves
   every centroid to the mean of the rows it receives in the first batch. The centroids that receive 0 or 1 row
   remain single data points. Next to neighbours averaged from several rows they lose their region: 83 % and 71 % of
   them end starved, against 0.1 % from 6 rows on. Within each class of starting-cell size the draw still decides.
   This is the mechanism of section 7.1 of the account, with the first-batch count as the window. **[measured]**
3. **Without the cold start, the window criterion holds** (S1b). With the masses started at their stationary values
   and one Lloyd step first, 8.7 % of the clusters starve. That residue falls below 1 % at a peak window of 55-56
   rows per cluster, on both paths of the sweep. With the cold start it never falls below the damage of update 1
   (P7 of S1 fails: 22 % starved at four times the law's window). **[measured]**
4. **The effective dimension of DEEP's clusters is about 40** by the two validated estimators, at k = 1,024, 4,096
   and 16,384 alike (S4). The pre-registered rule fell back to the plugin estimator. By the rule as written that
   gives D = 31; the script printed 23, by a bug against its own rule (section 4). The critical window without the
   cold start (55-56) lies between D and 2 D with D = 31 and with D = 44, as the account predicts. **[measured;
   the choice of estimator is discussed]**
5. **Independent batches starve more than shuffled epochs** (31.2 % against 28.7 %), and our statistics give the
   library's result. **[measured]**

Not done here: revival (S2), the 2 × 2 table (S3), other data sets.

---

## 1. Design

### 1.1 Implementation

The authors' GPU class was driven through its public loop (`begin`, `accumulate`, `update`, `end_epoch`,
`finalize`). That loop reproduces the class's own `train()` bit for bit, both for the fitted recipe and for a
manual one (BF16, which is deterministic; `results/2026-11-21_s1_codetest_seed99/feasibility.txt`). The variants
that need statistics the library does not compute pass them to its `update()`, whose docstring leaves the
statistics to the caller. The independent-batch and full-data controls therefore run inside the authors' code;
they no longer rest on our NumPy re-implementation. All assignments are FP32. In S0 the FP32 and BF16 arms gave
the same starved fraction (31.37 % and 31.33 % under ten rows).

A full exact assignment of the 10⁶ rows to 16,384 centroids takes 2.1 s on the laptop GPU.

### 1.2 What was seen before each registered run

- **S1.** Its predictions P1, P3 and P4 were written after the feasibility test on seed 99 at the reduced
  configuration (n = 250,000, k = 4,096), which already showed epoch 27.5 %, iid 30.2 %, full 0.27 % of the
  clusters starved. The prediction "none without noise" is the plan's, written before. A code test of the whole
  script on the same seed ran after the predictions and before the registered run; it showed the cold-start
  pattern of section 3. Nothing was changed after it.
- **S1b** was designed after S1's code test and after the first seed of S1's registered run, both of which show
  that most of the starvation appears at the first update. Its predictions A1 to A5 were written before its code
  test. After that test a descriptive table by starting cell size was added, with no prediction.
- **S4**'s rule for choosing the estimator was written before S1b ran and before S1 was analysed. The estimator was
  checked against brute force and for unbiasedness before S4 ran
  (`results/2026-11-21_s4_estimator_check/check.txt`).

---

## 2. S1: starvation, its noise control, and the window

Every number of this section is in `results/2026-11-21_s1_starvation/analysis.txt`. Ten seeds, the paper's
setting, no revival. "Starved" means fewer than 5 % of the mean size (3.05 rows); medians over the seeds.

### 2.1 At the fitted recipe

| variant | starved at the end (range) | < 10 rows | test MSE | train MSE | train MSE against Lloyd |
|---|---|---|---|---|---|
| e-means update (`epoch`) | **28.66 %** (28.22 to 28.91) | 31.41 % | 0.396573 | 0.371518 | +2.61 % |
| the same, our statistics (`epoch_own`) | 28.66 % (28.22 to 28.91) | 31.41 % | 0.396653 | 0.371518 | +2.61 % |
| independent batches (`iid`) | 31.24 % (30.77 to 31.81) | 34.07 % | 0.401515 | 0.378245 | +4.48 % |
| same schedule, full data (`full`) | **0.45 %** (0.35 to 0.54) | 1.50 % | 0.390250 | 0.363667 | +0.43 % |
| Lloyd, 25 iterations | 0.45 % (0.34 to 0.51) | 1.38 % | 0.389468 | 0.362075 | |

All five variants start from the same centroids: 0.72 % of the clusters starved at the start. None is empty at the
end.

- **P1 holds.** Without sampling noise the same schedule leaves 0.35 to 0.54 % of the clusters starved, Lloyd's
  level. With noise every seed leaves 28.2 to 28.9 %. On DEEP, at the paper's setting, sampling noise is needed for
  starvation. **[measured]**
- **P2, P3, P4 hold.** Lloyd leaves 0.45 %. Independent batches starve more than shuffled epochs (31.2 %), as their
  larger noise predicts. Our statistics give the library's result (the assignment code does not matter).
- Without revival the e-means update ends 2.6 % above Lloyd in train MSE. The noise-free schedule ends 0.43 % above,
  with fewer updates of full weight.

### 2.2 When starvation happens: at the first update

Median starved fraction, % of k, after update u (closing = the closing means):

| u | 0 | 1 | 2 | 3 | 4 | 8 | 16 | 24 | 32 | 48 | closing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `epoch` | 0.72 | **22.57** | 24.53 | 25.12 | 25.42 | 26.90 | 29.21 | 30.47 | 29.65 | 28.71 | 28.66 |
| `iid` | 0.72 | 22.61 | 24.96 | 25.93 | 26.43 | 28.16 | 30.49 | 31.69 | 31.71 | 30.87 | 31.24 |
| `full` | 0.72 | 0.52 | 0.50 | 0.49 | 0.49 | 0.47 | 0.45 | 0.45 | 0.45 | 0.45 | 0.45 |

Four fifths of the final starvation is there after the first update, out of 48. The rest accumulates until about
update 24 and then recedes slightly. P5 holds trivially (29.2 % after update 16, against 28.7 % at the end). The
clusters starved at the start (0.72 %) stay starved; the clusters that starve at update 1 are others.

### 2.3 The window sweep

Medians over the seeds. W/k is the peak window per cluster, (2 − α0)B/(α0 k); ρ is the variance factor of shuffled
epochs at the peak (`EXPLAINING_EMEANS.md`, section 1).

| variant | B | α0 | updates | Σ α_t | W/k (rows) | ρ | starved after update 1 | starved at the end (range) | train MSE |
|---|---|---|---|---|---|---|---|---|---|
| `alpha_x0.25` | 65,536 | 0.9366 | 48 | 25.2 | 4.5 | 0.93 | 22.6 % | 54.67 % (54.36 to 54.99) | 0.390296 |
| `alpha_x0.5` | 65,536 | 0.6115 | 48 | 16.4 | 9.1 | 0.86 | 22.6 % | 40.48 % | 0.377816 |
| `epoch` | 65,536 | 0.3609 | 48 | 9.7 | 18.2 | 0.74 | 22.6 % | 28.66 % | 0.371518 |
| `alpha_x2` | 65,536 | 0.1983 | 48 | 5.3 | 36.3 | 0.57 | 22.6 % | 23.46 % | 0.370770 |
| `alpha_x4` | 65,536 | 0.1043 | 48 | 2.8 | 72.7 | 0.37 | 22.6 % | 21.92 % (21.62 to 22.46) | 0.371900 |
| `batch_x0.25` | 16,384 | 0.3609 | 186 | 37.1 | 4.5 | 0.93 | 12.0 % | 59.39 % | 0.396330 |
| `batch_x0.5` | 32,768 | 0.3609 | 93 | 18.6 | 9.1 | 0.86 | 23.5 % | 46.55 % | 0.382014 |
| `batch_x2` | 131,072 | 0.3609 | 24 | 4.9 | 36.3 | 0.56 | 12.6 % | 13.18 % | 0.367263 |
| `batch_x4` | 262,144 | 0.3609 | 12 | 2.5 | 72.7 | 0.35 | 5.2 % | 4.90 % (4.63 to 5.30) | 0.367695 |

- **P6 holds** on both paths: the starved fraction falls as the window grows.
- **P7 fails within the sweep.** No setting reaches 1 %. On the α0 path the starved fraction at four times the
  law's window is 21.9 %, and it never drops below its value after update 1. W_c is above 72.7 rows per cluster on
  both paths. Whether that contradicts the account's "between D and 2 D" depends on D (S4, section 4).
- **The first update does not depend on α0.** After update 1 every α0 gives 22.6 %. With masses near zero, the
  first update moves each centroid to the mean of the rows it receives, whatever the step [derived from the
  update]. A larger window (smaller α0) then only stops further starvation; nothing recovers what update 1 did.
- **The first update depends on B, non-monotonically:** 12.0 %, 23.5 %, 22.6 %, 12.6 % and 5.2 % for 1, 2, 4, 8 and
  16 rows per cluster per batch. At one row per cluster most centroids receive 0 or 1 row: nearly all are single
  points after update 1, so few are worse than their neighbours. At 16 rows few receive so little. The damage peaks
  in between, where single-row centroids sit next to centroids averaged from several rows. **[measured; the reading
  is tested in S1b]**
- **The final value is the first update's damage plus what accumulates afterwards, and only the accumulation
  depends on the window.** At windows of 36 rows per cluster or more nothing accumulates: `alpha_x2`, `alpha_x4`,
  `batch_x2` and `batch_x4` end within one point of their value after update 1 (+0.9, −0.7, +0.6, −0.3 points). At
  the law's window 6 points accumulate (22.6 to 28.7 %). At 9 rows per cluster 18 to 23 points accumulate (`alpha_x0.5`
  22.6 to 40.5 %, `batch_x0.5` 23.5 to 46.6 %). At 4.5 rows 32 to 47 points (`alpha_x0.25` 22.6 to 54.7 %,
  `batch_x0.25` 12.0 to 59.4 %). So past the first update there is a critical window between 18 and 36 rows per
  cluster, which is the form the account predicts; P7 failed because of the first update, which no window reaches.
  **[measured; the critical window without the cold start is tested by S1b's A5]**

---

## 3. S1b: the cold start

Every number of this section is in `results/2026-11-22_s1b_cold_start/analysis.txt`. Ten seeds for the three variants
at the fitted recipe, five for the sweep. No revival.

### 3.1 Removing the cold start

| variant | starved after update 1 | starved at the end (range) | < 10 rows | test MSE | train MSE |
|---|---|---|---|---|---|
| `epoch` (S1's, with per-cluster records) | 22.57 % | 28.66 % (28.22 to 28.91) | 31.41 % | 0.396653 | 0.371518 |
| `warm`: masses started at B p_j(0) | 8.65 % | 17.90 % (17.68 to 18.33) | 20.31 % | 0.392836 | 0.366958 |
| `warm_lloyd`: one Lloyd step, then masses at B p_j | 0.75 % | 8.67 % (8.31 to 9.02) | 11.42 % | 0.390359 | 0.362998 |

- **A3 holds**: warm masses alone remove more than a third of the starvation. Half of what is left under `warm`
  appears at update 1 (8.65 % of 17.90 %): the starting centroids are single rows and keep that noise for several
  updates.
- **A4 holds**: with the Lloyd step as well, 8.67 % is left, 0.30 of epoch's. The limit was a third. That residue
  builds up steadily from update 2 to about update 24 (1.08, 1.74, 3.12, 4.75, 6.04, 8.77 % after updates 2, 4, 8,
  12, 16, 24) and then stays.
- Without revival, removing the cold start lowers the final loss: train MSE 0.3630 against 0.3715, still above
  Lloyd's 0.3621 (S1).

### 3.2 Per cluster: the first-batch count decides

Pooled over the ten seeds (163,840 clusters), by the number n_j of rows a cluster received in the first batch:

| n_j | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 or more |
|---|---|---|---|---|---|---|---|---|
| share of the clusters | 13.6 % | 16.8 % | 15.2 % | 12.4 % | 9.6 % | 7.5 % | 5.6 % | 19.3 % |
| starved after update 1 | 82.6 % | 66.3 % | 1.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % | 0.0 % |
| starved at the end | **83.2 %** | **71.3 %** | 27.6 % | 7.6 % | 1.4 % | 0.4 % | 0.1 % | 0.0 % |

- **A1 holds**, and so does **A2**: 33,174 of the 46,892 clusters starved at the end (70.7 %) were starved after
  update 1.
- After update 1 almost only n_j ≤ 1 is starved. Those centroids are single data points: the starting row when no
  row arrived, the one row otherwise. Clusters with two rows starve later (27.6 % at the end).
- n_j is far more spread than a Poisson count of mean 4: 13.6 % of the clusters receive no row. The starting cells
  differ widely in size (each starting centroid is a random data row): 19 % of the cells hold fewer than 20 rows and
  12 % hold 120 or more, around a mean of 61.
- **The draw decides, not only the cell.** Within one class of starting-cell size the starved fraction still falls
  steeply with n_j. For cells of 20-39 rows (41,759 clusters) it is 72.6, 68.7, 28.5, 10.4, 2.8 and 1.2 % for
  n_j = 0, 1, 2, 3, 4 and 5 or more. For cells of 40-59 rows it is 53.2, 60.8, 20.4, 5.4, 1.1 and 0.4 %. Large
  cells (120 rows or more) almost never starve, because they almost never get fewer than five rows.

### 3.3 The window without the cold start (A5)

| path | f = 1/4 | 1/2 | 1 | 2 | 4 | W_c' |
|---|---|---|---|---|---|---|
| window per cluster (rows) | 4.5 | 9.1 | 18.2 | 36.3 | 72.7 | |
| α0 at B = 65,536 | 53.18 % | 32.27 % | 8.65 % | 1.57 % | 0.67 % | **56.3** |
| B at α0 = 0.3609 | 58.24 % | 34.88 % | 8.65 % | 1.53 % | 0.63 % | **54.7** |

Medians of the starved fraction at the end, five seeds. **A5 holds on both paths:** starvation falls as the window
grows, and it crosses 1 % at 55-56 rows per cluster, by log-linear interpolation between 36 and 73. Unlike S1, the
two paths now agree: without the cold start the window organises the starvation, whatever the step or the batch.
Two windows below the law's starve more than half of the clusters, even from a Lloyd start: at 4.5 rows per cluster
the instability is fast (`wl_alpha_x0.25`: 7.6 % after update 1, 24.1 % after update 4).

---

## 4. S4: the effective dimension of DEEP's clusters

Every number of this section is in `results/2026-11-22_s4_effective_dimension/analysis.txt`.

### 4.1 Which estimator

On synthetic clusters of known D (2 to 64, d = 96, m = 20 to 200 rows, 300 samples per setting):

- The plugin (tr S)²/tr S² is biased low, more as D grows and m shrinks. At m = 61 it returns 0.65 of a true D of
  32; at m = 200, 0.87.
- The two bias-corrected estimators stay within 0.995 to 1.113 of the true D for Gaussian and box-shaped
  clusters, at every m.
  - The largest ratios occur at m = 20: 1.113 for the U-statistic (Gaussian, D = 4) and 1.104 for the Gaussian
    correction (box, D = 8).
  - From m = 30 on, both are within 0.99 to 1.07.
- For heavy tails (Student t5) the U-statistic stays within 0.996 to 1.164, while the Gaussian correction falls to
  0.36 at D = 64.

The rule I had fixed asked for [0.9, 1.1] in every Gaussian and box setting from m = 20. Both corrected estimators
missed it narrowly at m = 20, so the rule fell back to the plugin, with D "taken from clusters with at least 200
rows only".

### 4.2 D on DEEP

Lloyd at 25 iterations from the seed-1 starts; medians over clusters (quartiles):

| k | clusters used | median rows | plugin | Gaussian correction | U-statistic |
|---|---|---|---|---|---|
| 16,384 | 15,729 with ≥ 20 rows | 58 | 23.38 (20.21-26.62) | 43.50 | **43.56** (37.71-48.54) |
| 16,384 | 20 with ≥ 200 rows | 224 | **31.23** (26.26-35.18) | 36.71 | 36.91 |
| 4,096 | 2,752 with ≥ 200 rows | 261 | 35.74 | 41.32 | 41.39 (36.18-46.25) |
| 1,024 | 1,024 with ≥ 200 rows | 923 | 38.61 | 40.40 | 40.42 (35.52-45.34) |

- **A discrepancy between the rule and the code.** By the rule as written, D is the plugin median over the clusters
  with at least 200 rows at k = 16,384: 31.2, from 20 clusters, the largest ones. The script's last line printed
  the plugin median over the clusters with at least 20 rows, 23.4, because the code did not implement that clause.
  The stored output is unchanged; the script's docstring now says so.
- **The validated estimators agree with each other and across scales:** about 40-44, from 1,024 clusters of 923 rows
  to 15,729 clusters of 58. The plugin rises from 23 to 39 as clusters grow, which is its bias at small m, not a
  property of the data. **[measured]**
- So the local effective dimension of DEEP's clusters is about 40, well below the ambient 96. This is the quantity
  the paper's authors say their laws lack.

### 4.3 The window criterion against D

| | critical window | D = 31.2 (rule as written): D to 2 D | D = 43.6 (U-statistic): D to 2 D |
|---|---|---|---|
| P7 (S1, with the cold start) | above 72.7, and 22 % starved there on the α0 path | 31-62: **fails** | 44-87: not decided by the sweep; fails in substance, since the cold-start damage does not depend on the window |
| A5 (S1b, without it) | 55-56 | 31-62: **holds** | 44-87: **holds** |

With the printed value 23.4 (23-47) A5 would fail; that value does not follow the rule. The ratio W_c'/D is 1.8
with D = 31 and 1.3 with D = 44. Probe 10b, on one blob, put the half-starvation window at 0.8 to 1.9 times d.
**[measured; the D to use is stated, and both readings are given]**

---

## 5. What this does to the account

- **Section 7 of `EXPLAINING_EMEANS.md` holds on DEEP in a sharper form.** Two centroids on one region cannot
  coexist when one has averaged far fewer points than the other: the better-averaged one takes the region. On DEEP
  this happens mostly once, at the first update. The masses start near zero, so the first update makes a centroid
  the mean of the 0 to about 10 rows it received. The single-row centroids then lose. **[measured: S1, S1b]**
- **The window criterion of section 7.1 governs what accumulates after the first update.** Its threshold lies
  between D and 2 D with D measured on the clusters (S1b, S4). The criterion therefore cannot be checked on the
  algorithm as published, where the cold start dominates; it is checked once the cold start is removed.
  **[measured]**
- **This makes a definite prediction about revival** [derived; tested by S2's Q5]. Its first check, at update 5,
  should recycle mainly the centroids that became single rows at update 1, about a quarter of k.
- **Conjecture, on the gain over Lloyd.** Cold start plus revival works as a density-adaptive re-seeding. Random
  starts, then one noisy mini-batch step, then about a quarter of the centroids, the single-row ones (often starts
  in sparse regions, whose cells are small), are re-created by splitting clusters drawn in proportion to their mass.
  Part of e-means' 0.3 % over Lloyd from random starts may come from this re-seeding rather than from noise during
  the rest of the run. Test: S3 with an arm in which the cold start is removed and revival kept. **[conjecture]**
- **The bias of nearest-centroid assignment toward better-averaged centroids** is what Hartigan's factor removes
  (probe 11, toy; S-H running). If S-H confirms it at scale, the starvation of e-means is a bias of its assignment
  rule more than a fact about noise.

---

## 6. Limits

- One data set (DEEP), one k (16,384), one T (3); ten seeds, five for the sweeps. The FP32 assignment was used; S0
  found BF16 equivalent on these measures.
- `warm` and `warm_lloyd` modify the algorithm through the library's private attribute `_usage`. `warm_lloyd` also
  uses one more pass over the data than the other variants.
- W_c' comes from five settings per path, interpolated between 36 and 73 rows per cluster.
- D depends on the estimator; section 4 gives the rule's value, the code's printed value and the validated ones. The
  pre-registered rule was too strict at m = 20, and its fallback clause was not implemented in the code. Both are
  my errors, recorded rather than corrected after the fact.
- The laptop slept from about 01:15 to 06:30 on 22 Nov. The S1b run paused and resumed; no run was lost, and a
  pause does not change the results.

---

## 7. Next

1. S2 (revival anatomy) and S-H (Hartigan control, reduced configuration) were running on 22 Nov at 06:45; their
   results go to their own findings file.
2. S3 needs a reworded prediction and, after this step, an arm without the cold start (revival kept), to separate
   re-seeding from noise during the run.
3. The paper's T = 5 and the quality batch could be checked for the cold start the same way (the quality batch
   puts 0.5 rows per cluster in the first batch).

