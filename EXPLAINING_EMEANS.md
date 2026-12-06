# Explaining e-means: windows, starvation and recycling

*21 November 2026. Second session on avenue A of `RESEARCH_AVENUES_EMEANS_FM.md`, restricted to
one question: why does e-means (Bessa et al., arXiv:2611.09501) beat Lloyd's k-means? Protocols,
tables and limits of every probe: `FINDINGS_explaining_emeans_2026-11-21.md`. Scripts and stored
outputs: `probes/`, `at_scale/`. What to run next and where: `AT_SCALE_PLAN.md`.*

Status labels: **[derived]** from the update rule or from published numbers; **[measured: scale]**
in a probe of this folder; **[conjecture]**. Nothing here was run with the authors' code or on
real embeddings. "The e-means update" below is my NumPy re-implementation of Algorithm 1
(shuffled epochs, decayed sums and counts, cosine step, revival, last-epoch mean); it has not
been compared with `faiss.contrib.e_means` yet.

Figure: `explaining_emeans.png`.

**Note of 21 November, evening** (first session at scale; details and stored outputs in
`FINDINGS_s0_reference_2026-11-21.md`). The text below is unchanged. Three things have been
measured since, on DEEP* at the reduced configuration (n = 250,000, k = 4,096, T = 3, five
seeds) with the authors' `NumpyEmeans` of faiss 1.16.0:

- The re-implementation ends within 0.05 to 0.15 % of the authors' code. The library departs
  from the paper's Algorithm 1 in details: it keeps the last partial batch of each epoch (48
  updates where section 4 counts 45) and perturbs a split by 10⁻⁴. None of these moves the
  loss by more than 0.1 %.
- Section 7.5, first bullet. The paper counts as dead a cluster with fewer than ten points.
  With the authors' code and no revival they are 28 % of the clusters (the paper: 26.3 % at
  k = 16,384), against 0.2 % with revival and 0.9 % for Lloyd from the same starts. So that
  bullet is now measured, at one configuration; that sampling noise is the cause is not
  (step S1). *Added the same night:* at the paper's own setting (n = 10⁶, k = 16,384, the
  authors' GPU class, 30 seeds) they are 31.3 %, not the 4,313 = 26.3 % of the paper's
  Appendix H, whose run without revival is not the one of its Table 1. The paper's Table 1
  itself is reproduced: +2.27 % test MSE without revival against +2.24 %.
- On these embeddings the full algorithm ends 0.3 % below Lloyd at 25 iterations, and
  removing revival costs 2.8 %. The 3.8 % of section 7.3 belongs to the synthetic mixture.

---

## 0. In short

e-means differs from Lloyd in three things: centroids are updated from mini-batches through
decayed sums and counts; a cluster whose decayed count falls below a tenth of the mean is
re-created by splitting a heavy one ("revival"); batch size and step follow two fitted power
laws. The paper gives no analysis of why this wins: it presents the schedule and the laws as
empirical, and has no variant without sampling noise. The blog offers "noisier updates explore
more" for its toy examples.

1. **One variable organises the update: the window** `W = (2-α)B/α`. The centroid of a
   cluster holding a fraction p of the data fluctuates like the mean of `W p` independent
   points of that cluster. With shuffled epochs the noise is lower by a factor ρ that has a
   closed form. **[derived; checked to 3 %]**
2. **In high dimension two centroids on the same cluster cannot coexist under this update: one
   starves.** The centroid that has averaged more points sits closer to the centre and takes
   nearly every point. It happens when the window per centroid is below one to two times the
   effective dimension of the cluster, and it needs sampling noise: 0 % of runs at d ≤ 8,
   80-100 % at d = 32 with 4-8 points per centroid per batch and step 0.5 (19-58 % at step
   0.2), never with Lloyd or with the same update on the full data. **[derived criterion; measured: one blob, d = 2 to 128]**
3. **Revival recycles the starved centroids, and the pair is the gain over Lloyd.** On a
   mixture in R^32 with k = 1,024: -3.8 % training loss against Lloyd at 25 epochs for the
   full update; -0.1 % with noise and no revival; -0.1 % with revival and no noise. The
   clusters that revival deletes hold a median 6 % of the mean share, 70 % of them duplicate a
   component that another centroid already holds, and deleting them costs almost nothing.
   Without noise the same rule either does not fire or deletes real clusters.
   **[measured: synthetic, k = 1,024, 3 seeds]** This fits the paper's own table of dead
   clusters without revival (4,313 on DEEP at n = 10^6), which Lloyd does not produce.
4. **Jumps between basins follow an Arrhenius law in the window**: rate `≈ κ α exp(-(W/2) Λ)`
   per update, with Λ the exit action of the trap. The fitted exponent is 1.0-1.1 times the
   computed one. When all clusters have the same variance σ², Λ is the persistence of the
   trap's H0 bar divided by σ²: the barcode of the landscape, read in units of `2σ²/W`, lists
   the minima that trap at window W. **[derived; measured: 1-D, k = 2, 24 traps; 2-D, 3 traps]**
   On 2-D layouts of the blog's kind this hopping is the whole gain over Lloyd: the same
   schedule without noise ends where Lloyd ends. **[measured: 2-D, k = 5 to 10]**
5. **Both effects are local.** The escape from a trap does not depend on k when the batch
   grows with k **[measured: k = 3 to 48]**, and the published laws do exactly that: in window
   units they depend only on the points per cluster and on the number of epochs. At the
   paper's ablation setting they prescribe 4 points per cluster per batch, 45-75 updates in
   all, and a window that goes from 18 to about 220 points per cluster. **[derived]**
6. **Revival is a rule on shares of the window.** It removes one of two centroids sitting on a
   light cluster, and it removes clusters that really are below a tenth of the mean share.
   **[measured: 2-D toy]**

Not explained: the exponents of the laws (one conjecture, one test proposed); why 1.4-2.6
epochs are enough (many updates per epoch is the obvious candidate and was not studied);
anything about real embeddings. Points 2 and 3 are the ones to confirm first at scale.

Three statements of 20 November were wrong and are corrected in the two older documents: the
kill criterion "threshold falling like 1/(k d)", the reading of the paper's schedule ablation
as evidence against noise, and the mean thermal loss as the governing temperature.

---

## 1. The update in window units [derived]

For cluster j with decayed count `N_j` and sum `S_j`, a batch in which `n_j` points with mean
`x̄_j` fall in the cluster changes the centroid `c_j = S_j / N_j` by

    c_j ← c_j + (α n_j / N_j') (x̄_j - c_j),        N_j' = (1-α) N_j + α n_j .

At stationarity `N_j ≈ B p_j`: every centroid relaxes towards the mean `μ_j` of its current
cluster at the same rate α per update, whatever the size of the cluster, and stays in the
convex hull of the points it has seen. The batch mean has covariance `Σ_j / (B p_j)`, so the
stationary covariance of the centroid is

    Cov(c_j) = α/(2-α) · Σ_j / (B p_j) = Σ_j / (W p_j),        W = (2-α) B / α .

W is the size of the plain sample whose mean fluctuates as the EMA does. The "temperature"
of a centroid is the covariance of its own cluster; it does not depend on k.

**Shuffled epochs.** The paper draws batches from a fresh shuffle of the data at every epoch.
Within an epoch of P batches, each a fraction `f = B/n` of the data, the batch deviations sum
to (almost) zero, and the variance above is multiplied by

    ρ(q) = 1 - ((2-α) f / α) [ (1 - (1-α)^q)² + (1-α)^(2q) (1-β)/(1+β) ],     β = (1-α)^P ,

q being the number of batches already drawn in the epoch. On one cluster, measured over
formula is within 2.8 % for nine settings with ρ between 0.14 and 0.95; with independent
batches the measured factor is 0.99-1.03 (`probes/test_theory.txt`). When the window exceeds
the data set the EMA has seen every point about once and the noise all but disappears.

---

## 2. Rare escapes: an Arrhenius law in the window

**Model [derived].** For small steps the centroids follow a diffusion with drift
`-(c_j - μ_j(C))` and noise covariance `Σ_j(C) / (B p_j(C))` per update, both functions of the
configuration through its Voronoi clusters. Large-deviation theory (Freidlin-Wentzell) gives
the rate of leaving a minimum as

    rate ≈ κ α exp( -(W/2) Λ ),      Λ = min over exit paths of ∫ ½ ( |φ'|_D |b|_D - <φ', b>_D ) ds ,

with `b_j = -(c_j - μ_j)` and the metric `D_j = Σ_j / (2 p_j)`.

- *Equal variances.* If every cluster had covariance σ² I, the stationary law would be the
  Gibbs measure `exp(-W F / 2σ²)` and Λ would be the barrier of the loss divided by σ², i.e.
  the persistence of the minimum's bar in the merge tree of yesterday. So the topological
  summary of the landscape has a direct reading: **at window W, the traps are the bars longer
  than a few times 2σ²/W**, and the cosine schedule, which multiplies the window by about 12,
  sweeps that threshold down.
- *Unequal variances.* Λ is a different, non-equilibrium quantity. I compute it exactly for
  k = 2 in 1-D (shortest path on a 400 × 400 grid of the chamber) and bound it for any k by the
  action along the straight segment from the minimum to the saddle that the merge tree
  returns (median 1.08 times the exact value, range 1.01-1.77).
- *The statistics are far from frozen.* With the cluster statistics held at their values at
  the minimum, Λ comes out 8 times too large (median; quartiles 5.3-12.9). A centroid that
  moves captures points of its neighbour: its mean follows it and its variance grows.

**Evidence [measured: 1-D, k = 2, n = 2,000; probe 6c].** 24 spurious minima with exit action
between 0.0055 and 0.099; constant step 0.1 or 0.3; batch chosen so that the predicted
exponent is 2 to 7.5; 200 runs of 400 updates per setting; the event is the first update after
which Lloyd would end below the trap.

| | fitted exponent / computed exit action |
|---|---|
| independent batches, step 0.1 (1,411 exits) | 1.01 pooled; per minimum, median 1.09 (quartiles 0.96-1.15) |
| independent batches, step 0.3 (5,429 exits) | 1.06 pooled; median 1.10 (1.07-1.17) |
| same slopes against the segment bound / frozen statistics / persistence over loss | 0.93 / 0.12 / 1.33 pooled |
| shuffled epochs, window corrected by ρ | 1.24 pooled |
| shuffled epochs, nominal window | 1.48 pooled |

The prefactor κ is 0.10 here (quartiles 0.07-0.12) and 0.025 for the 2-D traps of section 5.

**Shuffled epochs suppress escapes more than they reduce variance.** At the same step and
batch they give 3,653 exits against 6,840 with independent batches. The variance factor ρ
accounts for about half of the difference in the exponent. A possible reason **[conjecture]**:
an escape uses a few bridging points several times in a row, and without replacement each
point comes once per epoch.

Probe 6 (1-D, k = 3 and 2, 61 minima, 73,200 runs, settings fixed before the run) gives the
same ranking with a cruder event: negative log-likelihood per run 0.165 for window times
segment action with the ρ correction, 0.191 for yesterday's ratio, 0.460 for a constant. Its
parameter-free prediction failed, for two reasons that probe 6c removes: "the run ends in a
lower basin" is not a first passage when the barrier is small (the system hops back), and the
grid for the exit action was too coarse.

---

## 3. Locality in k [measured: 1-D, replication; probe 7]

Ten traps of the k = 3 landscapes were replicated G times on a line (k = 3G, n = 600 G), one
copy in the trap and the others at their optimum, with the batch `B = G B0`.

| k | 3 | 6 | 12 | 24 | 48 |
|---|---|---|---|---|---|
| escape fraction, batch ∝ k (shuffled epochs) | 0.50 | 0.49 | 0.50 | 0.48 | 0.48 |
| the same, independent batches | 0.71 | 0.69 | 0.71 | 0.69 | 0.69 |
| yesterday's ratio persistence / thermal loss | 0.90 | 0.50 | 0.27 | 0.14 | 0.07 |
| escape fraction, batch kept at B0 | 0.49 | 0.86 | 0.86 | 0.82 | |

(1,000 runs per entry, standard error 0.016.) With the batch proportional to k the escape
probability of one trap does not move while the old global ratio falls 13-fold. With a fixed
batch the window per cluster shrinks and escapes rise. The replicated copies do not interact,
so this shows the scaling, not more: a threshold that falls like 1/k in global units is what
locality predicts. The second layout of the probe (copies 4 apart) gave the same numbers, but
the copies did not interact there either.

---

## 4. The published laws in window units [derived; `probes/laws_window_table.txt`]

    B = 0.035 k^0.13 n^0.88 T^0.81  (÷8 above 2M points, power of two)      α0 = min(0.824 k^-0.46 B^0.90 n^-0.45 T^-0.11, 1)

| n, k, epochs T | points per cluster | points per cluster per batch | α0 | updates | window per cluster, peak → end | the same in epochs | ρ, peak → end |
|---|---|---|---|---|---|---|---|
| 10^6, 16,384, 3 (paper's ablation) | 61 | 4.0 | 0.36 | 45 | 18 → 214 | 0.30 → 3.5 | 0.75 → 0.18 |
| 10^6, 16,384, 5 | 61 | 4.0 | 0.34 | 75 | 19 → 228 | 0.32 → 3.7 | 0.73 → 0.17 |
| 10^6, 16,384, 25 | 61 | 16 | 1.00 | 75 | 16 → 303 | 0.26 → 5.0 | 0.74 → 0.28 |
| 10^7, 65,536, 3 | 153 | 1.0 | 0.07 | 456 | 28 → 293 | 0.19 → 1.9 | 0.83 → 0.27 |
| 10^8, 262,144, 5 | 381 | 4.0 | 0.15 | 475 | 51 → 543 | 0.13 → 1.4 | 0.88 → 0.34 |
| 10^7, 10,000, 5 | 1,000 | 6.6 | 0.15 | 760 | 79 → 852 | 0.08 → 0.85 | 0.92 → 0.48 |
| 250,000, 4,096, 3 (reduced, for the laptop) | 61 | 4.0 | 0.37 | 45 | 18 → 211 | 0.29 → 3.5 | 0.75 → 0.18 |

Reading:

- The exponents of k cancel (±0.01, as found yesterday). The laws fix the batch per cluster
  and the window per cluster as functions of the points per cluster and of T. By section 3
  that is what keeps every local event unchanged when k grows.
- A run is short: 45 to 760 updates, each on a handful of points per cluster, and a total
  relaxation `Σ α_t` of 9 to 64. More epochs are spent on larger batches, not on more updates.
- The window starts at a fraction of an epoch and ends at one to five epochs. With shuffled
  epochs the last part of the schedule is almost noise-free (ρ down to 0.17), which fits the
  paper's finding that the final exact averaging step changes little (+0.02 %).
- With the prefactors measured on toys (κ between 0.025 and 0.1), `κ Σ α_t` is between 0.2 and
  1.4 at the ablation setting: over a whole run a barrier-free trap is crossed with
  probability 20-75 %, and a trap whose local exit action exceeds about 0.03 is crossed in
  fewer than half of the runs. Thermal hopping alone has little capacity at these run lengths. **[derived from toy
  prefactors: an order of magnitude]**

---

## 5. Toy layouts in the plane [measured: 2-D, k = 5 to 10, n = 6,000; probes 8, 8b, 8c]

The blog describes four layouts in words (200 starts, batches of 256; Lloyd stuck in 26, 43,
15.5 and 46 % of starts, e-means in 3.5, 4, 0 and 0 %). Their numbers (positions, weights,
spreads, n, epochs) are not on the page, in the playground or in the paper. I chose layouts
of that kind and set the spacing on Lloyd alone, so the comparison with the blog is
qualitative.

Starts ending more than 1 % above the best loss (200 starts, 25 epochs, B = 256, α0 from the law):

| | two sizes, k = 8 | 3 × 3 grid, k = 10 | square + centre, k = 5 | line of five, k = 5 (spacing 7) |
|---|---|---|---|---|
| Lloyd | 39.5 % | 45.0 % | 13.5 % | 47.5 % |
| same schedule on the full data (no noise) | 40.5 % | 46.0 % | 14.5 % | 47.5 % |
| mini-batches, constant small step (large window) | 35.5 % | 40.0 % | 14.0 % | 47.0 % |
| mini-batches, law's schedule, no revival | 26.5 % | 22.0 % | 4.0 % | 45.5 % |
| the same with independent batches | 27.0 % | 23.0 % | 0.0 % | 45.5 % |
| the same with revival (the full update) | 25.0 % | 21.5 % | 2.5 % | 48.5 % |
| the full update, 5 epochs | 34.0 % | 36.0 % | 5.0 % | 47.5 % |

- Where the update beats Lloyd, the cause is the sampling noise during the hot part of the
  schedule: without noise, or with a large window from the start, it ends where Lloyd ends.
  Revival changes nothing in these layouts.
- Whether it beats Lloyd depends on the depth of the trap. Reheating Lloyd's stuck solutions
  on the line layout heals 100 % of them at spacing 5.5, 64-70 % at 6-6.5 and none at 7 (23 %
  at 8, where a second, shallower kind of trap appears); on the square layout 100 % up to 6,
  88 % at 6.5, 76 % at 7, 4 % at 8. Independent batches heal more (94, 92 and 5 % on the line
  at 6, 6.5 and 7).
- **Closing the loop (probe 8c).** For the most frequent trap of the line layout I measured
  the exponent and prefactor at constant window, then predicted what the cosine schedule does
  to a stuck solution:

| spacing | Λ from constant-window runs (step 0.3 / 0.8) | exponent at the schedule's peak window | healed, predicted | healed, observed (independent batches) |
|---|---|---|---|---|
| 6.0 | 0.0046 (0.0043 / 0.0048) | 0.86 | 82 % | 94 % |
| 6.5 | 0.0008 (0.0009 / 0.0008) | 0.15 | 99 % | 92 % |
| 7.0 | 0.0157 (0.0129 / 0.0177) | 2.96 | 14 % | 5 % |

  The same Λ is recovered at two steps with different batches: the window is the variable in
  the plane too. The prediction has the right order and misses by 7 to 12 points; at 6.5 the
  stuck solutions are a mix of several traps and only the most frequent was measured. With
  shuffled epochs the exponents of the two deeper traps are 1.5-1.8 times larger and the
  healed fractions are lower (64, 70 and 0 %).

---

## 6. Revival is a rule on shares [measured: 2-D toy, k = 8; probe 8d]

A big blob and a small one 12 apart; the small one holds a fraction w of the points. A run
starts either in the trap (two centroids on the small blob) or at the optimum (one).

| w | share of one centroid of the pair / mean share | trap, with revival: healed | trap, no revival: healed | optimum, with revival: small blob loses its centroid |
|---|---|---|---|---|
| 0.01 | 0.04 | 69 % (the rest lose both) | 100 % | **45 %**, loss +17 % |
| 0.02 | 0.08 | 100 % | 2 % | 0 % |
| 0.03 | 0.12 | 100 % | 6 % | 0 % |
| 0.05 | 0.20 | 98 % | 9 % | 0 % |
| 0.08 | 0.32 | 14 % | 4 % | 0 % |
| 0.12 | 0.48 | 1 % | 0 % | 0 % |

- The rule compares decayed counts with a tenth of their mean, so it acts on a cluster's
  share of the window. Counts fluctuate, and the effective threshold is two to three times
  the nominal one: pairs at 0.12 and 0.20 of the mean share are healed almost always.
- It deletes clusters that really are small: at w = 0.01 a single centroid holds 0.08 of the
  mean share and is removed in 45 % of the runs that start at the optimum. On data with rare
  modes this is a prior against them. Two predictions I had written before the run were
  wrong in part: healing extends above the nominal threshold, and at w = 0.01 noise alone
  heals the trap (a centroid with almost no mass is almost free).

---

## 7. High dimension: starvation and recycling

### 7.1 Why two centroids on one cluster cannot coexist [derived]

Take one blob with covariance Σ and two centroids on it, each the average of its recent
points, `m_1` and `m_2` of them: `E|c_i - μ|² = tr Σ / m_i`. A new point x goes to c_1 when

    2 (x - μ)·(c_1 - c_2) > |c_1 - μ|² - |c_2 - μ|² .

The right side is `tr Σ (1/m_1 - 1/m_2)`; the left side is noise of standard deviation
`2 sqrt(tr Σ² (1/m_1 + 1/m_2))`. With `m_{1,2} = m (1 ± ε)` the probability of going to the
better-averaged centroid is `Φ(ε sqrt(D / 2m))`, where `D = (tr Σ)² / tr Σ²` is the
participation ratio (D = d for a round blob). An imbalance ε comes back as `ε sqrt(D / (π m))`:

- the even split is unstable when each centroid's window holds fewer than `D/π` points;
- above that it is still fragile up to `m ≈ πD/2`, where the thermal radius of a centroid
  equals the displacement a two-way split would give it.

With Lloyd, or with the same update on the full data, m is the whole cluster and the split is
stable. In landscape terms: splitting a round blob in R^d lowers its variance by a fraction
`2/(πd)` (2 % at d = 32), so the split minimum lies only that far below the plateau "one
centroid holds the blob, the other is free", and that plateau has zero persistence (statement
A2 of yesterday). High dimension makes the bar short, the noise removes it, and revival then
moves the free centroid along the plateau.

### 7.2 One blob, two centroids [measured: probes 10 and 10b]

Runs in which the lighter centroid ends with less than 5 % of the blob (300 runs, 100 updates):

| dimension | step 0.5, 4 / 8 / 32 points per centroid per batch | step 0.2, the same | Lloyd | full data (no noise) |
|---|---|---|---|---|
| 2 | 0 / 0 / 0 % | 0 / 0 / 0 % | 0 % | 0 % |
| 8 | 0 / 0 / 0 % | 0 / 0 / 0 % | 0 % | 0 % |
| 32 | 100 / 80 / 4 % | 58 / 19 / 2 % | 0 % | 0 % |
| 128 | 100 / 100 / 70 % | 100 / 97 / 14 % | 0 % | 0 % |

The window per centroid at which half of the runs starve (probe 10b, 150 updates) is 13, 31,
61 and 116 points for d = 16, 32, 64 and 128 at step 0.35 (0.8-0.95 d), and 61, 113 and 216
for d = 32, 64 and 128 at step 0.1 (1.7-1.9 d): linear in the dimension, between the two
scales of 7.1, and not a function of the window alone. A blob in R^128 with 8 strong
directions (participation ratio 10.6) starves in 6 % of runs at the smallest window and never
otherwise: the effective dimension counts, not the ambient one.

### 7.3 A mixture with k = 1,024 [measured: synthetic, n = 100,000, R^32, 3 seeds; probe 9]

Training loss relative to Lloyd at 25 epochs, same starts (random points). A: Zipf mixture of
2,000 round Gaussians. B: one round Gaussian (no clusters). T = 5, B = 8,192 and α0 = 0.53
from the laws: 8 points per cluster per batch, peak window 22 points per cluster.

| variant | A: train (range over seeds) | A: test | A: revivals | B: train | B: test | B: size cv |
|---|---|---|---|---|---|---|
| Lloyd, 100 epochs | -0.03 % | -0.02 % | | -0.15 % | 0.00 % | 0.16 |
| **the e-means update, 5 epochs** | **-3.78 %** (-5.29 to -2.60) | -3.38 % | 139 | **-0.50 %** | 0.00 % | 0.10 |
| without revival | -0.08 % (-0.95 to +0.73) | -0.21 % | 0 | +0.66 % | +0.71 % | 0.41 |
| independent batches | -3.25 % | -2.64 % | 152 | +0.72 % | +0.05 % | 0.12 |
| revival threshold 0.03 | -3.13 % | -2.96 % | 86 | -0.48 % | -0.03 % | 0.10 |
| revival threshold 0.3 | +0.97 % | +0.84 % | 509 | -0.49 % | -0.04 % | 0.10 |
| no noise (full data at every update), revival | -0.08 % | -0.06 % | 9 | +0.08 % | -0.09 % | 0.11 |
| no noise, no revival | +0.25 % | +0.28 % | 0 | +0.17 % | 0.00 % | 0.16 |
| no noise, revival threshold 0.3 | +0.17 % | +0.22 % | 188 | +0.08 % | -0.09 % | 0.11 |

- Neither ingredient works alone. Noise without revival is no better than Lloyd on A and
  worse on B, where it leaves very unequal clusters (coefficient of variation of the sizes
  0.41 against 0.16 for Lloyd). Revival without noise fires 9 times and gains nothing; forced
  to fire 188 times by a higher threshold, it still gains nothing.
- The gain on A survives 20 further epochs of Lloyd (-3.9 %): it is a better basin. On B the
  training gain does not show on the test set.
- The run takes 1.5 s against 12.4 s for Lloyd at 25 epochs on the same CPU.

### 7.4 What revival deletes [measured: data set A, one seed; probe 9b]

| | revivals | deleted clusters that duplicate a component | their true share / mean share (median, quartiles) | median cost of deleting one (loss × 10⁻³) | total cost | components with a centroid at the end | centroids sharing a component |
|---|---|---|---|---|---|---|---|
| Lloyd, 25 epochs | | | | | | 846 | 243 |
| mini-batches, no revival | 0 | | | | | 846 | 248 |
| **the e-means update** | 142 | **70 %** | **0.06** (0.02-0.15) | **0.08** | 0.22 | **883** | **188** |
| mini-batches, threshold 0.3 | 493 | 42 % | 0.24 (0.16-0.33) | 4.33 | 2.16 | 808 | 285 |
| no noise, threshold 0.3 | 198 | 38 % | 0.23 (0.19-0.27) | 4.58 | 0.73 | 811 | 274 |

(Start: 630 components with a centroid, 580 centroids sharing one.) With mini-batches and the
paper's threshold, revival deletes clusters that are almost empty at that moment, mostly
duplicates, at a cost fifty times lower than what a threshold on true size deletes; 91 % of
the revivals happen in the first third of the run. The outcome is 37 more components covered
than with Lloyd and 55 fewer duplicates.

### 7.5 What this accounts for, and what it predicts

- The paper's table of dead clusters without revival: 4,313 on DEEP and 2,080 on SIFT at
  n = 10^6, 9,433 and 2,407 at 10^7 (its Appendix H). Starvation produces them; Lloyd from
  the same starts does not. **[consistent; not reproduced here]**
- Why revival is the ablation that costs most (+2.24 % test loss), and why "resampling"
  revival is worse than splitting: the freed centroid has to go where the mass is.
- The authors' remark that the laws suit high-dimensional data and that the missing quantity
  is the local intrinsic dimension: at the ablation setting the peak window is 18 points per
  cluster, below the starvation threshold when the effective dimension of a cluster exceeds
  about 20; in low dimension there is no starvation and revival has nothing to recycle.
  **[conjecture]**
- Predictions for real embeddings, all in `AT_SCALE_PLAN.md`: a large starved fraction at
  the law's window and none without noise (S1); deleted clusters nearly empty and cheap to
  delete (S2); the 2 × 2 table of section 7.3 (S3); a starvation threshold proportional to
  the participation ratio of the within-cluster covariance (S4).


### 7.6 Note of 22 November: on DEEP the starvation is a cold start [measured: DEEP* 1M, authors' code]

*Added with Davide's agreement. The text above is unchanged. Details and stored outputs:
`FINDINGS_s1_starvation_2026-11-21.md` (S1, S1b, S4) and `FINDINGS_s2_sh_2026-11-22.md` (S2, S-H).*

- **Noise is needed.** At the paper's setting (n = 10⁶, k = 16,384, T = 3; the authors' GPU class, ten seeds) the
  update without revival leaves 28.7 % of the clusters starved. The same schedule on the full data leaves 0.45 %,
  as Lloyd does.
- **Most of it is made by the first update.** The masses start near zero, so the first update moves every centroid
  to the mean of the n_j rows it receives in the first batch. n_j is 4 on average but widely spread, because the
  starting cells differ in size. Centroids with n_j ≤ 1 remain single data points and lose their region to
  neighbours averaged from several rows: 83 % and 71 % of them end starved, against 0.1 % from n_j = 6 on. 71 % of
  the final starvation is there after update 1 of 48. This is the mechanism of 7.1 with the first-batch count in
  place of the window.
- **The criterion of 7.1 governs what accumulates afterwards.** With the masses started at their stationary values
  and one Lloyd step first, 8.7 % starve. That residue falls below 1 % at a peak window of 55-56 rows per cluster,
  on both paths of the window sweep. The effective dimension of DEEP's clusters is D ≈ 40-44 by the validated
  estimators (31 by the pre-registered rule), so the threshold lies between D and 2 D. On the published algorithm
  the criterion is hidden by the cold start: there the starved fraction never falls below the damage of update 1.
- **Revival recycles the cold start.** 73 % of the revivals come at the first check (update 5), and 87 % of the
  clusters revived there received at most one row in the first batch. The two children of a split starve again in
  only 2 % of the splits. The duplicate criterion behind 7.4 cannot be tested on DEEP as defined in the plan: 96-99 %
  of all live centroids meet it.
- **The 2 × 2 of 7.3 on real embeddings** (descriptive, S1 and S2 combined, five seeds, against Lloyd at 25
  iterations, train / test MSE):
  - mini-batches with revival: −0.38 % / −0.48 %;
  - without revival: +2.62 % / +1.77 %;
  - full data with revival: +0.38 % / +0.13 %;
  - full data without revival: +0.43 % / +0.19 %.
  Only the combination gains, as in 7.3, but the gain is 0.4-0.5 %, not 3.8 %.
- **Hartigan's weighting removes the bias.** Weighting the assignment cost by m/(m + 1), with m the effective number
  of points behind a centroid (Kish), removes starvation and makes revival unnecessary. At the reduced configuration
  it reaches a train MSE 0.30 % below e-means', with the test MSE level (S-H, ten seeds, our implementation). At the
  paper's setting, inside the authors' GPU class (ten seeds), it ends below e-means in train (−0.33 %) and test
  (−0.14 %) MSE in every seed. It needs 14 revivals per run instead of 6,877, and removing revival costs it nothing
  (`FINDINGS_s3_sh_paper_2026-11-22.md`).
- **Reading** [conjecture until S3]. The starvation that revival repairs comes from the bias of nearest-centroid
  assignment toward better-averaged centroids, acting mostly at the cold start. Part of e-means' gain over Lloyd may
  come from re-seeding a quarter of the centroids at update 5, density-adaptively, rather than from escapes later in
  the run. S3, with an arm without the cold start and an arm with Hartigan's rule, separates the two.
- *Added 22 Nov, night: S3* (five seeds, T = 3 and 5; `FINDINGS_s3_sh_paper_2026-11-22.md`, section 3).
  - The 2 × 2 holds with the authors' code. Only noise with revival ends below Lloyd: −0.39 % (T = 3) and −1.03 %
    (T = 5) in train MSE. The full data with revival stays above.
  - The reading just above is not supported. Without the cold start, e-means with revival gains as much or more
    (−0.47 % at T = 3) with a third of the revivals: the cold start is a source of starvation, not of the gain.
  - Hartigan–Kish with revival gains most (−0.72 %, −1.28 %), with about a dozen revivals.

  **[measured]**
- *Added 23 Nov, early morning: block 2, S-N, block 5 and D1* (the findings files of 23 Nov).
  - The size in the weight is not specific. The decayed count and h-means' size also remove starvation; Kish's does
    it fastest (block 2).
  - Starvation does not stop after the cold start. With the weight switched off after update 5, nearest-centroid
    assignment starves 4 % of the clusters again over the rest of the run (block 2, DR3). That is the criterion of
    7.1 at work, as above.
  - With 3 passes, Hartigan's exact algorithm gains a quarter of what the mini-batch rule with Kish's weight gains
    (block 2).
  - On low-D tabular data (D ≈ 3.5-5) little starves beyond Lloyd, and the revived clusters are not duplicates. On two
    of the three sets revival's harm is about ten rows far from every centroid (S-N).
  - On Gaussian mixtures nothing starves at D ≤ 8. The critical window is 0.55 D at D = 32 and 0.90 D at D = 64, below
    the "D to 2 D" of 7.1 and of DEEP; the constant is open (block 5, synthetic).
  - The central numbers replicate on an A100 (D1). At k = 65,536 and 262,144 they repeat (D2, D3).
    - L without revival starves 30.1 and 31.0 %, and H at most 0.001 %.
    - e-means gains 0.39 % over Lloyd at both.
    - H is 0.36 and 0.40 % below e-means in train.
    So the account is not local to k near 16,000, up to k = 262,144 at 61 rows per cluster.

  **[measured]**

---

## 8. Derived readings, not tested

- **Why SGD collapses at large batch (the paper's Appendix E).** SGD on the mean loss moves
  a centroid by a fraction `2η n_j/B` of the way to its batch mean, so the fraction is
  proportional to the cluster's share; the EMA moves every centroid by α. A single η cannot
  be fast for light clusters and stable for heavy ones once `α k max_j p_j` exceeds 1 to 2,
  which is where large batches put it (the law's α0 grows like B^0.9). Predicted critical
  rate: `η ≈ 1 / max_j p_j`. The authors' convex-hull hypothesis is the same fact seen from
  the other side.
- **The exponent 0.54 of the window law.** If the mean of a cluster moves like a random walk
  while the others rearrange, the window that best tracks it grows like the square root of
  the points per cluster (the steady-state Kalman gain); a ballistic drift would give 2/3.
  Measuring the mean-squared displacement of cluster means against the lag along a run
  separates the two (S8). **[conjecture]**
- **A critical window.** Deterministic annealing (Rose 1998) has a critical temperature,
  twice the largest eigenvalue of a cluster's covariance, above which the cluster supports
  one centroid only. Section 7 is the counterpart for the mini-batch update: below a critical
  window a cluster supports one centroid, and the criterion involves the effective dimension.

---

## 9. Relation to prior work

Read in this session: the paper describes its rule as "a hard-assignment form of EM with
decayed statistics", takes it from the codebook update of VQ-VAE, and cites MacQueen, Sculley,
Bottou and Bengio, Neal and Hinton; it gives no convergence, noise or landscape analysis and
no account of the exponents, and none of its ablations removes the sampling noise.

Known mechanisms that this note applies rather than discovers (cited from memory, to verify
before use): the ratio of step to batch as a temperature and Arrhenius escape rates for SGD
(Mandt, Hoffman and Blei 2017; Jastrzębski et al. 2017; Smith and Le 2018; Xie, Sato and
Sugiyama 2021); large deviations and the geometric action (Freidlin and Wentzell; Heymann and
Vanden-Eijnden 2008); online EM with a stochastic-approximation step on the sufficient
statistics (Cappé and Moulines 2009); annealing for clustering and its phase transitions (Rose
1998; Selim and Alsultan 1991); delete-insert moves for dead or redundant codewords (LBG-U,
ELBG); "K-means landscapes" as disconnectivity graphs (Dicks and Wales 2022, with numerical
barriers and no stochastic dynamics).

A follow-up found on 21 November, after the probes: PISCES
(https://huggingface.co/Nabidnur/PISCES, a technical report of 2026 by one author; I have
seen its summary page only). It replaces the split of the revival step by a split along the
donor's principal axis, picks the donor by `N λ1`, and reports almost no starved clusters
and a test loss 0.27-0.28 % below e-means at 3 and 5 epochs on DEEP1M with k = 16,384. That
clusters starve under e-means is therefore already reported. By that summary the report
does not analyse why they starve.

What I did not find, with the caveat that the search was short: the window as the single
variable of the EMA update and the reading of the published laws in it; the exit action
checked against an exact computation; the effect of shuffled epochs on escapes; an account
of why centroids starve (duplicates, effective dimension, sampling noise) and of what that
makes of revival.


**Added 22 November: the follow-ups of November, and a revised list of what remains ours.** A
literature review made in the chat on 21 Nov (`bibliography/RELATED_WORK.md`, with
`bibliography/references.bib`, whose field `checked` says how far each entry was verified)
found at least six follow-ups in the fifteen days after the preprint. Each improves or
criticises revival. None explains why, on a fixed data set, centroids stop receiving points.
- *PISCES* (Aryan 2026). Children of a split at the Gaussian half-means along the donor's top
  principal axis, donor with the largest N λ1, early revival, sparse assignment. It reports the
  starved tail that e-means leaves (0.19 % of the clusters under ten rows, with revival) and
  blames near-coincident children. Its report, whose source I read on 21 Nov
  (`FINDINGS_s0_reference_2026-11-21.md`, section 4), does not analyse why clusters starve.
- *Weiss (2026a).* A distance condition on removal (δ_j ≤ 4·MSE) and an abandonment clause. He
  states that small clusters on embeddings are mostly redundant: an observation, with no
  mechanism and no noise-free control. He shows revival failing on low-dimensional data sets
  with isolated groups (Covertype, KDD Cup 99, Shuttle, GeoNames).
- *Weiss (2026b).* Net-gain revival with shrunken estimates of removal cost and split gain
  (README; preprint announced).
- *Assylbekov (2026).* Counterexamples: mass-based revival can destroy a global optimum with an
  unbounded loss ratio. On his examples, full-batch e-means without revival coincides with
  Lloyd: the one-dimensional form of our noise-free control. The forgetting of the moving
  average alone can make e-means end above Lloyd.
- *h-means* (Monteiro 2026). Hartigan's move rule grafted onto the update, with a hierarchical
  warm start. Its largest gains are at few points per cluster.
- *faiss PR 5915* (open on 22 Nov). Removal-cost revival as the default, with children at the
  Gaussian half-means along a running long axis. Release 1.16.0 already departs from the
  paper's defaults (PR 5854); `AT_SCALE_PLAN.md`, S0, gives the settings that reproduce the
  paper.

What I did not find, revised (it replaces the paragraph above as of 22 Nov; section 2 of
`RELATED_WORK.md` has the statement-by-statement table):
- The window as the single variable. Its general form is in the variance of an exponential
  moving average and in the EMA scaling rule (Busbridge et al. 2023). Ours is the per-cluster
  reading and the factor ρ (minor).
- The Arrhenius law in the window. Large-deviation statements exist for SGD (Azizian et al.
  2024). Not found: the k-means instance checked against an exact exit action, and the effect
  of shuffled epochs.
- Starvation (section 7). The bias of distances to centroids estimated from unequal numbers of
  points is known in the high-dimension, low-sample-size literature (Chan and Hall 2009; Hall
  and Pham 2010). The order-parameter dynamics of on-line competitive learning (Biehl et al.
  1997-1999) may contain the instability of two prototypes on one cluster: to read before
  claiming it. Not found: the instability under a moving window, its threshold in the
  effective dimension, and its role in e-means (core).
- That the gain over Lloyd needs sampling noise and revival together, with the 2 × 2 control:
  not found (core; step S3).
- Revival as a rule on shares that deletes genuinely small clusters (section 6). Now proved in
  1-D (Assylbekov) and shown on data (Weiss 2026a, faiss issue 5907): to cite as agreement, not
  as ours.
- New since 21 Nov. Hartigan's weighting removes in expectation the bias that drives starvation
  [derived; RELATED_WORK 1.5]. h-means uses Hartigan's rule, from a different motivation. The
  specific prediction, the weight m/(m + 1) with m the effective number of points in the
  window, is ours; probe 11 supports it on a toy (`FINDINGS_probe11_hartigan_2026-11-22.md`).

---

## 10. Limits

- No real embeddings, no reference implementation, no GPU. The largest run is n = 100,000,
  k = 1,024, d = 32, on synthetic data with round components, three seeds, one of them for
  the anatomy of revival.
- The starvation criterion is derived for two centroids on one round blob. Real clusters are
  neither round nor isolated; the participation ratio of real within-cluster covariances is
  unknown to me.
- The exit action is exact only for k = 2 in 1-D. In the plane it is fitted, and the
  straight-segment bound is 4 to 40 times too high there.
- The toy layouts are mine, not the blog's.
- Several probes were designed after seeing earlier ones (6c after 6; 8b-8d after 8; 9b and 10
  after 9). Each has its settings written before its own run; two predictions of probe 8d
  failed in part and are reported. Probe 8b's exit criterion was changed after a first run
  showed it reacted to microscopic minima.
- The prefactor κ comes from toys; the capacity estimate of section 4 is an order of magnitude.

---

## 11. Next

`AT_SCALE_PLAN.md`: check the re-implementation against the authors' code (S0), then
starvation on DEEP1M (S1), the anatomy of revival (S2) and the 2 × 2 table (S3). Development
and the reduced configuration on the laptop; every reported run on the DGX.
