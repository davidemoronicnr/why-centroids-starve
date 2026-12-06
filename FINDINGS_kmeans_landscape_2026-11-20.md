# The k-means loss landscape and what mini-batch noise does to it: first probes

20 November 2026. Scripts and stored results: `probes/`. Everything here is one-dimensional
toy data with k = 3 unless stated; nothing was run with the reference e-means code
(`faiss.contrib.e_means`), which could not be installed in the session. The "e-means-like"
runs are my own NumPy re-implementation of Algorithm 1 of the paper.

> **Update, 21 November 2026.** Continued in `FINDINGS_explaining_emeans_2026-11-21.md`.
> Two points below are superseded and marked *Corrected 21 Nov*: the ratio
> persistence / thermal loss is not the governing quantity (section 3), and two bullets of
> section 8 drew wrong conclusions about scaling in k and about the paper's ablation.

**Headline.** (1) The 0-dimensional barcode of the k-means loss can be computed exactly
in 1-D from closed-form crossing levels between partitions; it agrees with brute force.
(2) Whether EMA mini-batch updates leave a spurious minimum is governed by the ratio
*persistence of the minimum / thermal loss of the update*: no escape in 5,840 runs once
the ratio exceeds 4, most runs escape below 0.25. (3) From random starts the same toy shows
only a modest gain over Lloyd (12.8 % stuck against 9.3 %, 7.4 % with revival), and the
gain disappears when the sampling noise is removed. (4) The dramatic toy results of the
e-means blog (46 % against 0 %) are **not** reproduced by a 1-D analogue: that layout has
no spurious minimum in 1-D.

---

## 1. The statement being tested

For data `x_1..x_n` in R^d and centroids `C = (c_1..c_k)`,

    F(C) = (1/n) sum_i min_j |x_i - c_j|^2 = min over assignments a of Q_a(C),
    Q_a(C) = W(a) + sum_j p_j(a) |c_j - mu_j(a)|^2

with `W(a)` the within-cluster variance of the partition `a`, `p_j` the cluster
fractions and `mu_j` the cluster means. Therefore

    {F <= t} = union over a of {Q_a <= t},

a union of convex sets (ellipsoids; cylinders when a cluster is empty). By the persistent
nerve theorem the sublevel-set persistence of F is the persistence of the nerve of these
sets. For two partitions the sets first meet at

    e(a, a') = min_C max(Q_a, Q_a') = max over lam in [0,1] of
               lam W + (1-lam) W' + sum_l [lam (1-lam) p_l p'_l / (lam p_l + (1-lam) p'_l)] |mu_l - mu'_l|^2,

a one-dimensional concave maximisation. Births of bars are Lloyd fixed points.

In 1-D, unordered centroid configurations are the closed chamber `c_1 <= ... <= c_k`,
Voronoi assignments are the contiguous partitions, the walls where the assignment
changes are the hyperplanes `c_j + c_{j+1} = 2 x_i`, and a path crosses one wall at a
time. So the merge tree is exact on the graph of contiguous partitions joined when they
differ by one point moved across one boundary: `C(n+k-1, k-1)` vertices.
Implementation: `probes/kmeans_landscape.py`.

## 2. Probe 1: exact tree against brute force

`probe1_validate.py`. Six random 1-D mixtures (k = 2 with n = 40, three times; k = 3 with
n = 30, three times). Brute force: F on a regular grid of the chamber (500² or 110³
nodes), union-find on the grid.

| | exact | grid |
|---|---|---|
| bars with persistence above 1 % of the optimum | same number in all 6 trials | |
| largest difference in any birth or death | 0.32 % of the optimum (3-D grid, step 0.15-0.19) | |
| time, k = 3 | 0.01 s | 1.4 s |

Example (trial 5): exact bars 3.33349 → 4.03011 and 3.39512 → 3.47838; grid 3.33500 →
4.02922 and 3.39645 → 3.47833. Each exact minimum is a Lloyd fixed point whose loss
equals its birth (asserted to 1e-9).

## 3. Probe 3A: escape against persistence

`probe3_collapse.py`, `probe3_analyse.py`. 120 datasets (70 random mixtures of 4-6
Gaussians, 50 three-blob sets), n = 600, k = 3. Macroscopic spurious minima = bars with
persistence at least 0.1 % of their loss and no empty cluster: **38 minima**, persistence
0.11 % to 36.7 % of the loss.

Dynamics: start the EMA at the minimum with steady-state statistics (`N_j = B p_j`,
`S_j = N_j mu_j`), constant step `alpha`, batch `B`, 300 updates, no revival, sampling
without replacement per epoch; then Lloyd to convergence to read the basin. Escape = final
loss below the starting minimum. Grid: alpha in {0.05, 0.1, 0.2, 0.4, 0.8} × B in
{20, 60, 180}; 20 runs per cell (570 cells, 11,400 runs).

Thermal loss of the update (stationary excess loss of EMA centroids around the minimum):

    E_th = alpha/(2-alpha) * (1 - B/n) * (1/B) * sum_j var_j

(for balanced clusters, `E_th / F = alpha/(2-alpha) * k/B`). It ranges from 0.016 % to
12.5 % of the loss over the grid.

| r = persistence / E_th | cells | mean escape fraction | cells with any escape |
|---|---|---|---|
| < 0.125 | 35 | 0.813 | 100 % |
| 0.125 - 0.25 | 28 | 0.791 | 96 % |
| 0.25 - 0.5 | 43 | 0.584 | 77 % |
| 0.5 - 1 | 43 | 0.277 | 49 % |
| 1 - 2 | 61 | 0.117 | 31 % |
| 2 - 4 | 68 | 0.007 | 7 % |
| ≥ 4 | 292 | 0.000 | 0 % |

Logistic fits of the escape fraction (two parameters each; negative log-likelihood per
run, lower is better):

| predictor | half-escape point | NLL per run |
|---|---|---|
| persistence / E_th | r = 0.35 | **0.206** |
| loss / E_th (temperature only) | | 0.275 |
| persistence / loss (no temperature) | | 0.392 |
| constant | | 0.451 |

Across the nine settings that show a transition, the half-escape point varies by a factor
92 when written as persistence / loss and by a factor **5.8** when written as
persistence / E_th. The residual spread is systematic: the threshold rises from about 0.25
at alpha = 0.1-0.2 to 0.8-1.4 at alpha = 0.8, B = 20, where the Gaussian, small-step
picture behind E_th is poorest. With four times more updates (alpha = 0.2, B = 60) the
half-escape point moves from 0.23 to 0.42 and the mean escape from 0.054 to 0.111: more
time lets higher barriers be crossed, as for an activated process. The functional form
was not tested. Figure: `probes/probe3_collapse.png`.

*Corrected 21 Nov.* Three things were missing from this analysis. (a) Batches were drawn
by shuffled epochs with n = 600, so at small alpha the EMA window exceeded the data set
and the noise was far below the formula for E_th (down to 0.14 of it): this is most of the
"systematic residual spread" with alpha. (b) E_th sums the variances of all clusters; the
escape depends on the clusters along the exit path and on how their statistics change on
the way (the frozen estimate is off by a factor 8, median). (c) The ratio is not invariant
when the number of clusters grows. The escape rate is `≈ κ α exp(-(W/2) Λ)` with
`W = (2-α)B/α` the EMA window and Λ the exit action; the fitted exponent is 1.05 to 1.10
times the computed one (probes 6 and 6c of 21 Nov).

## 4. Probe 2: random starts, and what the gain is due to

`probe2_escape.py`, `probe2_analyse.py`. 30 random mixtures, n = 600, k = 3, 60 random
starts each (k data points), 1,800 starts. "Stuck" = final loss more than 1 % above the
**exact** optimum from the merge tree. e-means-like: B = 64, step from the published law
(0.83-0.99 here), cosine annealing to a tenth, last-epoch-mean finalisation; the basin is
read by running Lloyd afterwards.

| method | stuck |
|---|---|
| Lloyd to convergence | 12.8 % |
| e-means-like, 5 epochs | 10.6 % (11.1 % before the extra Lloyd) |
| e-means-like, 25 epochs | 9.3 % |
| e-means-like, 25 epochs, with dead-cluster revival | 7.4 % |
| control: same schedule, full batch (no sampling noise) | 12.8 % |
| control: mini-batch, constant small step 0.05 | 12.4 % |

Lloyd is stuck at least once in 12 of the 30 datasets. The full-batch control ends in
the same basins as Lloyd: under-relaxation alone changes nothing; sampling noise does,
provided the step is large enough for long enough. Revival adds a further gain.

Most of the 106 "spurious minima" of these 30 landscapes are microscopic (median
persistence 2.4e-6 of the loss): ripples of the piecewise-quadratic surface. A Lloyd
endpoint is usually such a ripple inside a larger basin, so the persistence of the endpoint
itself is not the barrier to a good solution. The right quantity, the level at which the
endpoint's component first contains a near-optimal minimum, was not computed.

## 5. Probe 3B: the blog's "light middle blob", in 1-D

Three blobs on a line at 0, D, 2D with weights 0.45, 0.10, 0.45, unit variance, k = 3,
n = 1200, 300 starts per D. For D = 3, 3.5, 4, 5, 6 the landscape has **no** macroscopic
spurious minimum and Lloyd is never stuck; for D = 2 and 2.5 there is one, 0.1-0.3 % above
the optimum with persistence 0.1-0.2 % of the loss, below the 1 % criterion. In 1-D the
second centroid of a split blob slides into the neighbouring blob. The blog's layouts are
2-D with k = 5 to 10 and need a 2-D study.

## 6. Probe 5: delete-insert bound

`probe5_delete_insert.py`. Moving one centroid anywhere never lifts the loss above the
loss of the configuration without it, so for any centroid j

    persistence(C) <= F(C without c_j) - F(C)   whenever some re-insertion gives a loss below F(C).

In particular a configuration with an empty cluster has zero persistence: it is a plateau,
not a trap. On 56 macroscopic minima (120 datasets, another seed) the bound is never
violated, 16 admit a profitable delete-insert move without relaxing the other centroids,
and for those the true persistence is a median **0.105** of the bound (quartiles
0.04-0.15): in 1-D sliding paths are much cheaper than deleting and re-inserting. The
cheapest profitable deletion is the lightest cluster in 94 % of the cases.

## 7. Probe 4: the MSE as a certificate for the distance to a measure

`probe4_dtm_bound.py`. 20,000 points in the plane (noisy circle, 5 % uniform outliers).
Distance to measure (DTM) on a 70 × 70 grid from all points, from k weighted k-means
centroids, and from k random points. Bound: `sqrt(MSE / m0)` (Chazal, Cohen-Steiner,
Mérigot 2011, with the assignment coupling).

| m0 | k | bound | sup error, weighted centroids | sup error, random subsample |
|---|---|---|---|---|
| 0.02 | 200 | 0.336 | 0.036 | 0.164 |
| 0.02 | 800 | 0.157 | 0.0067 | 0.055 |
| 0.02 | 3200 | 0.058 | 0.0009 | 0.047 |
| 0.005 | 800 | 0.314 | 0.011 | 0.274 |
| 0.005 | 3200 | 0.115 | 0.0017 | 0.201 |

The bound holds and is loose by a factor 4 to 70 over all the runs (k = 50 included);
weighted centroids are 4 to more than 100 times more accurate than a random subsample of
the same size.

## 8. What these probes do not show

- Nothing at scale, nothing in dimension above 1 for the landscape, nothing with the
  reference implementation or its GPU settings.
- k = 3 only: whether the escape threshold scales with the total thermal loss or with the
  thermal loss per degree of freedom (E_th / (k d)) is open, and it decides how the law
  extrapolates to k = 16,384.
  *Corrected 21 Nov:* the question was badly posed. The escape from a local trap depends
  on the window per cluster and on the local exit action, not on k (probe 7): replicating
  the data so that k goes from 3 to 48, with the batch growing in proportion, leaves the
  escape fraction at 0.48-0.50 while persistence / E_th falls 13-fold.
- The e-means paper's own ablation (DEEP, n = 10⁶, k = 16,384, 3 epochs) attributes most
  of the effect to revival (test MSE +2.24 % without it) and almost none to the cosine
  schedule (-0.06 %). The noise mechanism measured here may explain little of the gap
  to Lloyd at scale.
  *Corrected 21 Nov:* the second sentence does not follow. Removing the schedule leaves a
  constant step, which is still noisy; the paper has no variant without sampling noise.
  What the noise contributes at scale is open, and is the first experiment of
  `AT_SCALE_PLAN.md`.
- Probe 3A was designed after probe 2 had shown that most minima are microscopic and
  that its temperature grid was too coarse. Its threshold for "macroscopic" (0.1 % of the
  loss) and its (alpha, B) grid were set before it ran. Each probe was run once and no
  setting was changed after seeing its result. Seeds are in the scripts.

## 9. Reproduce

```
cd probes
python probe1_validate.py          # 6 s
python probe2_escape.py && python probe2_analyse.py     # 2 min
python probe3_collapse.py && python probe3_analyse.py   # 6 min
python probe4_dtm_bound.py         # needs scikit-learn
python probe5_delete_insert.py
python scaling_law_reading.py      # arithmetic on the published exponents
```
NumPy, SciPy and Matplotlib only (scikit-learn for probe 4). The `*_analysis.txt` files
hold the outputs of the stored runs.
