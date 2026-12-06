# Probe 11: Hartigan's weighting removes the starvation of probe 10 (toy)

*22 November 2026. The toy version of S-H (`AT_SCALE_PLAN.md`, entry of 22 Nov), specified by Davide.
Script `probes/probe11_hartigan.py` (committed before the run, dcd20e9); outputs
`results/2026-11-22_probe11_hartigan/` (`probe11_analysis.txt`, `probe11_results.json`). Every number below is in
`probe11_analysis.txt`.*

**[measured: one Gaussian blob, n0 = 2,000 points in R^d, k = 2, 300 runs per cell, the EMA update of
`probes/emeans_theory.py`]**. This is a toy: it says nothing yet about real embeddings (rule 7).

## Question and setup

Section 7.1 of `EXPLAINING_EMEANS.md` and section 1.5 of `bibliography/RELATED_WORK.md` give a reason for
starvation [derived]. A centroid that is the mean of m points of a cluster is, in expectation, farther from a fresh
point of that cluster by tr(Σ)/m in squared distance. So nearest-centroid assignment favours the better-averaged of
two centroids sharing a cluster. The favoured centroid then averages more points and wins more: a feedback that
starves the other one. Hartigan's factor removes the bias in expectation, since m/(m + 1)·|x − c|² has expectation
tr Σ whatever m. If the bias is what drives starvation, weighting the assignment cost by that factor should remove
starvation.

The setup is exactly that of probe 10 for d = 8, 32, 128: same data, starts, shuffles and seeds; constant step
α ∈ {0.5, 0.2}; batch B ∈ {8, 16, 64}; 100 updates; no revival. Three assignment rules see the same batches:

- **L**: nearest centroid.
- **H-eff**: argmin w_j |x − c_j|² with w_j = m_j/(m_j + 1). Here m_j = N_j²/Q_j is Kish's effective size of the
  weighted mean, with Q_j ← (1 − α)² Q_j + α² n_j tracked next to N_j, and a floor m_j ≥ 1. A starting centroid has
  m_j = 1; after the first update m_j is the number of points it received; at stationarity m_j = W p_j.
- **H-cnt**: the same with the decayed count N_j in place of m_j (floor 1). It over-corrects by (2 − α)/α.

Outcome, as in probe 10: the share of the blob held by the lighter centroid at the end, under nearest-centroid
assignment of the 2,000 points; "starved" means below 0.05.

## Result

Percentage of runs in which the lighter centroid ends starved (median final share in brackets):

| d | α | B | L (= probe 10) | H-eff | H-cnt |
|---|---|---|---|---|---|
| 8 | 0.5 / 0.2 | 8, 16, 64 | 0 % (0.42 to 0.49) | 0 % (0.44 to 0.49) | 0 % (0.45 to 0.49) |
| 32 | 0.5 | 8 | **100 %** (0.001) | 0 % (0.407) | 0 % (0.442) |
| 32 | 0.5 | 16 | **80.0 %** (0.001) | 0 % (0.448) | 0 % (0.460) |
| 32 | 0.5 | 64 | 3.7 % (0.474) | 0 % (0.478) | 0 % (0.483) |
| 32 | 0.2 | 8 | **58.3 %** (0.004) | 0 % (0.456) | 0 % (0.471) |
| 32 | 0.2 | 16 | 18.7 % (0.457) | 0 % (0.475) | 0 % (0.479) |
| 32 | 0.2 | 64 | 1.7 % (0.485) | 0 % (0.484) | 0 % (0.487) |
| 128 | 0.5 | 8 | **100 %** (0.001) | 1.7 % (0.339) | 0 % (0.441) |
| 128 | 0.5 | 16 | **100 %** (0.001) | 0 % (0.414) | 0 % (0.448) |
| 128 | 0.5 | 64 | **70.0 %** (0.001) | 0 % (0.471) | 0 % (0.480) |
| 128 | 0.2 | 8 | **100 %** (0.001) | 0 % (0.436) | 0.3 % (0.467) |
| 128 | 0.2 | 16 | **97.0 %** (0.001) | 0 % (0.463) | 0 % (0.480) |
| 128 | 0.2 | 64 | 13.7 % (0.473) | 0 % (0.486) | 0 % (0.490) |

- **Check:** L reproduces probe 10 in every cell (median share and starved fraction equal to the stored values).
- **P1 holds.** In the eight cells where L starves in at least half of the runs, H-eff starves in 0 % of the runs in
  seven and 1.7 % (5 of 300) in one; the limit was a fifth of L's.
- **P2 holds as evaluated:** H-cnt starves in at most 1 % of the runs in every cell. Read literally ("does not
  starve") it misses by one run, at d = 128, α = 0.2, B = 8.
- **Kill: not triggered.** In none of the six cells where L starves in 80 % or more does H-eff starve in half as many
  runs as L.

**The distributions.** Under L the final share is bimodal: the lighter centroid either starves or holds close to
half. Under H-eff it is unimodal. It is wide where the window per centroid is smallest: at d = 128, α = 0.5, B = 8
(window 12 points per centroid against D/π = 41), the quantiles 5 / 25 / 50 / 75 / 95 % are 0.12 / 0.23 / 0.34 /
0.43 / 0.49. It is narrow elsewhere. Under H-cnt it is the most concentrated near one half (same cell: 0.34 / 0.40 /
0.44 / 0.47 / 0.49), as an over-correction that favours the lighter centroid would make it.

## What this says, and what it does not

- On this toy, the bias of nearest-centroid assignment toward the better-averaged centroid is what drives
  starvation. Removing it in expectation, with the noise left unchanged, removes starvation in every cell.
  **[measured: toy]**
- The residual spread under H-eff at the smallest windows fits a share that drifts without bias under strong noise:
  the bias is gone but the noise remains. **[conjecture]**
- Why it matters at scale: the code tests of S1b (`FINDINGS_s1_starvation_2026-11-21.md` when written; the S1b
  docstring) suggest that on DEEP most of the starvation happens at the first update. There, the centroids that
  received 0 or 1 rows of the first batch are single data points facing neighbours that averaged several rows. With
  Kish's m these centroids get m = 1 and weight 1/2, the case H-eff corrects. S-H at scale tests this. **[derived;
  not measured at scale]**
- Not shown: anything about the loss, about revival, or about real embeddings.
