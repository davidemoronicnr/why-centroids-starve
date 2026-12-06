# Explaining e-means: experiments at scale (hand-off to Claude Code)

21 November 2026. Companion of `EXPLAINING_EMEANS.md`. Everything measured so far is on toys or
on synthetic data with k = 1,024, with my own re-implementation of the algorithm. This file says
what has to be run on real embeddings with the reference code, on which machine, in which order,
what each run decides, and what would make us drop the account.

## 1. Why the work moves to Claude Code now

The chat sandbox cannot install packages (no faiss, no PyTorch, hence no reference
implementation), has 2 CPU cores and no GPU, stops every command after 10 minutes and loses
background jobs between replies. The next steps need all of these. The toy-scale questions
that could be settled here have been settled.

## 2. Machines

Cost of one pass over the data (assignment of n points to k centroids in d = 96 dimensions,
`2 n k d` floating-point operations). Measured here: 33 GFLOP/s on the 2 cores of the sandbox
(matrix product plus argmin, float32). The other columns are estimates from that calibration
and from nominal throughputs, not measurements.

| Configuration | n | k | flop per epoch | sandbox (measured rate) | laptop CPU, 4 cores (~60 GFLOP/s) | laptop GPU, 4 GB (~2-3 TFLOP/s) | one A100 (~10 TFLOP/s) |
|---|---|---|---|---|---|---|---|
| reduced | 250,000 | 4,096 | 2.0e11 | 6 s | 3 s | 0.1 s | 0.02 s |
| paper's ablation | 1,000,000 | 16,384 | 3.1e12 | 95 s | 52 s | 1-1.5 s | 0.3 s |
| large | 10,000,000 | 65,536 | 1.3e14 | 64 min | 35 min | 45-60 s | 13 s |
| very large | 100,000,000 | 262,144 | 5.0e15 | 42 h | 23 h | 30-40 min | 8 min |

The reduced configuration has the same points per cluster (61) as the paper's ablation, and
the published laws then give the same operating point (4 points per cluster per batch, 45
updates in 3 epochs, peak step 0.36-0.37, window 18 points per cluster): see
`probes/laws_window_table.txt`.

**Laptop (4 GB GPU): development and the reduced configuration.** Memory, not speed, is the
limit: at n = 10^6, k = 16,384 the batch prescribed by the law is 65,536 points, and its
distance matrix against 16,384 centroids is 4.3 GB in float32. It fits only if the
assignment is done in chunks; whether the reference implementation chunks it is to be
checked. The reduced configuration needs 0.5 GB for a 32,768 × 4,096 block.

**DGX A100: every run that is reported.** One GPU is enough for n = 10^6 (the whole programme
below is of the order of 10-20 thousand epoch-equivalents, 1-2 hours on one A100). The eight
GPUs are for seeds in parallel and for n = 10^7 and 10^8.

**Measured on the laptop, 21 Nov, evening** (`results/2026-11-21_setup_checks/throughput.txt`
and `gpu_check.txt`). CPU, one pass at the reduced configuration: 116 to 133 GFLOP/s with
`faiss.knn` on 4 threads (88 to 115 on the default 8), about 50 with our NumPy product. GPU
(GeForce RTX 3050 Ti, 4 GB, visible inside WSL): the authors' `Emeans` selects its Triton
kernels; a whole run of T = 3 takes 0.2 s at the reduced configuration and 2.2 s at the
paper's ablation size, with 492 MiB of GPU memory, because the kernels never store the
B × k distance matrix. So memory is not the limit this section feared, for the authors' GPU
class. Our own NumPy code at n = 10⁶ stays slow on the laptop (about an hour per seed for the
fifteen variants of S0).

One repository, two profiles: `--profile reduced` (laptop) and `--profile full` (DGX). The
VS Code extension of Claude Code also runs in a Remote-SSH window, on the remote host
(https://code.claude.com/docs/en/vs-code and the voice-dictation page of the same docs, which
states that in Remote sessions "the extension runs on the remote host"). That requires the
DGX to reach the Anthropic API; if it cannot, develop on the laptop and launch the full
profile on the DGX by ssh.

**Windows or WSL on the laptop (added 21 Nov, afternoon).** Plain Windows is enough to
start. Claude Code runs natively on Windows (Git for Windows is recommended, so that it has
a Bash tool; without it it uses PowerShell). `pip install faiss-cpu` gives the authors' CPU
class `NumpyEmeans`, which is the reference for step S0, and faiss-cpu has Windows builds.
PyTorch with CUDA also runs on Windows, for our own GPU code. WSL 2 is needed only to run
the authors' fast GPU path on the laptop: their GPU class goes through PyTorch with Triton
kernels, Triton comes with the Linux CUDA builds of PyTorch, and without it the class falls
back to plain PyTorch, which is much slower. With WSL the repository should live in the
Linux filesystem, not in the private copy. The DGX is Linux in any case.
(Sources: https://code.claude.com/docs/en/setup ; https://code.claude.com/docs/en/desktop-wsl ;
https://braindetox.kr/en/posts/e_means_fast_kmeans.html, a secondary account of the faiss
user guide, to be checked against `contrib/e_means` itself.)

**Decision (21 Nov, 14:40): WSL 2,** for Davide's own reasons. The working copy is
`~/emeans_fm_tda` in the Linux filesystem. The private copy stays as the copy that his
other devices and the chat can read; files move between the two only by fixed
commands. In WSL the Linux builds of faiss-cpu and PyTorch apply, so the authors' GPU
class can be tried on the laptop. To be checked at the first session: whether the laptop GPU
is visible inside WSL (`nvidia-smi`), and whether the Triton path runs on a 4 GB card.

## 3. Set-up (first session in Code)

1. Make `emeans_fm_tda/` (the working copy in WSL) a git repository: results in `results/`,
   one dated folder per run, never overwrite a stored result; `data/`, `.venv/` and
   `__pycache__/` in `.gitignore`.
2. Environment: Python 3.11, NumPy, SciPy, Matplotlib, PyTorch with CUDA, and faiss 1.16.0
   or later: the release of 10 November 2026 packages e-means (reported by
   https://www.unite.ai/?p=512250; I have not seen the release notes). `pip install faiss-cpu`
   is enough, also for GPU runs, because the GPU path goes through PyTorch and does not call
   faiss. Classes of `faiss.contrib.e_means`, as two secondary accounts describe them, to be
   confirmed against the user guide in `contrib/e_means` of the repository: `NumpyEmeans`
   (CPU, NumPy arrays); `Emeans` (tensors already on the GPU; assignment by Triton kernels on
   recent NVIDIA GPUs, CuTe on H100/H200, plain PyTorch otherwise);
   `EmeansShardedCentroids`; `QuantizedEmeans`. The names `TorchEmeans` and `TorchEmeansIVF`
   that an earlier version of this file gave came from my reading of the blog and are not
   confirmed.
3. Data: DEEP1M and SIFT1M as the paper uses them (its Appendix K describes the data).
   Hold out a test set as the paper does.
4. Run `probes/test_theory.py` (library checks) and `at_scale/emeans_np.py` (smoke test).

### 3a. State of the set-up (21 Nov, evening; written in Claude Code)

All four steps are done on the laptop; details and what differed in
`FINDINGS_s0_reference_2026-11-21.md`, section 1.

1. Repository: commit 8603496 is the folder as received.
2. Environment: Python 3.12.3 (not 3.11: it is the only one Ubuntu 24.04 provides, and nothing
   depends on the difference), NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, faiss-cpu 1.16.0,
   PyTorch 2.15.0 with Triton 3.9.0. faiss-cpu 1.16.0 does contain `faiss.contrib.e_means`.
   Its classes, read in its `__init__.py`: `NumpyEmeans`, `Emeans`, `QuantizedEmeans`,
   `DistributedEmeans`, `DistributedNumpyEmeans`, `EmeansShardedCentroids`,
   `EmeansShardedCentroidsIVF`. There is no `TorchEmeans`.
3. Data: the paper describes its data sets in Appendix A, not K. The rows and the split are
   fixed by the authors' scripts (`benchs/e_means/paper_data.py` in the faiss repository):
   DEEP* 1M is the first 10⁶ rows of Deep1B, the test set is half of the next 10,000 rows.
   `at_scale/deep_data.py` loads them; the file in `data/` matches the authors' fingerprints.
   SIFT is not downloaded: the scripts define it at 10M and 100M only, and the rescaling of
   the paper's "SIFT 1M" row has to be identified first.
4. Both checks pass; `probes/test_theory.py` reproduces its stored output byte for byte.

## 4. Experiments, in order

Each has its prediction written now. Five seeds unless stated; the same starts for every
variant; train and test loss; settings fixed before the run and written in the script.

**Before S1: read PISCES** (https://huggingface.co/Nabidnur/PISCES; a technical report of
2026 by one author, found on 21 Nov and seen only through its summary page). It changes the
revival step of e-means: the two children are placed along the donor's principal axis at
`c ± sqrt(2 λ1/π) u1`, the donor is the cluster with the largest `N λ1`, and assignment is
sparse. It reports a test loss 0.27-0.28 % below e-means at 3 and 5 epochs on DEEP1M with
k = 16,384, about twice as many re-seeded clusters, and almost no starved clusters; it runs
on CPU with a subclass of `NumpyEmeans` that reproduces the reference bit for bit when its
options are off. So starved clusters under e-means are already reported. By that summary
the report does not analyse why they starve (duplicates, dimension, sampling noise), which
is the claim of section 7 of `EXPLAINING_EMEANS.md`: check this on the report itself before
spending DGX time. Its displacement `sqrt(2 λ1/π)` is the two-way split displacement of our
section 7.1. Its set-up is also a model for S0-S3 on CPU.
*Done on 21 Nov, evening, on the report's source: it does not analyse why clusters starve
(`FINDINGS_s0_reference_2026-11-21.md`, section 4).*

**S0. Is our implementation the published algorithm?** `at_scale/emeans_np.py` against
`NumpyEmeans` of `faiss.contrib.e_means` on the reduced configuration and on DEEP1M: final
loss within 0.3 % on average. Reproduce one row of the paper's ablation (DEEP, n = 10^6, k = 16,384, T = 3):
no revival +2.24 % test MSE; and its count of dead clusters without revival (4,313 of
16,384). *If this fails, nothing below is interpretable: fix the re-implementation first.*
*State on 21 Nov, evening: holds at the reduced configuration (ours within 0.05 to 0.15 % of
`NumpyEmeans`; `FINDINGS_s0_reference_2026-11-21.md`, section 3). The reduced configuration
gives the paper's ablation numbers (+2.0 % test MSE and 28 % of the clusters under ten points
without revival).*
*Later the same evening, on the laptop GPU with the authors' GPU class, 30 seeds (findings,
section 7): the row is reproduced, +2.27 % test MSE without revival against the paper's
+2.24 %, and the levels of Table 1 within 0.1 %. The count is not: 5,134 clusters under ten
rows (31.3 %), not 4,313, at T = 3, 4 and 5 alike. The paper's Table 14 and Table 1 give
different test errors for the run without revival, and the library agrees with Table 1. S0 is
closed.*
*Settings of the library (entry of 22 Nov).* faiss 1.16.0 does not have the paper's defaults.
PR 5854, in release 1.16.0 (published 10 Nov; the release notes list it), makes the default
batch law "auto", which picks the "quality" batch (eight times smaller) at d ≤ 16, and turns
revival off at d ≤ 2. PR 5915 (open on 22 Nov) would make removal-cost revival the default,
selected by `unused_threshold=None` (by `bibliography/RELATED_WORK.md`, section 1.1, secondary).
Checked in the installed source (`results/2026-11-22_faiss_api_check/check.txt`):
- classes `NumpyEmeans` (CPU) and `Emeans` (PyTorch); also `QuantizedEmeans`, `DistributedEmeans`,
  `DistributedNumpyEmeans`, `EmeansShardedCentroids`, `EmeansShardedCentroidsIVF`;
- parameters `batch_law` ("auto", "throughput", "quality") and the keyword-only
  `unused_threshold`; in 1.16.0, None means 0.1, or 0 at d ≤ 2; no cost-based revival in 1.16.0;
- installation: faiss-cpu 1.16.0 from the PyPI wheel, not built from source, so there is no
  commit to record.
From now on every script passes explicitly the values that reproduce the paper:
`batch_law="throughput"` for n ≤ 2 × 10⁶ (the paper's batch divided by 8, `"quality"`, above);
`unused_threshold=0.1` with revival and `0` without. The other choices of the paper are
constants of the library that cannot be passed: initial mass 2⁻¹⁶ for 10⁻¹⁰, split perturbation
10⁻⁴ for 2⁻⁷, the last partial batch kept, the coefficients of the laws to 4-6 digits. S0
measured that none of them moves the loss by more than 0.1 % (`FINDINGS_s0_reference_2026-11-21.md`,
section 3.3). The runs of S0 passed `batch_law="throughput"`, and for revival
`unused_threshold=None`, which in 1.16.0 at d = 96 is 0.1. `s0_compare.py`, `s0_paper_row.py`
and `gpu_check.py` now pass 0.1 explicitly; their behaviour in 1.16.0 is unchanged. Every result
folder records the faiss version: in the `meta.json` of each run, and in an `environment.txt`.

**S1. Starvation on real embeddings (the central claim).** Run the update without revival.
Along the run and at the end, count the clusters whose true share of the data is below 5 % of
the mean. Vary the peak window per cluster by a factor 16 around the law's value (through α0 at
fixed B, and through B at fixed α0). Controls: Lloyd, and the same schedule on the full data
(no noise).
*Prediction:* a large starved fraction at the law's window (the paper's dead-cluster count is
26 % of the clusters), none without noise, falling to zero when the window per cluster exceeds
one to two times the local effective dimension (S4).
*Kill:* no starvation at the law's window with the reference code.
*Note of 21 Nov, evening: S0 gave the first part as a by-product. With the authors' code and
no revival, 25 % of the clusters are below 5 % of the mean size at the reduced configuration,
against 0.2 % for Lloyd from the same starts. The no-noise control and the window sweep are
not done.*
*Run on 21-22 Nov through the authors' GPU class (`at_scale/s1_starvation.py`, predictions P1-P7
in its docstring); results in `FINDINGS_s1_starvation_2026-11-21.md`.*
*Outcome (22 Nov). P1-P6 hold: 28.7 % of the clusters starved without revival, 0.45 % on the
full data (Lloyd's level). 22.6 % are starved after the first update. P7 fails: the starved
fraction never falls below the damage of the first update, whatever the window.*

**S1b. The cold start (added 21 Nov, night).** S1's code test and its first seed showed most of
the starvation appearing at the first update, while the EMA masses are near zero. S1b tests
this reading, with predictions A1-A5 in `at_scale/s1b_cold_start.py`:
- per cluster, the first-batch count against starvation;
- masses started at their stationary value (warm), and one Lloyd step plus stationary masses
  (warm_lloyd);
- the window sweep of S1 without the cold start.
Kill of the reading: warm_lloyd leaves more than a third of the starvation.
*Outcome (22 Nov). A1-A5 hold.
- Clusters that received 0 or 1 row in the first batch end starved in 83 % and 71 % of cases;
  those that received 6 or more, in 0.1 %.
- warm_lloyd leaves 8.7 %, 0.30 of the starvation.
- Without the cold start, starvation crosses 1 % at 55-56 rows per cluster on both paths.*

**S2. Anatomy of revival.** For every revived cluster, on the full data at that moment: true
share, exact cost of deleting it, whether its nearest neighbour centroid is closer than the
cluster radius (a duplicate). Same for a noise-free run with revival threshold 0.1 and 0.3.
*Prediction (from probe 9b):* with mini-batches the deleted clusters hold a few per cent of
the mean share and cost almost nothing to delete; without noise the rule at 0.1 hardly fires
and at 0.3 deletes real clusters at a cost that cancels the gain.
*Run on 22 Nov at the paper's setting (`at_scale/s2_revival_anatomy.py`, Q1-Q5;
`FINDINGS_s2_sh_2026-11-22.md`).*
- 73 % of the revivals come at update 5; 87 % of the clusters revived there received at most
  one row in the first batch (Q5 holds).
- The revived clusters hold a median of 2 rows. They cost 2.5 times less to delete than the
  noise-free deletions at τ = 0.3, not ten times less (Q1 fails).
- Without noise revival fires 2.7 % as often, and τ = 0.3 gains 0.12 % (Q2 and Q3 fail
  narrowly).
- Children starve again in 2 % of the splits (Q4 fails, kill).
- The plan's duplicate criterion does not discriminate on DEEP.

**S3. The 2 × 2 table.** {mini-batches, full data} × {revival, no revival}, T = 3 and 5, plus
independent batches. Loss relative to Lloyd at 25 epochs, and after 20 further Lloyd epochs.
*Prediction:* only mini-batches with revival beat Lloyd by more than a fraction of a per
cent (probe 9: -3.8 % against -0.1 %, -0.1 % and +0.3 % on a synthetic mixture).
*Kill:* the noise-free variant with revival matches the full algorithm.
*Note of 21 Nov, evening: on DEEP at the reduced configuration the full algorithm ends only
0.3 % below Lloyd at 25 iterations, so "beat Lloyd by more than a fraction of a per cent"
cannot be the test on these embeddings. The prediction has to be reworded before S3 is run
(findings, section 3.6).*
*Outcome (22 Nov, night; reworded predictions 1-6 in `at_scale/s3_table.py`, five seeds, T = 3 and 5;
`FINDINGS_s3_sh_paper_2026-11-22.md`, section 3).* The kill is not triggered: full data with revival ends
0.77 % (T = 3) and 1.19 % (T = 5) above the full algorithm in train MSE.
- Only mini-batches with revival end below Lloyd, by 0.39 % and 1.03 % (prediction 1 holds), and they stay
  below after 20 more Lloyd iterations (prediction 2 holds).
- Independent batches end above Lloyd (prediction 3 fails).
- The arm without the cold start gains as much as the full algorithm or more (0.47 % at T = 3, ratio 1.19): the
  gain does not need the cold start.
- The arm with Hartigan's rule gains most (0.72 % and 1.28 % in train MSE). Its test MSE is lower than e-means'
  by 0.12 %, beyond the 0.1 % of prediction 6, which therefore fails in the favourable direction.

**S4. Local effective dimension.** Participation ratio `(tr Σ)² / tr Σ²` of the within-cluster
covariance, for clusters of at least 200 points at k = 1,024 to 16,384, on DEEP1M and SIFT1M.
Synthetic control: mixtures whose components have participation ratio 2 to 64.
*Prediction:* the window at which starvation sets in (S1) is 1 to 2 times this number (probe
10b). This is also the quantity the paper says its laws lack ("local intrinsic dimension").
*Measurement part run on 22 Nov (`at_scale/s4_effective_dimension.py`: estimator chosen by a
rule fixed before the run, validated on synthetic clusters of known D); SIFT not done. The
synthetic control of the starvation window is not done.*
*Outcome (22 Nov). The validated estimators give D ≈ 40-44 at k = 1,024 to 16,384. The rule
fell back to the plugin estimator, which gives D = 31 by the rule as written (the code printed
23, by a bug; findings, section 4). S1b's critical window lies between D and 2 D under both
readings.*

**S5. Reheating a Lloyd solution.** Start from Lloyd at 25 epochs; run the update at a constant
window for one to three epochs, with and without revival; finalise; plot the loss against the
window. *Prediction:* a gain only with revival and only below the starvation window; without
revival nothing beyond a fraction of a per cent (thermal hopping alone has little capacity at
these run lengths: `probes/laws_window_table.txt`).

**S6. Is the window the variable?** Change α0 by factors 1/4 to 4 at the law's B, and B by
factors 1/4 to 4 with α0 re-derived to keep the window fixed. *Prediction:* the final loss
depends on (α0, B) mostly through the peak window and the number of updates.
*Note of 21 Nov, night (exploratory, findings 7.4): the paper's batch divided by 8, which the
laws give the same peak window per cluster (17.5 against 18.2 points) and eight times the
updates, leaves 48 % of the clusters starved without revival instead of 31 %. The number of
updates matters a great deal for starvation.*

**S7. Locality in k.** k = 4,096, 16,384, 65,536, 262,144 at 61 points per cluster (the last
two on the DGX). *Prediction:* starved fraction and gain over Lloyd independent of k.
*Note of 21 Nov, night (exploratory, findings 7.4): with the authors' GPU class, 30 seeds and
no revival, the fraction of clusters under ten rows is 29.1 % at k = 4,096 and 31.3 % at
k = 16,384, and the ranges over the seeds do not overlap. Close, not independent.*

**S8-S10, optional.** (S8) Mean-squared displacement of the cluster means against the lag
along a run: diffusive or ballistic; it discriminates the two accounts of the exponent 0.54 of
the window law. (S9) The learning rate at which SGD collapses against the largest cluster
share in a batch: predicted `η_crit ≈ 1 / max_j p_j`. (S10) The blog's four toy layouts with
the authors' numbers, which are not on the page: ask them or find the playground's source,
then rerun probes 8 and 8b.

**Later, towards the foundation-model work.** Revival deletes clusters that are really small
(probe 8d: below 10 % of the mean share, the only centroid of a small blob is removed in 45 %
of runs). On class-imbalanced embeddings this is a prior against rare modes: measure it on a
Zipf mixture at scale and on the SAR embeddings before using e-means codebooks there.

### 4b. Entries of 22 November (written before any run of them at scale)

These follow `bibliography/RELATED_WORK.md`, sections 1.5 and 5, as asked by Davide on 22 Nov.

**S-H. The Hartigan control.**
*Written after probe 11, the toy version (`FINDINGS_probe11_hartigan_2026-11-22.md`), and before
any run at scale.*

*Question.* On DEEP, is starvation driven by the bias of nearest-centroid assignment toward the
better-averaged centroid (RELATED_WORK 1.5)? A centroid that averages m points is farther from a
fresh point by tr Σ/m in squared distance; m/(m + 1)|x − c|² has expectation tr Σ whatever m.

*Rule H.* The e-means update with assignment cost w_j |x − c_j|².
- w_j = m_j/(m_j + 1), where m_j = N_j²/Q_j is Kish's effective size of the weighted mean behind
  c_j, floored at m_j ≥ 1.
- Q_j ← (1 − α_t)² Q_j + α_t² n_j is updated with N_j at every update, from Q_j(0) = N_j(0)²: a
  starting centroid is one point.
- At a revival, the donor and the child each get Q_donor/4 together with N_donor/2. The donor's
  m_j is unchanged and the child inherits it, its position being the donor's average.
- Rule L is the same update with w_j = 1 (nearest centroid). At stationarity
  m_j = ((2 − α)/α) N_j = W p_j (RELATED_WORK 5.2). After the first update m_j is the number of
  rows the centroid received, so H weights the single-row centroids of S1b's cold start by 1/2.

*Settings.*
- Data and schedule: DEEP* 1M, k = 16,384, T = 3, the fitted recipe (B = 65,536, α0 = 0.3609,
  48 updates).
- The library's choices: last partial batch kept, initial mass 2⁻¹⁶, δ = 10⁻⁴, mass-based
  revival at τ = 0.1 checked every 5 updates.
- Seeds 1 to 10. Starts and shuffles of `NumpyEmeans` for each seed, identical for every variant.
- Variants: L and H, each with and without revival; Lloyd at 25 iterations from the same starts
  as reference. A first pass at the reduced configuration (n = 250,000, k = 4,096), then the
  paper's setting.

*Implementation.* `at_scale/emeans_np.py`, which S0 validated against `NumpyEmeans` at the
reduced configuration (criteria C1 and C2b). It gets a new switch for the assignment rule, with
the default unchanged and the smoke test rerun to show it. The weighted rule needs our own
assignment, the argmin of w_j(|x|² + |c_j|² − 2 x·c_j), because `faiss.knn` cannot weight.
Measured rates give about 15 s per run at the reduced configuration and 4 min at the paper's,
on the laptop CPU. The S1 route (the authors' GPU class driven with our statistics) would take
seconds per run; to decide with Davide.

*Outcomes.*
- Starved fraction along the run, as in S1.
- Revivals at each check, the share of revived clusters that are duplicates (S2 criterion), and
  the first-batch count of the revived clusters.
- Train and test MSE against Lloyd at 25 iterations, and after 20 further Lloyd iterations.
- The split-merge audit defined under S3 below.

*Predictions.*
1. Without revival, H leaves at most a fifth of L's starved fraction at the end. L leaves 28 % at
   the paper's setting with the authors' code.
2. With revival, H fires at most a third as many revivals as L (L: about 6,900 per run, 42 % of k).
3. The cost of removing revival (train MSE without against with) is at most a third of L's
   (L: +3.0 %).
4. No prediction on the sign of the loss of H against L with revival: Hartigan's rule may lower
   the loss through its smaller set of fixed points. The test is the decomposition, not the
   total (RELATED_WORK 5.2).

*Kill.* H without revival starves at least half as much as L: then the bias is not the driver
of starvation on DEEP.

*Outcome of the reduced pass (22 Nov; `FINDINGS_s2_sh_2026-11-22.md`).* Predictions 1-3 hold and
the kill is not triggered.
- H leaves no starved cluster without revival (L: 26.4 %).
- With revival on, H fires 2 revivals per run instead of 1,620.
- Removing revival costs H +0.001 % of train MSE, against +2.9 % for L.
- H's train MSE is 0.30 % below e-means'; its test MSE is level.

*Outcome at the paper's setting (22 Nov, through the authors' GPU class, ten seeds;
`FINDINGS_s3_sh_paper_2026-11-22.md`).* Predictions 1-3 hold and the kill is not triggered.
- H leaves 0 % starved without revival (L: 28.7 %).
- H fires 14 revivals per run instead of 6,877.
- Removing revival costs H +0.001 %, against +3.0 % for L.
- Prediction 5 fails in the favourable direction: H is below e-means in train (−0.33 %) and in
  test (−0.14 %) MSE in every seed.
- The audit leaves 318 beneficial moves for H, 782 for e-means and 995 for Lloyd.

**S-N. A negative control (optional).**
*Data.* Covertype (581,012 × 54), KDD Cup 99 (the 10 % file, 494,021 rows) and Shuttle
(58,000 × 9): the data sets on which Weiss (2026a) reports that revival hurts (RELATED_WORK 1.1
and 5.3).

*Settings.*
- Features standardised to zero mean and unit variance. For KDD Cup 99, the encoding of its
  three categorical features as in Weiss (2026a), to be read in full first; if it is not
  stated, the numerical features only.
- k and the number of epochs as in Weiss (2026a), if stated; otherwise k = 4√n and T = 2 and 3.
- The authors' class with `batch_law="throughput"`; `unused_threshold` 0.1 and 0; seeds 1 to 5.

*Outcomes.* D of the clusters of Lloyd's solution (S4 estimator); starved fraction without
revival (S1 protocol); share of revived clusters that are duplicates (S2 criterion); loss against
Lloyd at 25 iterations, with and without revival.

*Prediction.* D below 8 on the three data sets; starved fraction without revival below 2 %; at
most a third of the revived clusters duplicates; the run without revival ends below the run with
it, as Weiss reports.

*Kill* (of "the effective dimension decides"): more than 10 % of the clusters starved without
revival on a data set whose D is below 8.

Needs three downloads from the UCI repository; not run before Davide agrees.

**S2, addition: children that starve again.**
*Measurement.* For every split, whether either child starves again within one window after the
split. The children are the donor after halving and the revived cluster; "one window" is the
next ⌈(2 − α_t)/α_t⌉ updates (5 at α = 0.36). Two criteria, both reported:
- the child holds less than 5 % of the mean size in an exact assignment of all rows at one of
  those updates;
- its mass N_j is again below the revival threshold.
Outcome: the fraction of splits with a child that starves again, by the time of the split.
*Prediction* (RELATED_WORK 5.4): with the library's near-coincident children (δ = 10⁻⁴), at least
a fifth of the splits. With children at the Gaussian half-means along the donor's top principal
axis, c ± sqrt(2λ1/π) u1, as in PISCES and PR 5915, at most a twentieth. Faiss 1.16.0 does not
have that split; it is a variant to implement.
*Kill:* fewer than a twentieth of the splits with the library's split. Then the near-coincidence
of children does not cause repeated revivals.

**S3, addition: the split-merge audit as an outcome.**
*Definitions.* For a final codebook c_1, …, c_k on the n training rows, let a(x) be the nearest
and b(x) the second-nearest centroid of row x (exact assignment).
- Deletion cost of cluster t: Δ⁻_t = Σ over a(x) = t of (|x − c_b(x)|² − |x − c_t|²). This is the
  exact increase of the SSE when c_t is removed: its rows go to their runner-up, and no other row
  changes.
- Split gain of cluster j: Δ⁺_j = SSE_j − SSE'_j. SSE_j is the sum of squared distances of j's
  rows to c_j; SSE'_j is the same after a 2-means on j's rows alone, ten Lloyd iterations started
  at c_j ± sqrt(2λ1/π) u1, with λ1, u1 the top eigenpair of the cluster's covariance (exact).
  With the other rows held fixed, Δ⁺_j is the exact gain of that local move. It is a lower bound
  on the gain of the move, since rows of other clusters may then move to a child.
- Number of beneficial split-merge moves: sort the deletion costs increasingly,
  Δ⁻_(1) ≤ Δ⁻_(2) ≤ …, and the split gains decreasingly, Δ⁺_(1) ≥ Δ⁺_(2) ≥ …. The count is
  r = #{i : Δ⁺_(i) > Δ⁻_(i)}, which is well defined because the two sequences cross once. A cluster
  that appears among the first r of both lists is counted once; how many do is reported.
- Also reported: the first-order gain Σ over i ≤ r of (Δ⁺_(i) − Δ⁻_(i)), as a fraction of the SSE.
- To compare with PISCES's count (282 moves for e-means, DEEP 1M, k = 16,384, 3 epochs, one
  seed; RELATED_WORK 1.1), also r_P, computed with their procedure (`swap_audit` in
  `benchmarks/mechanism_analysis.py` of the PISCES repository, commit c09a3f48, read on 22 Nov):
  - gain (2/π) Σ p², with p the projection of a cluster's residuals on its top axis estimated by
    five power iterations;
  - greedy pairing of the largest gains with the smallest deletion costs, each cluster used once;
  - a cluster that would receive rows of a deleted cluster (a runner-up of one of its rows) is
    blocked from later moves;
  - moves are counted while the gain exceeds the cost.
- Moves interact: deleting t can change the split of j. So r is a first-order count, not a
  sequence of executable moves.

*Prediction.* Mini-batches with revival leave at most half as many beneficial moves as Lloyd at
25 iterations. The two noise-free variants leave as many as Lloyd, within a factor 1.5.
Mini-batches without revival leave at least as many as they have starved clusters, each of which
can be deleted at almost no cost.
*Kill:* mini-batches with revival leave as many beneficial moves as Lloyd, within a factor 1.5.
Then revival does not remove residual spurious structure.
*Outcome (22 Nov, night; S3, five seeds).* Lloyd at 25 iterations leaves r = 997.
- At T = 3 the prediction fails and the kill is triggered: mini-batches with revival leave 770.
- At T = 5 the prediction holds: they leave 456, the full-data cells 1,018 and 1,105, and the run without
  revival 5,314 against its 4,932 starved clusters.
- H leaves the fewest: 331 and 183.

### 4c. Entries of the session of 22-23 November (Davide's brief; written before the runs)

Settings, predictions and decision rules are in the docstring of each script, committed before
its code test; only a summary is given here.

- **Block 2: what in H does the work** (`at_scale/sh_decompose.py`).
  - Arms: L and H as in S-H; h-means' rule with and without revival; the decayed count as size;
    H only until update 5 or 16; Hartigan's exact algorithm (25 and 3 passes); Lloyd 25; the
    library's Triton path as the timing reference.
  - Decision rules DR1-DR3.
  - Test MSE also on an auxiliary set: rows 1,010,000-1,109,999 of the same Deep1B file
    (`deep_data.load_aux`, SHA-256 recorded), downloaded on 22 Nov with Davide's agreement.
  - *Outcome (23 Nov, night; 95 runs; `FINDINGS_sh_decompose_2026-11-23.md`).*
    - DR1: h-means' rule without revival ends with 0.64 % starved, against 28.66 %. So the specific size is not what
      removes starvation; Kish's m is the fastest (0.12 % after update 4).
    - DR2: Hartigan's exact rule with 25 passes gains 1.67 % over Lloyd, more than H's 0.71 %. DR2b: with 3 passes it
      gains 0.17 %, less than half of H's.
    - DR3: H only until update 5 ends above e-means, and starvation returns (4.0 %). Until update 16 it keeps 0.70 of
      the gain.
    - The decayed count, and h-means' rule with revival, end below H in test MSE though above it in train.
    - Runs with revival are not repeatable bit for bit on the GPU: within 0.013 % in train and 0.27 % in test per
      seed (`results/2026-11-23_repeatability/`).
- **Block 3: external baselines on the CPU** (`at_scale/baselines_cpu.py`), predictions P1-P4.
  - Methods: Faiss k-means (25 iterations), the library's `NumpyEmeans`, PISCES
    (huggingface.co/Nabidnur/PISCES at commit c09a3f48, default configuration) and h-means
    (github.com/heldernoid/hmeans at commit f7a11428, defaults).
  - Faiss k-means, `NumpyEmeans` and PISCES start from the starts of S-H; h-means builds its own.
  - *Outcome (22 Nov, five seeds; `FINDINGS_baselines_cpu_2026-11-22.md`).* P1, P3 and P4 hold; P2 fails
    narrowly (test, −0.109 % against a 0.1 % band; train agrees to 0.001 %).
    - Faiss k-means equals our Lloyd within 0.005 % in train MSE.
    - PISCES is 0.28 % below e-means in test MSE, as it reports.
    - h-means is 0.48 % below e-means in train MSE, with no test gain.
    - Against H (S-H), PISCES is level in train and 0.19 % lower in test.
- **S-N, made specific** (`at_scale/uci_data.py`, `at_scale/sn_negative.py`).
  - Data prepared as Weiss (2026a, Section 5) describes:
    - duplicate rows removed, features standardised, KDD's three symbolic features one-hot;
    - 20,000 rows held out, 10,000 of them the test set.
  - UCI's archive holds only dangling links for the KDD 10 % file. It was taken from
    scikit-learn's mirror; its SHA-256 equals the one scikit-learn publishes.
  - k as in Weiss's Table 2 (256, 1,024, 4,096; Shuttle 256 and 1,024); T = 2, the epochs of
    that table.
  - Arms: L and H, each with and without revival, on the code path of S-H, plus Lloyd 25. The H
    arms were added at Davide's request.
  - The plan's predictions became N1-N4 and the kill, stated per configuration. N5-N7 are new, for
    H.
  - N3 is read only where the duplicate criterion discriminates: it did not on DEEP (S2).
- **Block 4 (SIFT1M and GloVe) is skipped:** Davide did not allow the two downloads (22 Nov).
- **Block 5: the window law on mixtures of known D** (`at_scale/s4_synthetic_window.py`).
  - D = 2-64; two centroids per component; the start without the cold start.
  - Predictions W1 and W2 (W_c between D and 2 D) and a kill. It runs only if GPU time is left.
  - *Outcome (23 Nov, night; 162 runs; `FINDINGS_s4_synthetic_window_2026-11-23.md`; synthetic).*
    - Nothing starves for D ≤ 8 at any window, and almost nothing at D = 16.
    - W_c = 17.7 at D = 32 and 57.3 at D = 64, so 0.55 D and 0.90 D.
    - W2 fails at every D, and W1 fails at D = 32. The kill is not triggered: W_c(64) / W_c(4) ≥ 57.

### 4d. The DGX A100: draft of 22 November, night (for Davide's decision; nothing has run there)

*Davide's decision, 22 Nov at about 23:40:*
- D0-D2 are approved as drafted below.
- The two-GPU limit is per project: another project, under the same account, has its own.
- The extra training rows from 1,110,000 onwards are approved.
- D3 waits for D2 and his OK.
- First comes the code test of `at_scale/dgx_scale.py` on the DGX.

*What ran, 23 Nov, night (`FINDINGS_dgx_2026-11-23.md`):*
- **Code test** (02:47). The ten runs were fine. Runs with revival are not repeatable bit for bit. Before D0 two
  things were added, disclosed in the docstring and not yet seen by Davide: R3' (train and auxiliary rows only) and a
  rule for when the cause of a failed R3 counts as found.
- **D0** (03:44). Train MSE within 0.011 % of the laptop's, and the fingerprints match. But the A100 draws different
  starts, and the library's Triton path fails (no `Python.h` on the DGX). So D0 fails on that criterion. D1's arms do
  not use Triton.
- **D1** (03:51-04:05, two GPUs, the laptop's starts).
  - R1 holds (28.68 %) and R2 holds.
  - R3 fails only on H_norev's test MSE on the paper's 5,000 rows (+0.109 %). Train and auxiliary rows agree within
    0.013 % and 0.037 %.
  - R3' holds, so by the added rule D2 started.
- **D2** (04:08-04:36, two GPUs, k = 65,536). L1-L4 hold and the kill is not triggered.
  - L without revival starves 30.09 % (28.68 % at k = 16,384), and H none.
  - e-means' gain over Lloyd is 0.393 % (0.387 %).
  - H is below e-means by 0.360 % in train and 0.107 % on the auxiliary rows.
- **D3 estimate** from D2's times: about 5.4 GPU-hours, about 3.5 hours on two GPUs. Davide approved it on 23 Nov
  morning.
- **D3** (23 Nov, 16:05-19:34, two GPUs, k = 262,144, 3 seeds; 5.3 GPU-hours). L1-L4 hold and the kill is not
  triggered.
  - L without revival starves 30.95 %, and H 0.001 %.
  - e-means' gain over Lloyd is 0.389 %.
  - H is below e-means by 0.404 % in train and 0.123 % on the auxiliary rows.
  - Across k = 16,384, 65,536 and 262,144: `results/2026-11-23_dgx_across_k/analysis.txt`.

Purpose. Runs at n = 10⁶ on the laptop remain reportable, with the machine named (Davide's decisions of 21 and 22
Nov). The DGX is for two things:
- what does not fit on the laptop (4 GB of GPU memory, 6.8 GB of RAM): S7 at k = 65,536 and 262,144 (D2, D3);
- one check that the central results do not depend on the machine (D1).

Davide's go-ahead of 22 Nov, night:
- access by ssh from the laptop: `ssh dgx`, the alias in `~/.ssh/config` for `<dgx login>`,
  with a key and the CNR VPN on;
- the machine's rules, on the ISTI wiki;
- his own limits: **at most two GPUs at a time unless he says otherwise; data downloaded directly on the DGX.**

The reconnaissance (read-only commands) is in `results/2026-11-22_dgx_reconnaissance/`.

**The machine** [measured, 22 Nov at 23:14, `machine.txt`].
- `dgx`: Ubuntu 24.04.5, eight A100-SXM4-40GB, driver 580.196.07 (CUDA 13.0), 256 logical CPUs, 1 TB of RAM,
  11 TB free on `/raid` (which holds the homes).
- Python 3.12.3, as on the laptop, with `venv`. huggingface.co and pypi.org are reachable.
- No scheduler: programs run on the machine directly or in Podman containers. The SLURM section of the wiki is about
  another cluster.
- At 23:14 another user's training job held all eight GPUs (68-76 % utilisation); the load average was about 210.

**Rules** (the wiki page, copy in the folder, and Davide's).
- No interactive jobs or services kept running (Jupyter, HTTP servers): they may be killed at any time.
- No resource taken whole for long: GPU, CPU, RAM or disk.
- Only the GPUs needed are made visible.
- The storage, homes included, is not redundant. Results are copied at once to safe storage, verified, and deleted
  from the DGX; only data that can be fetched again are kept there.
- Davide: at most two GPUs at a time, counting all our concurrent processes; data fetched on the DGX itself.

**Availability** [measured, `gpu_availability.txt`].
- Source: the GPU log of another project, 21 Nov 15:50 to 22 Nov 23:13 (1,855 minutes).
- At least two GPUs were free in 27.5 % of the minutes. They came in blocks of one to four hours (on 22 Nov about
  04:30-07:30, 12:00-16:15 and 21:00-22:15); the rest of the time no GPU was free.
- So runs start when two GPUs are free and resume record by record (`--resume`, as on the laptop).

**Workflow** [proposal].
1. *Code.* The laptop's repository stays the only master. It reaches the DGX as a git bundle of `at-scale`, cloned
   into `~/emeans_fm_tda`, so that every `meta.json` records the commit. Nothing is edited on the DGX.
2. *Environment.* `python3 -m venv .venv` and `pip install -r requirements.lock.txt`, i.e. the laptop's versions:
   torch 2.15.0, triton 3.9.0, numpy 2.5.5, faiss-cpu 1.16.0. These torch wheels carry the CUDA 13.2 runtime on a
   CUDA 13.0 driver; CUDA's minor-version compatibility should cover that, and D0 checks it.
3. *Data* (Davide's rule). The first 16,100,784 rows of `base.1B.fbin`, from the same mirror in one range request
   (6.18 GB):
   - the paper's training and evaluation rows (0-1,009,999);
   - the auxiliary test rows (1,010,000-1,109,999);
   - 14,990,784 more training rows (1,110,000 onwards), enough for n = 15,990,784.

   They are checked with `deep_data.check()` and the SHA-256 of the auxiliary rows, as on the laptop, and the SHA-256
   of the whole file is recorded.
4. *Runs.* Batch processes under `nohup`: no tmux, no notebooks. A small launcher:
   - waits until enough GPUs are free by another project's rule (no compute process, under 200 MiB, 0 % utilisation, in two
     readings 30 s apart), and until this project would hold at most two;
   - sets `CUDA_VISIBLE_DEVICES`;
   - limits each process to 16 CPU threads.

   The runs do not need the laptop to stay awake.
5. *Results.* Written to `results/<date>_<name>/` on the DGX and pulled to the laptop with rsync after each step.
   There they are compared by SHA-256 and committed, then deleted from the DGX. Final centroids go the same way into
   `centroids/` on the laptop (900 GB free).
6. *Claude Code* stays on the laptop and drives the DGX by ssh. The API is reachable from the DGX, but nothing
   requires running there.

**Prepared on 22 Nov, 23:17-23:26, without any GPU** (`results/2026-11-22_dgx_setup/`, README there).
- Code, environment and data as in points 1-3 above. The DGX's `pip freeze` is identical to the laptop's lock, and the
  paper's fingerprints match.
- The auxiliary rows cut from the 16,100,784-row prefix have the laptop's SHA-256.
- `deep_data.load_large` (new) gives the planned training rows for n = 3,997,696 and 15,990,784.
- The law's recipe [derived, `recipes.txt`] keeps the paper's operating point at both larger sizes: B = 4 k, α0 =
  0.3554 and 0.3500 (0.3609 at the paper's setting), a window of 18.5 and 18.9 rows per centroid (18.2), and 16
  updates per epoch.
- Draft scripts, not run: `at_scale/dgx_scale.py` (D0-D3 and a code test), `at_scale/dgx_launch.sh` (free GPUs only,
  at most two for the account) and `at_scale/dgx_pull.sh` (copy back, SHA-256 check, then delete on the DGX).
  `dgx_pull.sh` was used for the set-up logs.
- Nothing has run on a GPU yet. The CUDA 13.2 runtime of these wheels on the CUDA 13.0 driver is first exercised in
  D0.

**Steps.** Each script carries its settings and predictions in its docstring before its code test (rule 1); the text
below is the draft of those docstrings.

*Costs* [estimate]:
- base: the laptop's times of block 2 at the paper's setting (`results/2026-11-22_sh_decompose/runs.jsonl`): 60-65 s
  per e-means run with checkpoints, 145-185 s with the audit and the 20 Lloyd iterations after; 93 s for Lloyd 25;
- divided by an assumed speed-up of the A100 over the RTX 3050 Ti of 4 to 8 (D0 measures it);
- multiplied by n k / (10⁶ × 16,384) for the larger configurations (16 and 256), ignoring fixed costs.

- **D0. Set-up and check of the machine** (no new question; about 0.2 GPU-hour).
  - Environment and data as above.
  - One seed of L_rev, H_norev and lloyd25 at the paper's setting, timed.
  - The starts (first k rows of `torch.randperm` from a CUDA generator) recomputed on the A100 for seeds 1-5 and
    compared with the laptop's (`results/2026-11-22_baselines_cpu/starts.npz`). If they differ, D1 uses the laptop's
    starts, shipped.
  - *Pass:* the Triton path is selected, the fingerprints match, and each run's train MSE is within 0.1 % of the
    laptop's for the same seed. Runs that share the start but not the batch order differ by at most 0.04 % in train
    MSE (block 3, P2).
- **D1. The central comparison again, on the A100** (the paper's setting, n = 10⁶, k = 16,384, T = 3; under one
  GPU-hour).
  - Seeds 1-5, both test sets.
  - Arms lloyd25, L_rev, L_norev, H_norev, H_rev, with block 2's measurements (checkpoints, audit, 20 Lloyd
    iterations after).
  - *Predictions:*
    - R1: L_norev ends with 28.66 % ± 2 points of the clusters starved (S-H's median on the laptop).
    - R2: H_norev ends with fewer than 0.1 % starved.
    - R3: every arm's median train MSE is within 0.05 % of the laptop's median over the same seeds, and its median
      test MSE within 0.1 %. The reference is block 2 for L_rev, H_norev and lloyd25 (both test sets), and S-H and S3
      for L_norev and H_rev (the paper's test rows).
  - *Kill* (of machine-independence): R1, R2 or R3 fails. Then no D2 until the cause is found.
- **D2. S7 at k = 65,536** (n = 3,997,696, 61 rows per cluster; 1-2 GPU-hours, under an hour on two GPUs).
  - Training rows 0-999,999 and 1,110,000 onwards; test on the paper's and the auxiliary rows.
  - T = 3, with the law's B and α0 (`batch_law="throughput"`): the paper's operating point, 4 rows per cluster per
    batch and 48 updates.
  - Arms lloyd25, L_rev, L_norev, H_norev; seeds 1-5.
  - Checkpoints as in block 2, but no audit and no Lloyd iterations after: they triple the cost and no prediction
    needs them.
  - *Predictions* (S7 of section 4: starved fraction and gain over Lloyd independent of k):
    - L1: L_norev's final starved fraction is within 3 points of D1's.
    - L2: H_norev ends with fewer than 1 % starved.
    - L3: L_rev's gain over lloyd25 in train MSE is within 0.15 points of D1's (0.39 % on the laptop at T = 3, S3).
    - L4: H_norev is below L_rev in median train MSE and in median test MSE (auxiliary rows), as at k = 16,384
      (−0.33 % and −0.14 %, S-H).
  - *Kill* (the account is local to k near 16,000): L_norev starves fewer than 10 % of the clusters, or H_norev is
    above L_rev in both train and test MSE.
- **D3. S7 at k = 262,144** (n = 15,990,784; 8-15 GPU-hours, 4-8 hours on two GPUs, over several free blocks).
  - As D2, with seeds 1-3 and the checkpoints reduced to the end of each epoch.
  - L1-L4 predicted again, against D2.
  - Only after D2 and with Davide's explicit OK, since it takes more than an hour of GPU.

**Not planned.**
- n = 10⁸: 38 GB of rows, beyond what the communication needs.
- The CPU baselines (PISCES, h-means, Faiss) at the larger k on 256 shared CPUs: later, if a referee asks.

**To decide (Davide).**
1. D0-D2 as drafted? D3 is decided after D2. *Answered: yes.*
2. another project runs under the same account and also waits for free GPUs. Is the two-GPU limit per project or for the
   account, and which project goes first when two GPUs free up? *Answered: per project. The launcher counts this
   project's GPUs, identified by the working directory of the process.*
3. The additional training rows: 1,110,000 onwards, skipping the paper's evaluation rows and the auxiliary rows.
   *Answered: yes.*
4. *New, 23 Nov:* the rule added after the code test, under which D2 started although R3 failed on the paper's
   5,000 test rows (`at_scale/dgx_scale.py`, under D1). Keep it, or treat D2 as run outside the approved gate?
   *Answered (23 Nov, about 07:35): the rule is approved.*
5. *New:* D3, about 5.4 GPU-hours by D2's times? *Answered: yes.*
6. *New:* the library's Triton path on the DGX needs `Python.h`. Ask the administrators for python3.12-dev, put a
   Python with headers in the project's folder, or leave the library's timing to the laptop? *Davide (23 Nov):* he
   has no root, so the administrators would be asked through the portal. He asked whether podman or another route
   avoids that.
   - Podman 4.9.3 is there, rootless, with NVIDIA's CDI specification, but that route would mean a new image and
     environment.
   - *Chosen (his OK, 23 Nov, about 07:45):* the two Ubuntu packages of the installed version, fetched with
     `apt-get download` and extracted into `.venv/pyheaders/` without root
     (`results/2026-11-23_dgx_pyheaders/README.txt`).
   - The code test of the library's path (`L_rev_lib`, seed 99) passed on 23 Nov at 16:02: train MSE within 0.034 %
     of our path, 1.6 times faster per update. D3 started at 16:05.

### 4e. A landscape certificate at scale (Davide's brief of 23 November, afternoon)

Why: the draft paper (`paper/main.tex`) has lost every link to topology and persistence. The question is whether one
toy result of this line (the delete-insert bound of probe 5) gives a statement about real embeddings: how deep, at
most, are the minima in which each method ends at k = 16,384?

- **Toy validation first** (`probes/probe12_certificate_toy.py`, `probes/probe12b_certificate_toy.py`): the chain of
  delete-insert rounds and Lloyd iterations against the exact 1-D merge tree. Kill: one case where the start and the
  end of a chain are not connected at the certified level.
- **At scale** (`at_scale/landscape_certificate.py`; settings, predictions T1-T7 and the decision rule in its
  docstring, committed before the code test). DEEP* 1M, k = 16,384, the stored codebooks of seeds 1-5 of lloyd25,
  L_rev, H_norev, L_norev, Hartigan25, PISCES and h-means, raw and after 20 Lloyd iterations (primary). For each:
  Q1, the cheapest certified delete-insert move (an upper bound P_ub on the persistence of the start), and Q2, a
  chain of certified rounds at thresholds 1e-7 to 1e-3 of the loss (the curve of barrier b and depth d), with the
  control of plain Lloyd and the test MSE at the end.
- Decision rule: informative if the depths of two of lloyd25, L_rev, H_norev separate over the seeds; trivial if P_ub
  is below 1e-5 of the loss for every arm and nothing separates.
- Machine: the laptop GPU (Davide's answer of 23 Nov: no A100 for this step), about 13 hours.
- *Status (23 Nov, 16:55):*
  - code tests done (`results/2026-11-23_lcert_codetest_seed99/`, `results/2026-11-23_lcert_codetest2_seed99/`);
  - probe 12: kill not triggered, V1 failed (too few non-trivial cases);
  - probe 12b: kill not triggered in 3,113 cases, V1 and V2 hold;
  - registered run started at 16:31 (`results/2026-11-23_landscape_certificate/`), about 11 min per codebook, end
    expected about 05:20 on 24 Nov.
- *Outcome (24 Nov, morning; `FINDINGS_landscape_certificate_2026-11-23.md`):*
  - registered run done (23 Nov 16:31 to 24 Nov 05:13, 70 codebooks, 10.8 min each); every assertion passed in 735
    rounds;
  - T1, T3, T4, T5 and T6 hold; T2 and T7 fail, and so does the PISCES clause of T3 on the raw version;
  - decision rule: **INFORMATIVE** on both versions;
  - every endpoint (+20) is joined to codebooks 0.06-3.2 % lower at barriers ≤ 1.6e-4 F, and ≤ 9.3e-7 F for Lloyd
    25, Hartigan 25 and L_norev;
  - a check after the run (`results/2026-11-24_lcert_fixed_point/`) finds Hartigan 25's endpoints to be strict local
    minima, so their H0 bars are shorter than 9.4e-7 F;
  - a paper proposal (subsection "How deep the minima are", one table) is in the findings, section 6, not inserted.

### 4f. Checks before the preprint (Davide's brief of 24 November)

Davide decided to post a preprint and to stop exploratory experiments. The session did only what the preprint needs.
The outcomes are in `FINDINGS_preprint_checks_2026-11-24.md`.

- **Block 1: the state of the library** (no experiment; `results/2026-11-24_library_state/`).
  - Faiss pull request 5915 was merged on 22 Nov (commit 16a95d63). At the head of `main` on 24 Nov (6074b69e),
    cost-based revival is the default of every exhaustive class, `QuantizedEmeans` included.
  - Mass-based revival now splits along a running axis.
  - No release contains this yet; 1.16.0 is still the latest.
  - No change adds an assignment weight or a size correction.
- **Block 2: cost-based revival at the paper's setting.** `NumpyEmeans` at the head of `main` needs three native
  functions that faiss 1.16.0 lacks, so the block stopped. Davide chose option A: the torch class at the pinned commit
  on the laptop GPU (`at_scale/cost_revival.py`; control and K1-K6 in its docstring).
  - The control holds: without revival the pinned code equals the release.
  - K1-K6 hold; decision **Stands**.
  - Cost-based revival ends below the weighted rule by 0.15 % (train) and 0.20 % (held-out) in every seed. It becomes
    a row of Table 5, and the paper's comparison sentences change (findings, section 5.2).
- **Block 3: the central comparison on further embedding sets** (`at_scale/second_set.py`; predictions E1-E6 and the
  decision rule in its docstring, D measured before the code test).
  - SPACEV-1M (a set of the e-means paper; D = 51 and 64): E1 applies and holds, decision **Confirms**.
  - SIFT1M (D = 23 and 31): E3 applies and holds, decision **Boundary**.
  - E4 holds: across SIFT1M, DEEP and SPACEV the excess starvation without revival is ordered as D. The weighted
    rule leaves no starved cluster on any of them and ends below e-means in every seed.
- **Blocks 4-6.**
  - The 63 references were checked (`bibliography/BIB_CHECK_2026-11-24.md`).
  - A one-command rerun for a colleague and a review guide (`reproduce_central.sh`, `REVIEW_GUIDE.md`); its first
    run on the laptop repeats the stored runs exactly.
  - The manifest of a public repository (`RELEASE_MANIFEST.md`); nothing was published.

### 4g. Last data and the release kit (Davide's brief of 29 November)

- Block 0: Faiss's main changed cost-based revival on 25 Nov (#5975: a move must pay); 1.16.0 is still the latest
  release; the pinned copy stays at 6074b69e.
- Block 1 (SPACEV-1M, SIFT1M): decision "Mixed" (SIFT1M; S4 failed on both sets in opposite directions).
- Block 2 (tabular sets): the gate T1 failed on its cross-path clause in all eight configurations, so T2 was not read
  as registered. Davide waived that check after the run; the reading is "Also hurts (Covertype 256, 1,024, 4,096)".
- Blocks 4-7: tests, `verify.py` (tiers 0-3), clean-room run (tiers 1-3 pass; tier 0 fails on five numbers of the
  paper rounded twice), the export `~/why-centroids-starve` and its zip for review.
- Findings: `FINDINGS_last_data_2026-11-29.md`, `FINDINGS_release_kit_2026-11-29.md`.

## 5. What would end this line

- S0 fails and cannot be repaired: we are not studying e-means.
- S1 shows no starvation, or S3 shows the noise-free variant with revival matching the full
  algorithm, on DEEP1M and SIFT1M: the account of section 7 of `EXPLAINING_EMEANS.md` does not
  hold for real embeddings. What remains is a mathematical note (exact barcode of the 1-D
  landscape, Arrhenius law in the window, locality) with toy evidence.

## 6. Conventions

Settings fixed before a run and written in the script's docstring; seeds in the script; a
control for every claimed cause; negative results recorded; every number in a document
traceable to a stored output; a document says what was derived, what was measured (and at
what scale) and what is conjecture.
