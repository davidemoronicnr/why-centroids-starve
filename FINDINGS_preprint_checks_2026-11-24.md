# Checks before the preprint: the library's state, cost-based revival, a second embedding set

*24 November 2026, afternoon and evening. Claude Code on the laptop, from Davide's brief of 24 Nov (blocks 1-3 and 7;
blocks 4-6 have their own files, listed in section 4). The code:
- `at_scale/library_head_check.py`: block 1, which classes of the library at the head of `main` run here;
- the copy of the library at that commit: `third_party/faiss_e_means_6074b69e/` (README_COPY.md, MANIFEST.sha256);
- `at_scale/second_data.py`, `second_set.py`, `second_set_analyse.py`: block 3;
- `at_scale/reproduce_central.py` with `reproduce_central.sh`: block 5.

Outputs in `results/`:
- `2026-11-24_library_state/` (block 1);
- `2026-11-24_second_set_*` (block 3);
- `2026-11-24_reproduce_central/` (block 5);
- `2026-11-24_bib_check/` (block 4).*

Status labels as in the other documents. Block 1 reads the repository: its statements are **[read]**, with the commit or
the API record they come from. Nothing in block 1 is an experiment.

## 0. In short

1. **Cost-based revival is in the library, not in a release.**
   - Faiss pull request 5915 was merged into `main` on 22 Nov 2026 (commit 16a95d63). GitHub's "merged: false" is an
     artefact of how Faiss lands pull requests.
   - At the head of `main` on 24 Nov (6074b69e), `unused_threshold=None` means cost-based revival in every exhaustive
     class, `QuantizedEmeans` included since #5954 of that day.
   - Mass-based revival now splits along a running axis instead of the paper's perturbation.
   - No change adds an assignment weight or a size correction; the cold start, counts, batch law and labels are
     unchanged.
   - 1.16.0 is still the latest release.

   **[read; section 1]**
2. **Cost-based revival at the paper's setting: decision "Stands"** (section 2.1).
   - The CPU class at the head of `main` cannot run on faiss 1.16.0, so Davide chose option A: the torch class at the
     pinned commit, on the laptop GPU.
   - The control holds: without revival the pinned code equals the release to 1e-16, and the stored run within 0.05 %.
   - K1-K6 all hold. Without revival 28.85 % of the clusters starve. Cost-based revival moves 8,558 centroids per run
     and leaves none starved.
   - It ends 0.86 % below Lloyd in training error and 0.67 % on the auxiliary rows. **It ends below the weighted rule
     by 0.15 % (train) and 0.20 % (auxiliary rows) in every seed.** It is level with PISCES on held-out rows and
     lower in training.
   - So the merit the paper claims for the weighted rule, that it needs no revival, stands, but two statements of the
     paper change (section 5.2): "the training error of PISCES" is no longer the best of the table, and cost-based
     revival is a better revival in both errors.

   **[measured]**
3. **The central comparison holds on two more sets** (section 3; laptop GPU, five seeds, n = 10⁶, k = 16,384).
   - SPACEV-1M, web-search embeddings of the e-means paper with D = 51-64. Decision **Confirms** (E1 holds):
     - L_norev starves 36.5 % and H_norev none;
     - H_rev revives 26 times per run, against e-means' 9,966;
     - H_norev ends below e-means by 0.40 % (train) and 0.18 % (held-out), in every seed.
   - SIFT1M, D = 23-31. Decision **Boundary** (E3 holds): 13.7 %, 0, 24 against 5,334, −0.32 % and −0.16 %.
   - E4, registered before the runs: across SIFT1M, DEEP and SPACEV the excess starvation (13.4, 28.2, 36.1 points)
     is ordered as D. It holds.
   - No applicable prediction failed.

   **[measured]**
4. **References.**
   - All 63 exist; 12 differ from their sources, 5 of them substantively; 10 lack a DOI or issue; 6 are partly
     verified (`bibliography/BIB_CHECK_2026-11-24.md`).
   - One statement of the paper needs rewording: Raff and Slawinski do not say "ten times faster".
   - Schwartzman's ICLR venue is to be checked by hand.
5. **For a colleague.** `reproduce_central.sh` reruns seed 1 of three arms and compares with the stored runs. On the
   laptop it repeats them exactly and passes (section 4.1). `REVIEW_GUIDE.md` says where each piece is computed and
   what protects it. No unit test covers the Kish recursion; it says so.
6. **A public repository**: `RELEASE_MANIFEST.md`, prepared, nothing published.
7. **For the paper** (section 5, not inserted):
   - the verified sentences for Section 2.2;
   - a row for Table 5 and the text changes it forces;
   - a table and a sentence for the further sets;
   - two rewordings from the reference check;
   - the lines for SOURCES.md.

## 1. The state of the library (block 1)

Sources, all stored in `results/2026-11-24_library_state/`:
- `git_evidence.txt`: from a blobless clone of `github.com/facebookresearch/faiss`, made on 24 Nov at about 16:40 CET.
  Commit log, diff statistics, constants and the relevant code at release 1.16.0 and at the head of `main`.
- `api/*.json`: the GitHub API records of pull requests 5849, 5854, 5908, 5915, 5918, 5954, issues 5854, 5907, 5908
  and 5915 with their comments, two user profiles and the latest release, fetched on 24 Nov at 16:45-16:50 CET.
- `head_check.json`: the feasibility check (`at_scale/library_head_check.py`, predictions H1-H4 in its docstring,
  written before its only run).

The clone stays in `.venv/src/faiss_main/` (out of git).

### 1.1 Pull request 5915 was merged on 22 November

- State `closed`. Created 2026-11-12 17:56 UTC by `lcabannes` (Loïc Cabannes, Meta, by his GitHub profile), closed
  2026-11-22 09:09:03 UTC. **[read: `api/pr_5915.json`, `api/user_lcabannes.json`]**
- The API reports `merged: false`, `merged_at: null`. This is how Faiss lands pull requests: they are imported into
  Meta's internal review and committed from there, and GitHub closes the pull request without a merge. The bot's
  comment of 2026-11-22 09:09:12 UTC reads "@algoriddle merged this pull request in
  facebookresearch/faiss@16a95d63f2980b90c19e5308b4baec8f050b9b5b". The `merge_commit_sha` field (`ec1a017d...`) is
  GitHub's test merge, not the landed commit. **[read: `api/issue_5915_comments.json`]**
- The landed commit is `16a95d63f2980b90c19e5308b4baec8f050b9b5b`, "e-means: cost-based cluster revival (#5915)",
  committed 2026-11-22T01:07:26-08:00, Differential Revision D133295579, "Reviewed By: mdouze". It is on `main`, after
  release 1.16.0. **[read: `git_evidence.txt`]**
- No release contains it. The latest release is still v1.16.0, published 2026-11-10 16:03 UTC, and no tag follows
  it. **[read: `api/releases_latest.json`; `git tag --contains v1.16.0` gives only v1.16.0]**
- URL: https://github.com/facebookresearch/faiss/pull/5915; commit
  https://github.com/facebookresearch/faiss/commit/16a95d63f2980b90c19e5308b4baec8f050b9b5b

### 1.2 Defaults at the head of `main`

The head of `main` when read was `6074b69e98a736f5be370c69043b346370a1b3be`, 2026-11-24T07:11:43-08:00, "Complete
encoded and centroid-sharded cost-based revival (#5954)", merged that same day.

The default of `unused_threshold` is `None` in every class. What `None` resolves to:

| class | at the head of `main` | at 16a95d63 (#5915) | in release 1.16.0 |
|---|---|---|---|
| `NumpyEmeans` (CPU) | cost-based | cost-based | mass-based 0.1 (0 at d ≤ 2) |
| `Emeans` (torch) | cost-based | cost-based | mass-based 0.1 (0 at d ≤ 2) |
| `QuantizedEmeans` | cost-based for FP32, FP16, BF16, FP8, INT8 and UINT8 inputs (#5954) | mass-based (`_removal_revival = False`) | mass-based 0.1 (0 at d ≤ 2) |
| `DistributedEmeans`, exhaustive `EmeansShardedCentroids` | cost-based (#5954) | mass-based | mass-based |
| any class, k = 1 | no cost-based revival | | |

A number selects mass-based revival, and 0 turns revival off, at every commit.

**[read: `git_evidence.txt` (`_resolve_unused_threshold`, `_resolve_removal_revival` per class and commit);
`head_check.json`]**

The head-of-`main` column is confirmed by running the pinned code (`head_check.json`, synthetic data, laptop GPU):
- `Emeans` and `QuantizedEmeans(quantizer=None)` on a CUDA FP32 tensor resolve to `None`, the cost-based rule, and
  move centroids.
- The installed release resolves to 0.1 in both classes.

**[measured, feasibility only]**

The README at the head of `main` says (line 521 of `contrib/e_means/README.md` at 6074b69e):
> "With the default `unused_threshold=None`, `Emeans` and `NumpyEmeans` use cost-based revival."

- Line 519 adds that "the same cost rule applies to `QuantizedEmeans`, `DistributedEmeans` and exhaustive
  `EmeansShardedCentroids`".
- Its parameter table (line 179) gives `None` as the default and "Pass a number to use mass-based revival".

**[read: `third_party/faiss_e_means_6074b69e/e_means/README.md`]**

The rule, from the same README and the code:
- **Statistic.** Each cluster keeps a moving average R_j of the sum over its rows of d2 − d1, the gap between the
  squared distances to the second-nearest and the nearest centroid.
- **Who moves.** Every five updates, the clusters with R_j < 0.3 × median(R) or R_j ≤ 0 move, cheapest first.
- **Where they go.** They split the donors with the longest running axis (Oja's rule). The two copies sit at
  c_j ∓ s_j u_j, with s_j = √(2‖U_j‖ / (π N_j)), the half-means of a Gaussian along the axis.
- **Closing.** Moves continue to the end. The closing pass hands the rows of a moved centroid to their second-nearest
  centroid.

**[read]**

So the draft's sentence "the quantised class used here keeps the mass-based rule" was true from 22 to 24 Nov. At the
head of `main` it no longer is. It remains true of release 1.16.0, which is what our runs used, with
`unused_threshold` passed explicitly.

### 1.3 Every change to `contrib/e_means` between release 1.16.0 and the head

| commit | date | what, for this paper |
|---|---|---|
| `2b648f06` (#5849, M. Norris) | 10 Nov | faster cluster sums: `NumpyEmeans` calls the new native `faiss.accumulate_cluster_sums` (also `torch_backend.py`) |
| `108b92a2` (#5922, ROCm CI) | 17 Nov | Triton kernels launched with `num_stages=2` on ROCm only |
| `16a95d63` (#5915, L. Cabannes) | 22 Nov | cost-based revival, the default of `NumpyEmeans` and `Emeans`; native `accumulate_removal_stats`, `update_removal_axes` and a top-2 search; closing handover; **the split of mass-based revival changed too** (below) |
| `dc4a261f` (#5918, M. Douze) | 23 Nov | fractional epochs for the sharded and SSD demos; BF16 IVF training with cost revival; shared split bookkeeping in `QuantizedEmeans` |
| `6074b69e` (#5954, G. Szilvasy) | 24 Nov | cost-based revival extended to `QuantizedEmeans` (all admitted representations), distributed and centroid-sharded classes |

**[read: `git_evidence.txt`; one line per commit as asked; the commit messages are in the clone]**

The parts the brief names:

- **Cold start and initial counts: unchanged.** The initial mass is `_INIT_USAGE = 2**-16` at both ends, against the
  paper's 1e-10, as recorded in S0. **[read]**
- **Batch law: unchanged.**
  - The coefficients of `_BATCH_LAWS` are identical.
  - `batch_law="auto"` picks the quality law at d ≤ 16. That came with #5854, which is in 1.16.0.

  **[read]**
- **Assignment: unchanged in kind.**
  - Labels are still the nearest centroid.
  - With cost-based revival the search returns the two nearest (k = 2 in `faiss.knn` on the CPU, a top-2 Triton kernel
    on the GPU), and the second is used only for R_j and the closing handover.

  **[read]**
- **Assignment weight or size correction: none.** `git grep -i -E 'hartigan|kish|effective sample|assignment
  weight|size correction'` at the head finds nothing in `contrib/e_means`. **[read]**
- **Mass-based revival is not the published rule any more.**
  - In 1.16.0 a split put donor and child at c(1 ∓ ε s) with ε = 1e-4 and s = (+1, −1, +1, ...): `_SPLIT_EPSILON`,
    the paper's Appendix J.
  - Since #5915 every split, mass-based included, puts them at the Gaussian half-means along the donor's running axis.
    `_keeps_removal_stats` is true whenever the threshold is positive, and `_SPLIT_EPSILON` is removed.
  - The donors of mass-based revival are still drawn in proportion to their masses.

  So `unused_threshold = 0.1` at the head is the published threshold with a new split. **[read: `git_evidence.txt`,
  the two `_apply_splits`]**
- **Other changes, not affecting our settings.**
  - The pass seed changes only when it would equal the seed: seeds 0 and 2³¹ at pass 0, not seeds 1-5.
  - Sums are accumulated in FP64 above 2²⁴ rows per batch; our batch has 65,536.

  **[read]**
- **The installed package is the release.** Its 21 Python files are byte-identical to tag v1.16.0. **[read:
  `git_evidence.txt`, last line]**

### 1.4 Pull request 5854 and Sahai's opt-in revival

- **#5854** ("E-means: quality batch at d <= 16 and no revival at d <= 2 by default", S. Bessa).
  - Closed 2026-11-09 14:37 UTC; the bot comment says it was merged in `741138a12befa506e391de1a548f862db801056a`
    (2026-11-09T06:35:28-08:00).
  - That commit is an ancestor of v1.16.0, so it is in the release, as `bessa2026faiss5854` says.
  - URL: https://github.com/facebookresearch/faiss/pull/5854

  **[read]**
- **Issue #5907** ("e-means: dead-cluster revival overwrites real small clusters when k is small") and **pull request
  #5908** ("e-means: opt-in revival="auto" / "separation" that keeps real small clusters (NumpyEmeans)").
  - Both are by GitHub user `rzr1331`, whose profile name is Avichal Sahai. Both were opened on 12 Nov 2026 and both
    are **open**.
  - 5908 has no comments or reviews in the API record. Its last update was 17 Nov.
  - Its description proposes `revival="separation"` and `"auto"` and keeps `"mass"` as the default.
  - URLs: https://github.com/facebookresearch/faiss/issues/5907, https://github.com/facebookresearch/faiss/pull/5908

  **[read: `api/issue_5907.json`, `api/pr_5908.json`, `api/user_rzr1331.json`]**

### 1.5 What Section 2.2 of the paper may state as verified

Proposed text. Every clause is read from the commits and records above.

> Cost-based revival (Faiss pull request 5915) was merged into the main branch of Faiss on 22 November 2026 (commit
> 16a95d63), after release 1.16.0, which is still the latest release. At the head of the main branch on 24 November
> 2026 (commit 6074b69e) it is the default of every exhaustive e-means class, the quantised class included; a numeric
> threshold selects the mass-based rule, whose splits now follow a running principal axis instead of the small
> perturbation of release 1.16.0. Our runs use release 1.16.0, where revival is mass-based in every class, with the
> threshold set explicitly.

The draft's clause "the quantised class used here keeps the mass-based rule" should go: it is false at the head since
#5954.

The opt-in revival of Sahai (5908) is still an open pull request. "received proposals for separation-based and
cost-based revival" stays correct.

## 2. Cost-based revival at the paper's setting (block 2): stopped, then run as option A

**The pinned code does not run as the brief requires, so block 2 stopped before its code test, as the brief says.**
Nothing was run on DEEP. **[measured: `head_check.json`]**

What fails:
- The arms were to use the harness of the CPU baselines, whose e-means is `NumpyEmeans`.
- At the pinned commit `NumpyEmeans` calls three native functions that faiss 1.16.0 does not have:
  `accumulate_removal_stats`, `update_removal_axes` and `accumulate_cluster_sums`. The last came with #5849, the day
  after the release.
- It fails at once for every threshold, revival off included:
  - `AttributeError: module 'faiss' has no attribute 'accumulate_removal_stats'` (cost-based and 0.1);
  - `... 'accumulate_cluster_sums'` (0).
- Prediction H1 held.

What runs:
- The torch classes at the same commit do not call native faiss at all.
- `Emeans` and `QuantizedEmeans(quantizer=None)` train on the laptop GPU against faiss 1.16.0, with cost-based revival
  by default (H2, H3 held).

A second point for the design, found in block 1 (section 1.3):
- The brief's C_mass ("unused_threshold = 0.1, the published rule") is not the published rule at the pinned commit,
  because the split moved to the Gaussian half-means along the donor's axis.
- So C_mass at that commit is not expected to reproduce release 1.16.0, and the cause would already be known.
- C_none should still reproduce release 1.16.0's run without revival: without revival neither the split nor the
  handover acts. It is the cleaner control of "nothing else changed".

Options, for Davide:

| | what | cost | as briefed? |
|---|---|---|---|
| **A** | Run the three arms with the torch `Emeans` at the pinned commit on the laptop GPU. FP32 CUDA input, `train(x, init_centroids=start)` with the stored starts of seeds 1-5. Compare with the stored GPU runs of the same starts (release 1.16.0, `QuantizedEmeans` FP32): L_rev, L_norev, lloyd25 and H_norev of `results/2026-11-22_sh_paper/` and `results/2026-11-22_sh_decompose/`, and with PISCES. Control: C_none against L_norev, within the repeatability of `results/2026-11-23_repeatability`. C_mass against L_rev as a measurement of the new split, not as the gate. K1-K4 unchanged: the cold start did not change. | about 10 minutes of laptop GPU for 15 runs and their scores (the release's class takes 2.2 s per run at this size; the cost rule adds a top-2 search) | the GPU class instead of the CPU class, and the control changed |
| **B** | Install a faiss binary that has the three functions in a separate environment, not a rebuild: no release has them yet, so a nightly package. Then run block 2 exactly as briefed with `NumpyEmeans`. | the download, then about 25 minutes of CPU: 73.5 s per fit and 26 s per score at 3 threads, from `results/2026-11-22_baselines_cpu/analysis.txt` | yes, with a new binary in the environment |
| **C** | Defer block 2 to version 2. The paper states section 1.5 and keeps "the cost-based revival is not among the methods compared" as a limitation. | none | |
| D | Replace the three native functions by NumPy stand-ins in the copy. | an hour, plus a check of equality | not recommended: the code would no longer be the library's |

Recommendation: **A**.
- The paper's runs are GPU runs of the same library, and the repeatability tolerance the brief names is the GPU's.
- The torch class is the other class whose default the paper's sentence is about.
- It costs minutes.

**Decided by Davide** (24 Nov, about 18:15): option A.

### 2.1 Option A: outcomes as registered

Code: `at_scale/cost_revival.py`, with settings, the control G1-G2, the predictions K1-K6, the decision rule and the
audit rule written before the code test (commit 15c98ba). `at_scale/cost_revival_analyse.py` is the analysis.

Outputs:
- `results/2026-11-24_cost_revival_codetest_seed99/`;
- `results/2026-11-24_cost_revival/` (`runs.jsonl`, `analysis.txt`, and `table5_row.txt`, the latter written after the
  run by `at_scale/cost_revival_table5.py`);
- log: `logs/2026-11-24_cost_revival.log`.

**[measured]**: laptop GPU, DEEP1M, k = 16,384, T = 3, seeds 1-5 with the stored starts, the library's own `train()`
on its Triton path.

Arms:
- the pinned `Emeans` with cost-based revival (C_cost), mass-based revival at 0.1 (C_mass) and no revival (C_none);
- the release's `Emeans` at 0.1 (R_mass) and 0 (R_none), on the same path.

Design changes from the option as described, made before the code test:
- the two release arms were added, so that "the version changed something" can be told apart from "the code path
  differs";
- no spy is wrapped around the library. The pinned code takes its fused revival path only if `_choose_splits` is the
  class's own, so a spy would change what is measured. Revivals are therefore the library's total `n_splits`, without
  the count per check.

The audit rule gave 16 × 2.6 s × 15 = 624 s > 600 s, so r_P was not measured.

| arm | revivals | starved | train | test 5,000 | aux 100,000 |
|---|---|---|---|---|---|
| C_cost (default) | 8,558 | 0 | 0.358984 | 0.386692 | 0.382925 |
| C_mass (0.1, new split) | 7,012 | 0 | 0.360387 | 0.387523 | 0.384042 |
| C_none | 0 | 4,727 (28.85 %) | 0.371557 | 0.396657 | 0.392810 |
| R_mass (release, 0.1) | 6,930 | 1 | 0.360728 | 0.387620 | 0.384168 |
| R_none (release) | 0 | 4,727 | 0.371557 | 0.396657 | 0.392810 |

Medians over five seeds.

- **Control.**
  - G1 holds: C_none equals R_none, with a largest relative difference of 1.1e-16 and the same starved counts. The
    version changes nothing when revival is off.
  - G2 holds: C_none is within 0.053 % in train and 41 clusters of the stored L_norev (our float32 path).
  - So C_cost is read.
  - R_mass is within 0.017 % (train) of the stored L_rev_lib (the release's `QuantizedEmeans` on the library path).
- **K1 holds.** C_none starves 28.85 % (28.7 ± 2): the mechanism does not depend on the version.
- **K2 holds.**
  - C_cost moves 8,558 centroids per run, more than mass-based revival's 7,012, and ends with no starved cluster.
  - The reason K2 gave (single-row centroids from the first update) is not tested: there is no count per check.
- **K3 holds.** Against lloyd25: −0.860 % train (−0.875 to −0.824) and −0.671 % on the auxiliary rows (−0.755 to
  −0.663).
- **K4 holds.**
  - C_cost against H_norev: −0.149 % train (−0.163 to −0.121), −0.202 % on the auxiliary rows (−0.264 to −0.140),
    and −0.231 % on the paper's test rows.
  - C_cost is lower in every seed, on every measure.
- **Decision: Stands** (K1 and K2 hold). The "Rewrite" clause (more than 0.3 % below H_norev in training error and on
  the auxiliary rows in every seed) is not met, so it does not trigger.
- **K5 holds.** The new split lowers mass-based revival's training error by 0.091 % (0.073 to 0.123) in every seed. On
  the auxiliary rows the change is −0.030 %.
- **K6 holds.** C_none and R_none agree to 1e-16.
- **Against PISCES** (CPU, same starts): −0.152 % train, +0.008 % paper, −0.017 % aux. Level on held-out rows and lower
  in training.

What it means for the account. **[derived from the above]**
- Starvation is the same in the new version.
- A revival that removes the centroids cheapest to delete, rather than the lightest, does better than both the
  published revival and the weighted rule. That is consistent with Section 6 of the draft: the cheap deletions that
  remain under the weighted rule are clusters of ordinary size with a close neighbour, which a removal cost sees and a
  count does not.
- The weighted rule's case rests on what the paper already says: no revival step, no threshold, no split rule, and no
  damage on low-dimensional data. It no longer rests on being the lowest in training error among the methods compared.

## 3. The central comparison on further embedding sets (block 3)

Code:
- `at_scale/second_data.py`: sources, SHA-256, and the rows fixed before any run;
- `at_scale/second_set.py`: settings, predictions E1-E6 and the decision rule, committed at 16:58, before D was
  measured;
- `at_scale/second_set_analyse.py`: the analysis, written before the registered runs.

Outputs in `results/`:
- `2026-11-24_second_set_<data>_dimension/` (D);
- `2026-11-24_second_set_<data>_codetest_seed99/`;
- `2026-11-24_second_set_<data>/` (the registered runs, with `analysis.txt`).

The final centroids are in `centroids/` (out of git). Logs: `logs/2026-11-24_second_set_<data>.log` and
`logs/chain_2026-11-24_second_sets.log`.

Status of every number in this section: **[measured]**, unless marked otherwise. The setup:
- laptop GPU (RTX 3050 Ti);
- the authors' `QuantizedEmeans` of faiss 1.16.0 in FP32, driven by `gpu_driver.py` in mode `epoch_own`;
- n = 10⁶, k = 16,384, T = 3, the laws' recipe;
- seeds 1-5, with the same start for every arm of a seed.

### 3.1 Which data, and why

The brief's order is:
- (a) a data set of the e-means paper other than DEEP whose rows are public;
- (b) GloVe;
- (c) SIFT1M.

**(a) applies.** At release 1.16.0 the authors' `benchs/e_means/paper_data.py` defines the 1M-row sets of the
paper's Table 3 as DEEP, DINO10B, SPACEV, SimSearchNet++ and ImageNet-CLIP. Their rows are all public. **[read]**

Chosen: **SPACEV-1M**.
- What it is: Microsoft SPACEV1B, web-search embeddings, d = 100, int8.
- Why:
  - it is a learned embedding of another modality than DEEP's image features, at a dimension close to DEEP's 96, so
    it costs what DEEP costs on the laptop;
  - ImageNet-CLIP's file is 2.63 GB, above the 2 GB allowed without asking;
  - DINO10B, with d = 1,024, does not fit the laptop GPU.
- Source: the authors' own (huggingface.co/datasets/jkhe/spacev1b, first part), fetched by one range request of
  111 MB.
- Training rows: the paper's first 10⁶ rows. The authors' fingerprint of 1,000 of them matches.
- Held-out rows: 100,000 rows of the same file (rows 1,010,000-1,109,999), disjoint from the training rows. These
  are not the paper's held-out rows, which sit near the end of the 1.4 B file.
- Scaling: none. The int8 values are used as float32, as the paper does; the comparison is in ratios.
- Duplicates: 246 within the training rows; 83 held-out rows equal a training row.

The optional second set, approved, is **SIFT1M** from the texmex corpus.
- Training: `sift_base` (10⁶ rows, d = 128). Held-out: `sift_learn` (100,000 rows).
- Scaling: none (integers 0-218).
- Duplicates: 14,538 within the base rows; no learn row equals a base row.
- It is not the e-means paper's SIFT, which is BigANN at 10⁷ rows and more.

### 3.2 D, measured before the code test

Lloyd 25 at k = 16,384 from the seed-1 start. The two estimators the paper quotes for DEEP are used (medians over
the clusters):

| set | plug-in, clusters ≥ 200 rows | U-statistic, clusters ≥ 20 rows | applies |
|---|---|---|---|
| DEEP1M (`results/2026-11-22_s4_effective_dimension/`) | 31.2 (20 clusters) | 43.6 (15,729) | (E1) |
| SPACEV-1M | 51.0 (103 clusters) | 63.8 (15,050) | **E1** |
| SIFT1M | 23.4 (38 clusters) | 30.9 (15,830) | **E3** |

E4 therefore predicted the excess starvation in the order SPACEV > DEEP > SIFT1M.

### 3.3 Outcomes as registered

SPACEV-1M (`results/2026-11-24_second_set_spacev/analysis.txt`; medians over five seeds; differences are medians
of per-seed differences, with their range):
- **Starvation.**
  - L_norev ends with **36.46 %** (35.86-36.63) of the clusters starved; lloyd25 with 0.38 %.
  - H_norev and H_rev end with 0.00 %. L_rev ends with 0.02 %.
  - The time course is DEEP's:
    - after update 1, 25.44 % starve under both rules (the first update is the same);
    - after update 4, 29.72 % under nearest-centroid assignment and 0.06 % under the weighted rule.
- **Revival.** L_rev revives 9,966 clusters per run; H_rev revives 26.
- **Errors against lloyd25.**
  - L_rev: −0.307 % train, −0.426 % held-out.
  - H_norev: −0.701 % and −0.586 %.
  - L_norev: +3.06 % and +2.00 %.
- **H_norev against L_rev (e-means): −0.396 % train (−0.407 to −0.369) and −0.178 % held-out (−0.187 to −0.096).**
  Both are below in every seed.
- **Predictions.**
  - E1 holds on all four clauses.
  - E2 and E3 do not apply. E3 would also hold; E2 would fail.
  - E5 holds (H_norev below L_norev in train in 5 of 5 seeds).
  - E6 holds.
  - **Decision: Confirms.**

SIFT1M (`results/2026-11-24_second_set_sift1m/analysis.txt`):
- **Starvation.**
  - L_norev ends with **13.65 %** (13.60-14.09) starved; lloyd25 with 0.28 %.
  - H_norev, H_rev and L_rev end with 0.00 %.
  - After update 1, 12.21 % starve. After update 4, 15.43 % under nearest-centroid assignment and 0.12 % under the
    weighted rule.
  - Unlike DEEP and SPACEV, starvation under L_norev does not grow after update 4: it stays at 15.4-15.7 % to update 24
    and ends at 13.7 %.
- **Revival.** L_rev revives 5,334 clusters per run; H_rev revives 24.
- **Errors against lloyd25.**
  - L_rev: −0.322 % train, −0.261 % held-out.
  - H_norev: −0.645 % and −0.373 %.
  - L_norev: +1.60 % and +1.24 %.
- **H_norev against L_rev: −0.324 % train (−0.341 to −0.296) and −0.155 % held-out (−0.199 to −0.057).** Both are
  below in every seed.
- **Predictions.**
  - E3 applies and holds: H_norev's 0.00 % is at most a fifth of L_norev's 13.65 %.
  - E5 holds (5 of 5).
  - E6 is not stated for this set.
  - **Decision: Boundary.**
  - E1 did not apply. It would have failed on its first clause, since 13.65 % < 15 %; its other three clauses would
    have held. E2 did not apply; it would have failed.

### 3.4 Across the three sets (E4)

| set | D, U-statistic | L_norev starved | lloyd25 starved | excess |
|---|---|---|---|---|
| SIFT1M | 30.9 | 13.65 % | 0.28 % | 13.37 points |
| DEEP1M | 43.6 | 28.66 % | 0.45 % | 28.21 points |
| SPACEV-1M | 63.8 | 36.46 % | 0.38 % | 36.08 points |

**E4 holds:** the excess starvation is ordered as D. The plug-in estimator gives the same order (23.4, 31.2, 51.0).
- DEEP's row is S-H at the paper's setting: ten seeds, `results/2026-11-22_sh_paper/analysis.txt`. The other two
  rows have five seeds each.
- Three points support an ordering, not a law. **[measured; the reading "starvation grows with D at a fixed window"
  is the account's, now tested on three sets]**

The weighted rule leaves no starved cluster on any of the three, without revival. It ends below e-means in training
error and on held-out rows in every seed of every set.

### 3.5 Notes on the records

- **Times corrected in the docstrings** (text only, noted in place):
  - `second_set.py` said its settings were written "about 17:10" and the sift1m code test ran at "17:08". The
    commit of the settings is 1ea7894 at 16:58, and the code test started at 17:02:45 (its `meta.json`).
  - `second_set_analyse.py` said "about 17:05" for a commit made at 17:02.
  - The corrections were made at 17:27:24, docstring only, after the spacev run and a few seconds after the sift1m
    run had started (its Python process had already read the script).
- **The sift1m run records `git_dirty: true`** at commit 23d6a38. When it started (17:27:18), `README.md` and a notes file had uncommitted edits.
  - No code had changed: `git diff e992bd9 23d6a38 -- at_scale` is empty, and `second_set.py` was edited only at
    17:27:24.
  - So the sift1m run used the same code as the spacev run (e992bd9).
- **The predictions of block 3 were written before D was known.** D only chose which of them applied; nothing was
  refined after it.

## 4. Blocks 4-6, in brief

- **Block 4, the references** (`bibliography/BIB_CHECK_2026-11-24.md`; outputs in `results/2026-11-24_bib_check/`).
  - All 63 works exist: 35 OK, 10 lack a DOI or an issue, 12 differ, 6 partly verified.
  - The substantive differences are four later published versions or titles (`douze2024faiss`, `hong2025geometric`,
    `lederman2026catastrophic` now at ICML 2026, `barannikov2019barcodes`), the page numbers of `zheng2023online`,
    and the title and status of the Faiss pull requests (5908's title, 5915 merged).
  - To check by hand: the ICLR venue of `schwartzman2023minibatch` (OpenReview refused the script).
  - The paper's statements about fuzzy e-means, Dicks and Wales (2023) and h-means hold. One about Raff and Slawinski
    ("about ten times faster") does not as worded.
  - DBLP refused automated clients, so nothing was checked there.
- **Block 5, the independent check**: `reproduce_central.sh` (with `at_scale/reproduce_central.py`) and
  `REVIEW_GUIDE.md`. The script's first run, on the laptop: section 4.1.
- **Block 6, a public repository**: `RELEASE_MANIFEST.md`. Nothing was created or pushed.

### 4.1 The first run of `reproduce_central.sh` (laptop, 24 Nov, about 17:55)

Output in `results/2026-11-24_reproduce_central/` (`report.txt`, `result.json`) and
`logs/2026-11-24_reproduce_central.log`; code at commit 15906c3. It used the existing environment and data, so it did
not test the set-up from a clean checkout. **[measured]**
- **Exact repeats.** L_norev and H_norev reproduce the stored laptop runs of seed 1 exactly: 0.0000 % in every error,
  and the same starved counts (4,630 and 0). Lloyd 25 is within 0.0005 % (train) and 0.007 % (paper's test rows).
  The atomic additions of its float32 sums are the only source of difference.
- **Against the A100.** Differences are within the tolerances: at most 0.11 %, on L_norev's held-out rows, where no
  laptop value exists.
- **Central claims.** C1-C4 hold.
- **Verdict.** "PASS" on both counts; exit status 0. Total time about 3 minutes of GPU (75 + 49 + 51 s).
- One harmless warning: torch reports the read-only array returned by `deep_data.load`. It was left as tested.

## 5. For the paper (proposals, not inserted)

### 5.1 Section 2.2: the library

Replace the sentence that carries the red note with the text of section 1.5. Two changes come with it:
- The clause "the quantised class used here keeps the mass-based rule" is false at the head of `main` since #5954. It
  goes. The rest stays true: our runs used release 1.16.0, which has only the mass-based rule, with the threshold set
  explicitly.
- `cabannes2026costrevival` becomes "merged 22 November 2026 (commit 16a95d63)". `sahai2026optin` gets its real
  title. See `bibliography/BIB_CHECK_2026-11-24.md`, section 2.

### 5.2 Table 5: cost-based revival

The decision is "Stands": C_cost becomes a row of Table 5. In Table 5's form (ratios of medians, seeds 1-5, to Faiss
k-means; `results/2026-11-24_cost_revival/table5_row.txt`, derived):

| method | revivals | train | test (5,000) | aux. (100,000) |
|---|---|---|---|---|
| cost-based revival, library 6074b69e (GPU) | 8,558 | −0.86 | −0.71 | −0.68 |

For comparison, the same script recomputes:
- e-means: −0.39 / −0.49 / −0.39, as in Table 5;
- PISCES: −0.70 / −0.72 / −0.67. **Table 5 prints −0.73 for PISCES's test rows**, from
  `derived_numbers.txt`'s −0.725, itself rounded from −0.7248, so a double rounding. −0.72 is correct.

Text changes this forces in Section 4.6 and the abstract. These are proposals; the authors decide.
- **Section 4.6.**
  - "What distinguishes it is that it reaches the training error of PISCES with no revival step" stays true, but
    cost-based revival now reaches a lower training error than both.
  - Proposed: "The library's cost-based revival, the default on the main branch of Faiss since 22 November 2026 (Section 2.2),
    ends below \HK{} by 0.15\,\% in training error and 0.20\,\% on the auxiliary rows in every seed, and level with
    PISCES on held-out rows. Without revival the same code starves 28.9\,\% of the clusters, as the release does. \HK{}
    is thus not the best method here; what distinguishes it is that it reaches this level with no revival step, no
    threshold and no split rule."
  - Remove the red note.
- **Abstract**, last sentence: "A better revival (PISCES) still reaches a lower held-out loss" becomes "Better revival
  rules (PISCES, and the cost-based revival now in Faiss) still reach a lower loss".
- **Limitations.** "The cost-based revival that the library has since adopted is not among the methods compared"
  goes. In its place: "it runs on the main branch of Faiss, not in a release (Section 2.2)".
- **Section 6.** The sentence that the cheap deletions remaining under the weighted rule are "clusters of ordinary
  size with a close neighbour, which a count cannot see and a removal cost can" now has a measured consequence: the
  rule that uses the removal cost does best.

### 5.3 The second embedding set: a short table, replacing the limitation "One embedding data set at scale"

The decision rule gives "Confirms" for SPACEV-1M (E1) and "Boundary" for SIFT1M (E3). The brief's text for those
outcomes: a short table replaces the limitation, and the paper places SIFT1M by its D. Proposed table:

| set | d | D (plug-in / U) | starved, NC no rev. | starved, HK no rev. | revivals, e-means / HK | e-means vs Lloyd, train | HK vs e-means, train | HK vs e-means, held-out |
|---|---|---|---|---|---|---|---|---|
| DEEP1M (A100) | 96 | 31 / 44 | 28.68 | 0.000 | 6,899 / 14 | −0.387 | −0.329 | −0.133 |
| SPACEV-1M | 100 | 51 / 64 | 36.46 | 0.00 | 9,966 / 26 | −0.307 | −0.396 | −0.178 |
| SIFT1M | 128 | 23 / 31 | 13.65 | 0.00 | 5,334 / 24 | −0.322 | −0.324 | −0.155 |

Table notes:
- n = 10⁶, k = 16,384, T = 3, the laws' recipe, five seeds.
- Starved clusters are % of k at the end; differences are medians of per-seed differences in %.
- Held-out rows: 100,000 per set.
- DEEP's row is the k = 16,384 row of Table 3 (A100, laptop starts), so it matches the paper. The new sets ran on the
  laptop GPU; D1 shows the two machines agree within 0.05 % in training error.

Proposed sentence:

> "On two further sets the picture is the same and scales with the effective dimension (Table X). On SPACEV-1M,
> web-search embeddings used by the e-means paper ($D \approx 51$-$64$), 36.5\,\% of the centroids starve without
> revival; on SIFT1M ($D \approx 23$-$31$), 13.7\,\%. With the weighted rule none starve, revival fires about 25 times
> per run instead of 5{,}000-10{,}000, and the loss ends below that of e-means in every seed, by 0.32-0.40\,\% in
> training and 0.16-0.18\,\% on held-out rows. Across the three sets the starved fraction is ordered as $D$, as
> predicted before the runs."

New limitation: "Three data sets at one size; the larger k only on DEEP."

### 5.4 Sections 2.5 and 2.7 (from block 4)

- **Section 2.5, Raff and Slawinski.** Replace "about ten times faster than earlier implementations" by "faster than
  earlier implementations on all but the smallest data sets (17 and 33 times on Covertype)". "Essentially equal" may
  stay (11 of 12 dense sets at 0.9988-1.0000; Shuttle 0.988).
- **Section 2.7, Dicks and Wales.** "The barriers between connected minima are small" holds, by their p. 9. A fair
  version adds "for most minima, apart from kinetic traps" (their p. 10).

### 5.5 Lines for SOURCES.md

| Item in the paper | Source |
|---|---|
| Section 2.2, the state of the library (5915 merged 22 Nov as 16a95d63; defaults at the head of `main`; the split of mass-based revival changed; no release since 1.16.0) | `results/2026-11-24_library_state/git_evidence.txt`, `api/pr_5915.json`, `api/issue_5915_comments.json`, `api/releases_latest.json`, `head_check.json`; `FINDINGS_preprint_checks_2026-11-24.md` section 1 |
| Table X (further sets), rows SPACEV-1M and SIFT1M | `results/2026-11-24_second_set_spacev/analysis.txt`, `results/2026-11-24_second_set_sift1m/analysis.txt` |
| Table X, column D | `results/2026-11-24_second_set_spacev_dimension/analysis.txt`, `results/2026-11-24_second_set_sift1m_dimension/analysis.txt`; DEEP from `results/2026-11-22_s4_effective_dimension/analysis.txt` |
| Table X, row DEEP1M | `results/2026-11-23_dgx_across_k/analysis.txt` (row D1), revivals from `results/2026-11-23_dgx_d1/analysis.txt` (medians L_rev 6,899, H_rev 14) |
| "ordered as D, as predicted" | `results/2026-11-24_second_set_sift1m/analysis.txt`, line E4; prediction E4 in `at_scale/second_set.py` |
| Section 4.1, data of the further sets | `at_scale/second_data.py` (sources, SHA-256, rows; the authors' fingerprint of SPACEV's training rows matches) |
| Table 5, row of cost-based revival; Section 4.6, cost-based revival against HK and PISCES | `results/2026-11-24_cost_revival/table5_row.txt` (derived, `at_scale/cost_revival_table5.py`), `results/2026-11-24_cost_revival/analysis.txt` (K3, K4, the pairs against H_norev and PISCES) |
| Without revival, the new version starves as the release (28.9 %) | `results/2026-11-24_cost_revival/analysis.txt` (K1, G1) |
| References | `bibliography/BIB_CHECK_2026-11-24.md` |
