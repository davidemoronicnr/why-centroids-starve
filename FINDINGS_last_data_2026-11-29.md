# Last data before the preprint: the library today, and cost-based revival on five more data sets

*29 November 2026, morning. Claude Code on the laptop, from the brief of 29 Nov, Part I (blocks 0-2; block 3
off). The paper read is `paper_git/main.tex` with the hash the brief gives
(SHA-256 `0928c962…cb59`, checked).*

Code:
- `at_scale/cost_revival_sets.py` (block 1);
- `at_scale/cost_revival_percheck_check.py` (block 1, the DEEP1M sub-item);
- `at_scale/cost_revival_tabular.py` (block 2);
- their `*_analyse.py`.

Outputs in `results/`:
- `2026-11-29_library_state/`;
- `2026-11-29_cost_revival_spacev/`, `_sift1m/`, `_tabular/` and their code tests;
- `2026-11-29_cost_revival_percheck_check/`.

Status labels as in the other documents. Every run is on the laptop GPU (RTX 3050 Ti). The cost-based arms use the
library's own `train()` at the pinned commit 6074b69e, against the installed release 1.16.0. Every prediction was
written in its script's docstring before the code test, and two points were made precise there before it.

## 0. In short

1. **The library's main branch changed cost-based revival on 25 Nov** (pull request 5975, commit 0c0f2036): a centroid
   now moves only if the donor's split gain exceeds its removal cost.
   - Our runs, the paper's Table 6 row included, use the earlier rule at 6074b69e.
   - The authors of #5975 report bit-identical results on 10 of 12 real-data cells of the e-means paper and at most
     0.19 % difference elsewhere.
   - Release 1.16.0 is still the latest: no tag contains 16a95d63.
   - The paper's two sentences hold; the rule's description needs a dated qualifier (section 1).

   **[read]**
2. **Block 1, SPACEV-1M and SIFT1M: decision "Mixed" (SIFT1M).**
   - The gate S1 holds. S2 and S3 hold on both sets.
   - S4 fails on both, in opposite directions:
     - on SPACEV-1M cost-based revival is further below the weighted rule than predicted (−0.36 % train, −0.49 %
       held-out);
     - on SIFT1M it is level in training (−0.04 %) and the weighted rule is lower on the held-out rows (+0.085 %, in
       every seed).

   **[measured]**
3. **Block 2, the tabular sets: registered decision "not readable"; with the cross-path check waived (Davide, after
   the run): "Also hurts (Covertype 256, 1,024, 4,096)".**
   - The gate T1 failed in all eight configurations, on its cross-path check. The pinned and the release code agree
     bit for bit without revival, but both differ from the stored run of our own float32 path by 0.15-9 % in
     training error, against the 0.11 % taken over from DEEP1M. So T2 was not read, as registered.
   - Davide waived that check after seeing the results: it compares two code paths, while T2 compares arms on one
     path (section 4.1).
   - Read so, cost-based revival spares the small groups on Shuttle and KDD Cup 99: test error 46-79 % below no
     revival, where mass-based revival raises it. On Covertype it hurts about as much as mass-based revival.

   **[measured; the waiver is a decision after the results]**
4. **Revivals per check on DEEP1M: not recorded.** Driven through its public loop, the pinned class makes the same
   2,121 moves as `train()` on seed 99, but 62 of 4,096 final centroids differ (largest coordinate difference 0.053):
   only `train()` applies the closing handover. The brief's condition of a bit-identical run is not met.
   **[measured]**

## 1. Block 0: the state of the library on 29 Nov

Sources in `results/2026-11-29_library_state/`:
- `git_evidence.txt` (the blobless clone, fetched on 29 Nov at about 10:25 CET);
- `api/*.json` (PyPI, GitHub releases, the pull requests 5958, 5975 and 5987 with their comments);
- `api/releases_page.html` (the HTML page of the releases).

- **Head of `main`.** b14b3d69 (2026-11-25T11:59:21-08:00, "Avoid copying strided input during E-means closing
  (#5987)"). **[read]**
- **Tags and releases.** The tags are v1.15.0, v1.15.1 and v1.16.0. No tag contains 16a95d63.
  - The latest `faiss-cpu` on PyPI is 1.16.0 (uploaded 2026-11-10 16:40 UTC).
  - GitHub's releases API gives v1.16.0 as latest (published 2026-11-10 16:03 UTC).
  - The HTML releases page lists v1.16.0 first and labels it "Latest", and `/releases/latest` redirects to it.
  - So on 29 Nov at about 10:30 CET I did not see what the chat assistant reported (v1.15.1 marked "Latest", no
    entry for v1.16.0); both observations are recorded.

  **[read]**
- **Changes to `contrib/e_means` since 6074b69e**, one line each:
  - 1bafdcc9 (#5958, 25 Nov): the native CPU assignment ignores an enclosing BF16 autocast. No change outside
    autocast.
  - **0c0f2036 (#5975, 25 Nov, S. Bessa): cost-based revival moves a (victim, donor) pair only if the donor's split
    gain (2/π)‖U‖ exceeds the victim's removal cost R; a victim with R ≤ 0 always moves.**
    - Constant `_SPLIT_GAIN = 2/π` in `base.py`.
    - The PR reports that the earlier rule ends 5-58 % above Lloyd on well-separated Gaussian mixtures, including
      the e-means paper's.
    - It reports that on real data the new rule is bit-identical in most runs (10 of 12 cells of the e-means paper's
      Table 4) and never more than 0.19 % away.
  - b14b3d69 (#5987, 25 Nov): the closing reads strided input without a copy; "preserve the existing ... reduction
    order".

  **[read]**
- **Cold start, batch law, assignment: unchanged.** `_INIT_USAGE`, both batch laws, the thresholds 0.1 and 0.3 and the
  five-update check are identical; the labels are still the nearest centroid. **[read: `git_evidence.txt`]**

**Do the paper's two sentences hold?** Yes, as dated statements, and they are still true today:
- 16a95d63 was merged on 22 Nov after release 1.16.0;
- 1.16.0 was the latest release on 24 Nov, and still is on 29 Nov.

The words that need to change are those describing the rule:
- "Every five updates it frees the clusters whose estimate is below 0.3 of the median" describes 6074b69e. Since
  25 Nov the main branch adds that a freed centroid must split a donor whose gain exceeds its cost.
- Proposed addition after the commit 6074b69e: "(on 25 November a further change, Faiss pull request 5975, made a
  move conditional on the donor's split gain exceeding the removal cost; its authors report identical or nearly
  identical results on real data. Our runs use the earlier rule.)"

The pinned copy stays at 6074b69e, as the brief says.

## 2. Block 1: cost-based revival on SPACEV-1M and SIFT1M

`results/2026-11-29_cost_revival_spacev/analysis.txt` holds both sets (the same file is in `_sift1m/`). Settings:
- k = 16,384, T = 3, `batch_law="throughput"`, seeds 1-5;
- the starts of the runs of 24 Nov, regenerated on the laptop GPU and stored in each folder's `starts.npz`.

Step 0, before any arm:
- the first four rows of every start equal the stored ones;
- seed 1 of `L_norev`, rerun on its stored code path, gives the stored train and held-out MSE to 0.000000 % and the
  same starved count, on both sets (`step0_starts.json`).

**[measured]**

| | SPACEV-1M | SIFT1M |
|---|---|---|
| revivals per run, C_cost / R_mass | 11,461 / 9,961 | 6,794 / 5,312 |
| starved at the end, C_cost / C_none | 0.00 % / 36.36 % | 0.01 % / 13.85 % |
| C_cost against stored Lloyd 25, train / held-out | −1.048 % / −1.099 % | −0.668 % / −0.301 % |
| **C_cost against stored H_norev, train / held-out** | **−0.355 % (−0.362 to −0.324) / −0.490 % (−0.528 to −0.444)** | **−0.035 % (−0.066 to −0.016) / +0.085 % (+0.004 to +0.135)** |
| C_cost against stored L_rev, train | −0.743 % | −0.359 % |
| mass-based, new split against old (C_mass vs R_mass), train | −0.142 % | −0.080 % |

Medians over five seeds; differences are medians of per-seed differences (range).

| prediction | SPACEV-1M | SIFT1M |
|---|---|---|
| S1, the gate: C_none = R_none to 1e-6 (here exactly); both within 0.11 % and 210 starved of stored L_norev (largest 0.021 % / 41; 0.016 % / 37). DEEP1M's tolerances, taken over | held | held |
| S2: C_cost revives > 3,000 and ends < 0.5 % starved | held | held |
| S3: C_cost below R_mass and stored L_rev in train, every seed | held | held |
| S4: C_cost − H_norev in [−0.3, 0] % for train and held-out | **failed** (beyond −0.3 on both) | **failed** (held-out +0.085) |

**Decision: "Mixed" (SIFT1M).** On SIFT1M the weighted rule is lower than cost-based revival on the held-out rows in
the median, and in every seed. The decision rule says the paper names the set.

What the three sets show together (DEEP1M from `results/2026-11-24_cost_revival/analysis.txt`). **[measured]**
- The advantage of cost-based revival over the weighted rule on held-out rows grows with D:
  - SIFT1M (D 23-31): +0.085 %, the weighted rule lower;
  - DEEP1M (31-44): −0.20 %;
  - SPACEV-1M (51-64): −0.49 %.
- The reading "it follows D" is a conjecture from three points, not a registered prediction.

## 3. Block 1, the DEEP1M sub-item: revivals per check

`results/2026-11-29_cost_revival_percheck_check/result.json`; the script `at_scale/cost_revival_percheck_check.py`
predicted the outcome before its run. **[measured]**

The pinned class was driven through its public loop (`begin`, `accumulate`, `update`, `end_epoch`, `finalize`) with
the library's own shuffles, on DEEP1M at the reduced size, seed 99.
- It makes the same number of moves as `train()` (2,121).
- Its final centroids are not bit-identical: 62 of 4,096 rows differ, by at most 0.053.
- `train()` alone applies the closing handover (`closing_handover = "second_nearest"`). The pinned README says that
  caller-driven loops run without it.

The brief's condition is not met, so the revivals per check were not recorded for seeds 1-5. Sentence for the paper
if wanted: "Through the library's public loop the same moves are made, but the final centroids differ from those of
its training routine, which alone hands over the rows of centroids moved in the last pass; we therefore did not
record the moves per check."

## 4. Block 2: cost-based revival on the tabular sets

`results/2026-11-29_cost_revival_tabular/analysis.txt`. Setting:
- the protocol of S-N: the same data, preprocessing, k and held-out rows; T = 2, seeds 1-5;
- the starts regenerated on the laptop GPU and stored in `starts.npz`;
- `batch_law="throughput"` given explicitly; the recipe of every run recorded (all resolved to throughput, Triton
  backend).

Step 0: seed 1 of `L_norev` at k = 256, rerun on its stored code path, reproduces the stored run exactly on each data
set (`step0_starts.json`). **[measured]**

**T1, the gate: failed** in all eight configurations, on its cross-path clause.
- C_none and R_none are identical (0.0e+00) everywhere.
- Against the stored L_norev (our float32 assignment on the library's shuffles), both differ in train MSE by up to:
  Shuttle 2.4 % and 6.3 %; KDD Cup 99 9.1 %, 0.15 % and 6.5 %; Covertype 0.83 %, 0.45 % and 0.37 % (k = 256,
  1,024, 4,096). The tolerance was 0.11 %.
- The starved counts differ by at most 9 clusters.
- **[measured]** Probable cause **[conjecture]**: on these low-dimensional sets with duplicate rows, roundoff in the
  library's Triton assignment against our float32 product flips ties early and the trajectories part. On DEEP1M the
  same comparison differed by at most 0.053 %.

**T1's second clause: held.** In each configuration where the stored L_rev is more than 5 % above the stored L_norev
in test MSE, R_mass is above R_none too. These are all eight configurations: +18.9 % to +2,251 %.

**T2: not read, as registered** (the precised rule: T2 is read only where T1's first clause holds). **Decision: not
readable.**

Outside the registered reading (descriptive, test MSE, medians of per-seed differences):

| configuration | C_cost vs C_none | C_cost vs C_mass | T2 if read |
|---|---|---|---|
| Shuttle 256 | −46 % | −80 % | would hold |
| Shuttle 1,024 | −77 % | −85 % | would hold |
| KDD Cup 99 256 | −69 % | −91 % | would hold |
| KDD Cup 99 1,024 | −79 % | −91 % | would hold |
| KDD Cup 99 4,096 | −68 % | −73 % | would hold |
| Covertype 256 | +572 % | −14 % | would fail |
| Covertype 1,024 | +1,119 % | −1.5 % | would fail |
| Covertype 4,096 | +1,531 % | −27 % | would fail |

Cost-based revival is also far below the stored H_norev in test MSE on Shuttle and KDD (−39 % to −77 %), and far above
it on Covertype. That comparison crosses code paths, so it is descriptive only. The training error and the starved
fractions, which have no prediction, are in `analysis.txt`.

### 4.1 With the cross-path check waived (Davide's decision of 29 Nov, after the run)

`results/2026-11-29_cost_revival_tabular/reading_clause2_waived.txt`, written by
`at_scale/cost_revival_tabular_waiver.py`. That script was committed before it ran, after the decision. The registered
`analysis.txt` is unchanged.

**What is waived.** T1 required three things:
- (a) C_none = R_none to 1e-6;
- (b) both within 0.11 % and 210 starved clusters of the stored L_norev;
- (c) R_mass above R_none in each damaged configuration.

Only (b) is waived; (a) and (c) held in every configuration. In the session's explanation (b) was called "clause 2";
the stored analysis counts it inside T1's first clause.

**Why** (Davide's decision on that explanation):
- (b) compares two code paths: S-N's runs used our float32 assignment, block 2 the library's own `train()`.
- Its tolerance came from DEEP1M, where the paths agree within 0.05 %.
- T2 compares C_cost, C_none and C_mass, all on the library's path, and (a) shows that they differ only in the
  revival rule.
- Step 0 reproduced the stored S-N run exactly on its own path.

**Reading, as registered except for (b)** (test error on the held-out rows; medians over five seeds). **[measured]**

| configuration | C_cost vs C_none | C_cost vs C_mass | T2 | train, C_cost vs C_none | starved at the end, C_cost / C_none (% of k) |
|---|---|---|---|---|---|
| Shuttle 256 | −46.0 % | −79.7 % | held | −63.3 % | 20.31 / 7.03 |
| Shuttle 1,024 | −77.3 % | −85.0 % | held | −92.8 % | 13.96 / 0.78 |
| KDD Cup 99 256 | −69.1 % | −91.4 % | held | −18.0 % | 35.16 / 15.62 |
| KDD Cup 99 1,024 | −79.0 % | −90.7 % | held | −32.8 % | 33.89 / 5.37 |
| KDD Cup 99 4,096 | −68.0 % | −72.6 % | held | −47.1 % | 42.43 / 1.98 |
| Covertype 256 | +572 % | −14.3 % | **failed** | +10.4 % | 0.39 / 3.12 |
| Covertype 1,024 | +1,119 % | −1.5 % | **failed** | +29.9 % | 0.10 / 1.46 |
| Covertype 4,096 | +1,531 % | −27.3 % | **failed** | +50.7 % | 0.15 / 0.10 |

**Decision under the waiver: "Also hurts (Covertype 256, 1,024, 4,096)".**

What the table shows besides T2. **[measured, no prediction; the reading is a conjecture]**
- On Shuttle and KDD, cost-based revival ends with many clusters below 5 % of the mean size (14-42 % of k) and with
  the lowest errors. It appears to keep small isolated groups as clusters of their own.
- On Covertype it removes them (0.1-0.4 % starved) and the held-out error rises as with mass-based revival.
- Why the two rules part on Covertype and not on the other two sets is not known.

**For the paper (Section 4.8; proposal, not inserted):**

> "We ran the library's cost-based revival (commit 6074b69e) on the same configurations, through the library's own
> training routine. On Shuttle and KDD Cup 99 it lowers the test error by 46 to 79 % against the same code without
> revival, where mass-based revival raises it; on Covertype it raises the test error about as much as mass-based
> revival (by factors of 6.7 to 16 against no revival). The comparison's registered gate also required agreement with
> our earlier runs across code paths, which failed (by 0.15 to 9 % in training error) on these low-dimensional data;
> we waived that check after seeing the results, because the arms compared share one code path and, without
> revival, the pinned and released code agree exactly."

The factors are the medians +572 %, +1,119 % and +1,531 % expressed as 6.7, 12.2 and 16.3.

Lines for `SOURCES.md`:

| Item | Source |
|---|---|
| Section 4.8, cost-based revival on the tabular sets | `results/2026-11-29_cost_revival_tabular/reading_clause2_waived.txt` (`at_scale/cost_revival_tabular_waiver.py`); registered outcome in `analysis.txt` of the same folder |

## 5. Failed predictions, listed

- **S4**, block 1, on both sets.
- **T1**, block 2, the cross-path check, in all eight configurations. The gate failed, so T2 was not read as
  registered.
- **T2**, block 2, read with that check waived by Davide after the run: failed on Covertype 256, 1,024 and 4,096.
