# Checks after the paper changed, and the rule of 25 November (29 Nov 2026, afternoon)

*Brief pasted by Davide in the session of 29 Nov, afternoon, with "head rule yes" for step 3. Written by Claude Code. Labels as in the other findings: **measured** (scale and
implementation stated), **derived**, **read**.*

The draft read is `paper_git/` at commit 2ef2d0a ("Numbers rounded twice, authors, sign in Section 4.7; README,
SOURCES and checklist"), `main.tex` SHA-256 `a98e7f201d0ae726b3f640d5dd954e817db289b72c7e04e40522f3d9474601b4`, pulled
from Overleaf by Davide and synced from the private copy at 16:28.

## 0. In short

- **Step 1, tier 0 passes** on the corrected draft: 297 of 297 table cells, 12 of 12 numbers of the abstract, both
  derived scripts identical to their stored outputs. One fix to the kit was needed (section 1). The paragraph "Known
  on 29 Nov" of `VERIFY.md` is removed.
- **Step 2, the running text**: of 282 numbers that restate stored outputs, three are rounded twice (lines 804,
  938, 1041); the caption of Figure 2 misstates its seeds; line 546 gives the BF16 value in a paragraph on single
  precision; five bound statements quote a median (section 2, for Davide). The check is not part of `verify.py`.
- **Step 3, the rule of pull request 5975 (head of Faiss's main, b14b3d69)**: decision **"Same"**. On DEEP1M,
  SPACEV-1M and SIFT1M the new rule gives the same codebooks as the rule of 6074b69e in every seed (same moves, errors
  identical). Among the tabular configurations it changes only KDD Cup 99 (k = 256 in all seeds, k = 1,024 in one), and
  no direction changes: cost-based revival still raises Covertype's test error and lowers KDD's and Shuttle's.
- **Step 4**: `verify.py --tier all` passes all four tiers from a clean copy of the rebuilt export (section 4).

## 1. Step 1: the snapshot and tier 0

**Measured** (laptop, `verify.py` tier 0 run in-process, no report folder written):

- `python verify/extract_tables.py paper_git/main.tex verify/paper_tables.json`: 9 tables, the snapshot's SHA-256
  matches the file on disk.
- First run: every table cell matched, but three checks of the abstract reported "phrase not found". The check of the
  three starved fractions looked for the literal phrase "Without revival, 13.7, 28.7 and 36.5", which named the
  printed numbers themselves, so the corrected abstract ("13.6, 28.7 and 36.5") could not be found. The check now
  reads the three numbers from the abstract with a pattern and compares each with Table 4's recomputed value
  (`verify/recompute.py`, `abstract_checks`). This changes the check, not what it compares.
- Second run: **PASS**. 297 table cells (347 numbers) match; 12 of 12 abstract checks fine (13.6, 28.7, 36.5 against
  13.6475, 28.6804, 36.4624 %); `derived_numbers.py` and `derived_pairs.py` identical to their stored outputs; 39 cells
  within a tenth of the last digit of a rounding boundary (listed in the report; each matches).
- The release README quoted the abstract with 13.7 and a note that the kit finds 13.6; it now quotes 13.6 without
  the note. Commit 6276480.

## 2. Step 2: the numbers of the running text

**Measured** (recomputation from stored outputs; record in `results/2026-11-29_text_numbers/`: `analysis.txt` is the
list, `check.json` one row per token, `agents/` the per-range results and scripts, `README.md` the method).

Every numeric token of the running text and the captions of Sections 4-7 (lines 511-1687; table bodies excluded,
being tier 0's, and plot coordinates) was classed as setting, quoted or output, and every output was compared with
the single rounding of the stored value at full precision, recomputed from `runs.jsonl` where a printout could hide
a double rounding. Four subagents did one range each, reading only; the main session recomputed every mismatch and
every ambiguous case again from the stored runs before listing it.

560 tokens: 282 outputs (274 match, 3 mismatch, 5 ambiguous), 275 settings (2 wrong, in one caption), 3 quoted. The two
corrections made this afternoon are right (line 876, 13.6; line 1001, 0.82 to 0.87). **The list for Davide** (line
numbers of `main.tex` a98e7f20):

| | Line | Printed | Stored, full precision | Should read |
|---|---|---|---|---|
| A1 | 804 (4.4) | "from 28.7 to 31.0 %" | 81,130 / 262,144 = 30.9486 % (`dgx_d3`, NC without revival, seeds 1-3) | 30.9 (Table 3's 30.95 is right) |
| A2 | 938 (4.6) | "0.19 % below it on the auxiliary rows" | −0.19528 (`sh_decompose`, decayed count vs HK, median, seeds 1-5) | 0.20 |
| A3 | 1041 (4.8) | "0.5 to 0.9 here" | W_c(32)/32 = 17.712/32 = 0.5535 (`s4_synthetic_window`) | 0.6 to 0.9 |
| B1 | 725 (Figure 2 caption) | "medians over five seeds; ten at the recipe" | with the cold start: ten seeds at every point (28.66 at the recipe); without: five at every point, the recipe included (8.65; ten seeds give 8.67) | e.g. "medians over ten seeds with the cold start and five without" |
| B2 | 546 (4.1) | "2.27 % above" in a paragraph on "single precision" | BF16 arm 2.2675 (the default operands); FP32 arm 2.3003 (`s0_paper_row`, 30 seeds) | name BF16, or 2.30 for single precision |

A1-A3 are double roundings, like the seven corrected this afternoon. To decide (each number is the single rounding of
a median, in a sentence that reads as a bound over every case):

- C1, line 1428, "gain at most 0.016 %": the largest single codebook gains 0.0177 % (NC without revival, seed 3).
- C2, line 1437, "lower at the endpoint of every path, by 0.025 to 2.3 %": per path 0.018 to 2.3 % (smallest:
  PISCES, seed 2); all 35 negative.
- C3, line 1084, "never above Lloyd by more than 0.05 %": the largest median is +0.0517 % (Covertype, k = 1,024).
- C4, line 1423, "at most 9.3×10⁻⁷ F": the maximum is 9.343×10⁻⁷ F; line 1455's "below 9.4×10⁻⁷ F" is the right
  direction.
- C5, line 766, "gains at least as much with a third of the revivals": true at T = 3 (0.36 of the revivals); at
  T = 5 it gains less on the test rows (−0.652 against −0.738 %), and the sentence names no T.

Noted, no change needed: line 774's 468 is the median 468.5 printed half-to-even; line 1546's "about five median rows"
is 4.55. Not a number: lines 1027-1029 still say cost-based revival was not run on the further sets or on the
low-dimensional data.

This check is not part of `verify.py`: its values come from one-off recomputations per number, kept in the record.
Building it into tier 0 would need a recomputation function per number (as tier 0 has for the tables); proposed for
after the corrections, if wanted.

## 3. Step 3: cost-based revival with the rule of 25 November

**Registered**: settings, Davide's gate and prediction and the decision rule in the docstring of
`at_scale/cost_revival_head.py`, committed at d7b7f0d before the code test; the analysis script was written after the
code test and before the run (16ccbc0). **Measured** on the laptop GPU (RTX 3050 Ti), through the library's own
`train()` (Triton backend), seeds 1-5, the stored starts of the three earlier scripts.
Results: `results/2026-11-29_cost_revival_head/` (`runs.jsonl`, 165 runs; `analysis.txt`); code test:
`results/2026-11-29_cost_revival_head_codetest_seed99/`.

**Code.** `third_party/faiss_e_means_b14b3d69/` is `contrib/e_means` at the head of Faiss's main on 29 Nov
(b14b3d69, 25 Nov), copied byte for byte with its manifest and the MIT licence, beside the copy at 6074b69e. Three
commits lie between them: #5958 (assignment under autocast; none here), #5975 (the rule: a pair moves only if the
donor's split gain (2/π)|U| exceeds the candidate's removal cost, and the cost-ordered list stops at the first pair
that does not pay) and #5987 (closing with input of non-unit inner stride; ours is contiguous). **Read**: the diff.

**Arms.** C_cost_head (head, cost-based revival), C_none_head (head, no revival), and C_cost_rep, added by Claude Code:
the stored arm C_cost run again with the 6074b69e copy, to tell a change made by the rule from run-to-run noise.

| | Outcome |
|---|---|
| Gate: C_none_head = stored C_none in train MSE to 1e-6, every seed and configuration | holds (largest 2.2e-16) |
| C_cost_rep against stored C_cost (added, no prediction) | identical in all 55 runs (errors and move counts): cost-based revival through `train()` repeats bit for bit on this GPU |
| P1: C_cost_head within 0.19 % of C_cost in train and held-out error, every seed, on DEEP1M, SPACEV-1M, SIFT1M | holds; the differences are 0.0000 % and the move counts are equal in every seed |
| Sign against the stored H_norev, C_cost_head and C_cost (median of paired differences) | same: DEEP1M −0.149 / −0.202 % (train / aux rows), SPACEV-1M −0.355 / −0.490 %, SIFT1M −0.035 / +0.085 % for both |
| Decision | **"Same"** |

**Tabular sets** (no direction predicted). The new rule changes the runs only on KDD Cup 99: at k = 256 in every seed
it makes fewer moves (354-397 against 395-447); at k = 1,024 it changes seed 3 only, where the run, once it has
parted, ends with 1,646 moves against 1,639. Everywhere else C_cost_head equals C_cost.
Test error of C_cost_head against C_none_head (median of the paired differences), beside the stored C_cost against
C_none:

| Data set | k | C_cost_head vs C_none_head | C_cost vs C_none (stored) |
|---|---|---|---|
| Covertype | 256 / 1,024 / 4,096 | rises: +572.2 / +1,119.2 / +1,530.7 % | rises, the same values |
| KDD Cup 99 | 256 / 1,024 / 4,096 | falls: −71.1 / −79.0 / −68.0 % | falls: −69.1 / −79.0 / −68.0 % |
| Shuttle | 256 / 1,024 | falls: −46.0 / −77.3 % | falls, the same values |

So on every data set the direction is that of the earlier rule: the test error rises on Covertype and falls on KDD
Cup 99 and Shuttle. The pull request's motivating failure (the earlier rule ending far worse than Lloyd on
well-separated Gaussian mixtures) does not show here: on Covertype the new condition never stops a move.

**Proposal for the paper** (not inserted; for Davide). After the sentence proposed in the brief ("Our runs of cost-based revival use the rule of commit 6074b69e."):

```latex
We reran it with the rule of commit b14b3d69 on the same starts: on DEEP1M, SPACEV-1M and SIFT1M
it gives the same codebooks in every seed, and on the tabular data it changes only KDD Cup~99
(fewer moves at $k = 256$), without changing the direction of any comparison.
```

and in `SOURCES.md`: "Section 2.2, the rule of commit b14b3d69 rerun: `results/2026-11-29_cost_revival_head/analysis.txt`
(registered in the docstring of `at_scale/cost_revival_head.py`); `FINDINGS_paper_checks_2026-11-29.md`, section 3."
With this result the sentence of the brief's section 4.1 that says the newer rule was not run no longer applies.

## 4. Step 4: export and clean-room run

**Measured** (laptop):

- **Export** rebuilt from 6cbbc0c with `make_export.sh` into a scratch folder: 600 files, 19.6 MB; the final search
  for the strings of the manifest's section 3 found none. Against the tree Davide pushed (65c0b1d) it adds step 3's
  scripts, runs and pinned copy, the record of the text check and these findings, and changes `README.md`,
  `CITATION.cff`, `SOURCES.md` (the version of 29 Nov, afternoon), `VERIFY.md`, `PREDICTIONS.md`,
  `verify/paper_tables.json` and `verify/recompute.py`. Nothing is removed.
- **Clean room**: that export copied without `.git` into a new folder, a new environment installed from
  `requirements.lock.txt` (pip's cache, nothing downloaded), the DEEP files copied from the working copy, then
  `python verify.py --tier all --label laptop-clean`: **tier 0 PASS** (297 cells, 12 of 12 abstract checks), **tier 1
  PASS** (`probes/test_theory.py` identical to its stored output), **tier 2 PASS** (lloyd25 0.404735, NC without
  revival 0.415531 with 1,126 starved, HK 0.402075 with none), **tier 3 PASS**. Report:
  `replication/laptop-clean_2026-11-29T160107Z/` (no user name, host name or absolute path in it).
- The report is committed in the working copy; the export is rebuilt from that commit and copied into the
  repository folder (files replaced and added, nothing removed), and committed there. Nothing is pushed: Davide
  pushes. The zip for review in the private copy (`release_candidate/`) is still that of 36eb612.

## 5. Evening: the draft of 21:45 (paper_git e1548ed)

Brief pasted by Davide in the evening. The draft: paper_git commit e1548ed ("rev"), `main.tex` SHA-256
`ba6431dc3c152634569e101fb768c9301cfb03101197268e6f44f992a93303bc`, synced from the private copy at 21:46. No table
cell changed; the abstract's last sentence, Sections 2.2, 4.7, 4.8, 6 and 7 and the ten places of section 2 did.

**Step 1, tier 0: PASS** (measured, laptop, in-process). The new snapshot's table rows and captions are identical to
those of a98e7f20; 297 of 297 cells and 12 of 12 abstract checks match; the derived scripts reproduce their outputs.
Commit 7208143.

**Step 2, the new numbers: no mismatch.** Measured: every number recomputed from the stored runs by
`results/2026-11-29_text_numbers_evening/check.py` (its output is `analysis.txt` there).

- Section 4.7, "Cost-based revival on the further sets": the control within 0.021 % (largest 0.0211 %) and exact
  against the release; 11,461 and 6,794 moves (medians); at most three starved (largest 3, SIFT1M); SPACEV-1M −0.355 %
  (−0.3235 to −0.3618) in training and −0.490 % (−0.4438 to −0.5276) held-out; SIFT1M −0.035 % (−0.0159 to −0.0660) and
  +0.085 % (+0.0036 to +0.1354), HK lower held-out in every seed; DEEP1M 0.20 % (−0.2022). All single roundings.
- "The rule of 25 November": the same number of moves in every seed; the errors are identical (difference 0), so
  "less than 0.0001 %" is true; "identical" would be exact.
- Section 4.8, "Cost-based revival on the tabular data": cross-path failure 0.15 to 9 % (0.1468 to 9.0631); mass-based
  revival above no revival in every configuration; on Shuttle and KDD cost-based revival −46 to −79 % (−45.99 to
  −78.98); Covertype factors 6.7, 12, 16 (6.722, 12.192, 16.307) with one seed below no revival at k = 1,024 and 4,096;
  39 to 77 % below HK (−39.21 to −77.27); with b14b3d69, KDD k = 256 −71 % in place of −69 % (−71.13, −69.12).
  Two readings to know: "19 to 227 %" is the release's mass-based rule against the release without revival (R_mass /
  R_none: +18.90 to +227.03); with the pinned code's mass-based rule (C_mass / C_none, the code of the cost arm) it
  is 18 to 257 %. "About as much as mass-based revival" on Covertype: factors 6.7 and 12.2 against 7.8 and 12.3, but
  16.3 against 23.5 at k = 4,096.
- The ten places: A1 30.9, A2 0.20 (with "below it in each of five seeds"), A3 0.55 to 0.90 (0.5535, 0.8950), B1 the
  caption's seeds, B2 2.27 for bfloat16 and 2.30 in single precision, C1 0.018, C2 0.018 to 2.3, C3 "more than
  0.06 %" (largest 0.0517), C4 "at most 9.4×10⁻⁷ F" (largest 9.343×10⁻⁷), C5 "at three epochs": at T = 3 the start
  without cold start gains more than e-means in training (−0.468 against −0.394 %) and on the test rows (−0.448
  against −0.421 %) with 2,466 against 6,875 revivals. All right.
- The other changed lines (abstract, Sections 1, 2.2, 6, 7) restate these results qualitatively or quote the pull
  request (0.19 %); read, nothing to change.

**Step 3, export and clean room** (measured, laptop). The export rebuilt from f7dabff (606 files, 19.8 MB; the final
search found none of the manifest's strings; `SOURCES.md` of 21:24) was copied without `.git` into a new folder, with
a new environment from `requirements.lock.txt` (pip's cache, nothing downloaded) and the DEEP files: `python verify.py
--tier all --label laptop-clean` gives **tier 0 PASS, tier 1 PASS, tier 2 PASS, tier 3 PASS** (tier 2: lloyd25
0.404735, NC without revival 0.415531 with 1,126 starved, HK 0.402075 with none, as in the afternoon). Report:
`replication/laptop-clean_2026-11-29T205915Z/`. The export is rebuilt from the commit that adds this paragraph and
committed in the repository folder; Davide pushes.
