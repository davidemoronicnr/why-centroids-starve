# The text of 3 December against the kit, three fixes of the kit, and the last round of reruns (3 December 2026)

*Work order of 3 Dec, afternoon, steps 1-5, with step 1 again on the corrected text (13:45), carried out by Claude Code in the working copy, on the laptop, and by ssh on the Jetson AGX Orin and on one
A100 of the DGX. Labels: **read** (in the files), **measured** (run here, machine named), **derived**.
The optional last step of the work order (Lloyd five times on the A100) was not run: Davide asked for steps 1-5.*

## 0. In short

- **Step 1, first pass** (paper_git 4d92a21, `main.tex` 143b86c2; 12:50-12:59, commit b9a9d98). The text was not the one the work
  order named: Davide had merged an Overleaf edit of 05:14 UTC into the chat's text. Tier 0 passed after one phrase of
  an abstract check was adapted. One statement of fact did not match the repository (what failed on the Jetson), so
  the work stopped there, as the work order asks. Also reported: the description of tier 1 left out two checks; the
  base of 0.054 %; the abstract was 1,939 characters in the arXiv form (limit 1,920); a `% TODO` of Section 3 could go.
- **Steps 2 and 3** (13:05-13:26, commits 86007a5 and 54df5f2, while Davide fixed the text): three fixes of the kit and the public copy of
  `SOURCES.md` (sections 2 and 3).
- **Step 1, second pass** (paper_git 5fd58d8, `main.tex` 3c50decc; 13:28-13:32, commit 8d783fe): tier 0 passes after one more phrase
  was adapted; the abstract is 1,908 characters; every changed statement matches the tests and the reports.
  Davide's later commit 96189e8 changes only `README.md` and `ARXIV_CHECKLIST.md` of the paper's folder.
- **Step 4** (the export of commit 6285a66; runs started 13:49-13:53 CET): the four tiers pass on the laptop from a
  clean copy, on the Orin and on one A100 (section 4). The tolerance line of tier 3 reads FAIL on the Orin and the
  A100, as expected: Lloyd's training error is 0.0022 % and 0.0045 % below the laptop's (tolerance 0.002 %); every other
  number is within it. C1-C4 hold in all ten tier 3 runs in `replication/` that computed, old and new; the other two
  are the Orin's attempts that stopped on `curl`. The Orin's two runs with 12 CPUs online agree to the ninth digit;
  the 0.053 % of the paper's list of limits is between the morning run, with 8 CPUs online, and the later ones.

## 1. Step 1: the text against the kit (measured, laptop)

**First pass**, on the committed text of 4d92a21 (Unix line ends; the synced checkout had Windows line ends, same
text). Record: `results/2026-12-03_paper_text/`.
- The snapshot `verify/paper_tables.json` was extracted again: the nine tables are unchanged, the abstract carries
  the same numbers in another wording.
- Tier 0 first failed with "phrase not found": the abstract read "persistence bound below $10^{-6}$" where it read
  "bound of". The phrase the check looks for was changed; what it compares (`hb < 1e-6`) was not. Then PASS: 297
  cells, 12 of 12 abstract checks.
- The new passages against `replication/` (`check_passages.py`, `.txt`): the numbers matched (81, 4,754 and 4,673;
  the thresholds of C1-C4; the same three tier 2 errors in all eight reports of four machines; C1-C4 held in the seven
  tier 3 runs that computed). The text's account of the Jetson did not: "a first run failed one check of tier 1 …
  the failed one included", while the repository holds three failed reports from the Jetson (two attempts that
  stopped with exit 127 because `curl` was missing, then the tier 1 failure) and three from the laptop of 29 Nov.
- Reported besides: tier 1 also runs the two implementations of the weighted rule and the probe's comparison, which
  the text did not name; 0.054 % took the later run as base, while the 0.013 % of the same item takes the earlier
  one (0.05349 %, so 0.053); the abstract was over arXiv's limit; the `% TODO` of Section 3 asked what probe 10b
  logs, and `probes/probe10b_threshold.py` logs W/2 and varies B at a fixed step.
- A read-only `git status` in the paper's synced folder probably refreshed its index file at 12:51 (a cache of file
  times; no content or commit changed). Later reads there used `git --no-optional-locks`.

**Second pass**, on 3c50decc (the five changes of section 7 of the work order). Record:
`results/2026-12-03_paper_text_3c50decc/`.
- Tier 0 first failed on "0.1--0.2\% lower on held-out data", which lost "lower"; the phrase was adapted, the
  comparison kept. Then PASS: 297 cells, 12 of 12; the snapshot matches the file on disk.
- `check_text.py`, `.txt`: the abstract is 1,908 characters in the checklist's form; the references of the tier 1
  sentence print Section 3, Lemma 1 and Section 5.2; `tests/test_two_implementations.py` sets no pass mark, prints
  both results in every report made with a GPU and is skipped without CUDA (the second author's computer and native
  Windows on the laptop); the Jetson's first two attempts stopped on `curl: command not found`; its first complete
  run failed check 10 of 10 of tier 1, the probe; the six reports with a failed tier are tracked by git; 0.053 % is
  the later run relative to the earlier (−0.05349 %).
- Remark, not a mismatch: a third attempt on the Jetson (`…T054242Z`) stopped before writing anything; the text's
  "the first complete run" is accurate.
- The docstring of `check_text.py` gave 13:35 as the time it was written; the commit (8d783fe, 13:32) showed that
  wrong, and it was corrected to 13:31 after the run (text only, said in the docstring).

## 2. Step 2: three fixes of the kit (commit 86007a5)

- **a. The scrub of `report.json`.** `verify.py` now scrubs every string of the report before serialising and the
  serialised text again; each private string is also searched as `json.dumps` writes it (backslashes doubled,
  non-ASCII escaped) and with forward slashes, and on Windows without regard to case. `tests/test_report_scrub.py`
  (four tests, in tier 1) builds a made-up Windows machine with a non-ASCII user name and a made-up macOS machine;
  the Windows test fails against the old scrub (checked in memory, not stored). Its made-up paths avoid a Linux home
  folder, whose prefix the export refuses.
- **b. `VERIFY.md`.** "Native Windows is untested here" became what was run: tiers 0 and 1 on the laptop (tier 2
  not run there), tiers 0-2 on the second author's computer. A paragraph before the commands says to replace
  `pc-yourname` with a label of one's own, the same for every tier on one machine.
- **c. `FINDINGS_jetson_2026-12-03.md`.** "The ten tests" (three places) corrected to twelve, each place marked with
  the time; section 7 notes that the scrub fix was made.
- All tests of `tests/` pass on the laptop (16, 91 s).

## 3. Step 3: the public copy of `SOURCES.md` (commit 54df5f2)

`release/make_export.py` (`public_sources`) marks each citation of a file that stays private with "(private)" and
adds a note under the title. Private: `bibliography/`, `audit_phase1_dm1/` and two of its files cited by bare name,
`CROSSCHECK_DM1_…`, `PATH_TO_ARXIV_…`, `ARXIV_CHECKLIST.md`, the paper's `references.bib` and `main.tex`, and any
cited file that exists in the working copy but is not exported. On the `SOURCES.md` of 3 Dec: 22 citations on 14
lines, all on other works, derivations or the preparation of the text; no number measured in this work rests on a
private file alone. A citation that is neither exported nor known to be private is printed by the export (none).

## 4. Step 4: the last round (measured)

Record: the reports `replication/laptop-clean_2026-12-03T125257Z`, `replication/jetson-agx-orin_2026-12-03T124911Z`,
`replication/nvidia-a100_2026-12-03T125152Z`, and the check across all reports in `results/2026-12-03_last_round/`.
The kit was the export of the working copy at 6285a66 (steps 2 and 3 in, the snapshot of 3c50decc), run as in the
morning (`FINDINGS_jetson_2026-12-03.md`):
- **laptop**: a new folder, an environment made from `requirements.lock.txt` (pip's cache), the DEEP files copied in,
  `verify.py --label laptop-clean --tier all`, with a guard against standby;
- **Orin**: a new folder, Davide's interpreter of the morning, a copy of the morning's data, `LD_LIBRARY_PATH` for
  cuDSS, caches in `/tmp`, started with `setsid nohup`; no sudo, no installs, nothing deleted there (the folder of
  the run and its logs in `/tmp` stay on the Orin, as the morning's do);
- **A100**: one GPU visible (GPU 6), a new environment from the lock file (`pip freeze` equal to it), the DEEP
  training file cut from the DGX's copy; the report was brought back, checked by SHA-256, then the folder deleted on
  the DGX.

| tier | laptop (clean copy) | Orin (12 CPUs) | A100 |
|---|---|---|---|
| 0 | PASS, 0.1 s | PASS, 0.4 s | PASS, 0.1 s |
| 1 | PASS, 255 s | PASS, 438 s | PASS, 246 s |
| 2 | PASS, 327 s | PASS, 192 s | PASS, 123 s |
| 3 | PASS, 202 s | PASS, 210 s | PASS, 35 s |
| tolerance line of tier 3 | PASS | FAIL: Lloyd train −0.0022 % | FAIL: Lloyd train −0.0045 % |

- Tier 1: 17 checks on each machine (16 tests, among them the four of `tests/test_report_scrub.py`, and the probe
  compared by content: residuals 4.3e-11 to 6.0e-16 on all three, against bounds 1e-7 and 1e-13).
- Tier 2: training errors 0.404735, 0.415531, 0.402075 and 10, 1,126, 0 starved on all three, as in every earlier
  report.
- Tier 3: NC without revival starves 4,636 (laptop), 4,673 (Orin) and 4,680 (A100) of 16,384; H without revival 0.
  The Orin repeats its run of 09:58 UTC to the ninth digit. The A100's Lloyd train is 0.0045 % below the laptop's
  and 0.0040 % below the stored A100 run of 23 Nov (the morning's A100 run: 0.0026 % and 0.0022 %). All other numbers
  are within the registered tolerances. The tolerance stays as registered (Davide, 3 Dec); its FAIL is reported, not a failure.

**C1-C4 in every tier 3 report** (`tier3_all_reports.txt`): twelve tier 3 runs in `replication/`. Two have no result
(the Orin's attempts 053831Z and 053953Z, exit 127, `curl: command not found`); in the other ten (five on the laptop,
three on the Orin, two on the A100) the four claims hold, recomputed from each `result.json`: NC without revival
starves 28.26-29.02 %, H 0 clusters, H's training error 0.709-0.718 % below Lloyd's, NC's 2.56-2.63 % above. The
sentence of "Data and code" ("In every GPU run … the four claims that tier 3 checks held") holds, with the two
attempts that did not compute, which the same paragraph describes.

**Repeatability at a fixed configuration** (measured; the script and its prediction were written before the run):
- Orin: the runs of 09:58 and 12:49 UTC, both with 12 CPUs online, agree to the ninth digit in every arm and
  measure. The morning run (05:43 UTC, 8 CPUs online, another power mode) differs from both by 0.05349 % in the
  training error of NC without revival and by 81 starved clusters. What made the difference, the CPU count or
  something else the power mode changes, these runs cannot separate.
- Laptop, five runs with 8 CPUs: NC without revival ends in one of two codebooks (4,630 or 4,636 starved),
  0.00019 % apart in training error but 0.071 % on the paper's test rows and 0.028 % on the auxiliary rows; Lloyd's
  within 0.00003 %; H without revival in one of two states 0.00015 % apart.
- A100, two runs on GPU 6: NC without revival identical; Lloyd's 0.0019 % apart, H without revival 0.0055 %.
- The paper's sentence in its list of limits ("Runs without revival are not exactly repeatable on every GPU either:
  on a Jetson AGX Orin, two executions … differ by 0.053 % …") is true of those two executions, but they differ in
  the CPUs online, and at a fixed configuration the Orin repeats exactly. Derived, for Davide: the laptop is the
  example at a fixed configuration (two codebooks, 6 starved clusters and 0.071 % on the test rows apart); or the
  Orin's sentence could name the change of configuration. Not changed here (`paper_git/` is not written from here).

**Not done** (as agreed or outside the work order): the optional run of section 5 (Lloyd five times on the A100);
a rerun by the second author; the repository stays private, without a tag, and nothing was pushed (*added 15:46
CET:* Davide then pushed it, without a tag; *added in the evening:* before it is made public, its history is
replaced by one commit, the release);
`replication.zip` (the second author's archive) stays untracked and out of the export.
