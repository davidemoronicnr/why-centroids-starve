# The verification kit and the public package (brief of 29 Nov, Part II)

*29 November 2026, late morning. Claude Code on the laptop, from the brief of 29 Nov, blocks 4-7. Part I is
reported in `FINDINGS_last_data_2026-11-29.md`. Nothing was pushed, no remote was added, no repository was created.*

Status labels as in the other documents. Everything below was run on the laptop: WSL 2 on Windows 11, RTX 3050 Ti
(4 GB), Python 3.12.3. One native Windows run is marked as such.

## 0. In short

1. **The kit works on the laptop from a clean copy**:
   - a fresh environment built from `requirements.lock.txt`, entirely from pip's cache, no download;
   - tier 1 (the tests) PASS in 248 s;
   - tier 2 (the central claims, recomputed on the CPU by the independent NumPy implementation at the reduced size)
     PASS in 167 s;
   - tier 3 (the GPU rerun of seed 1) PASS in 183 s.

   **[measured]**
2. **Tier 0 FAILS, on exactly five numbers of the paper, each rounded twice.** These are four table cells and one
   number of the abstract (section 2). Every other number of the nine tables (293 of 297 cells, 347 numbers) and of
   the abstract follows from the stored outputs. Both companion scripts reproduce their outputs byte for byte. The
   kit reports the five as they are; correcting them is Davide's call, in `paper_git/`, after which the snapshot is
   extracted again. **[measured]**
3. **The two implementations of the weighted rule agree**: `emeans_np.py` against `gpu_driver.py`, same start and seed,
   reduced size. They differ by −0.0086 % in train MSE, and starve 0 and 0 clusters. **[measured]**
4. **The refactor of the Kish lines failed its pass mark by a hair**:
   - the paper's test rows −0.0016 % and the auxiliary rows +0.0013 %, against 0.0013 %; train −0.00015 %;
   - in PyTorch's deterministic mode the old and new drivers agree bit for bit, so the difference is run-to-run
     roundoff of atomic additions, not the refactor.

   **[measured]**
5. **Native Windows (tiers 0 and 1)** was run with a Windows Python found on the laptop. Tier 0 gives the same five
   mismatches. Tier 1 PASS (the GPU test skipped) once the one printed timing of `test_theory.py` is masked
   (section 3). **[measured]**
6. **The export**: `~/why-centroids-starve/`, outside the working copy and outside private cloud folder, git initialised without
   a commit. Size and the final search in section 5.

   For review, the zip is `release_candidate/why-centroids-starve_2026-11-29.zip` in the private copy, with its
   file list.
7. **Awaiting Davide**: the repository's name, the licences, the commit identity, and the five numbers of the paper
   (section 6).

## 1. Block 4: the tests

All in `tests/`. They run with `pytest` or through `verify.py` (tier 1), which needs no `pytest`.

- **The Kish recursion** (`tests/test_kish.py`).
  - The lines for Q and the weight in `at_scale/gpu_driver.py` were factored into `kish_start`, `kish_weight`,
    `kish_update` and `kish_split`, without changing the arithmetic (commit 02944f5). The test reads them from
    `gpu_driver.py` itself.
  - On a simulated stream (six centroids, 48 updates of the library's cosine schedule, three splits), m = N²/Q equals
    (Σw)²/Σw² of the explicit per-row weights to 1.0e-15 relative. The pass mark was 1e-9.
  - The convention at a split, stated in the test: donor and child each keep half the donor's weights, so both keep
    its m.

  **[measured]**
- **Seed 1 of H_norev with the refactored driver** (`at_scale/kish_refactor_check.py`,
  `results/2026-11-29_kish_refactor_check/`): train −0.00015 %, paper −0.0016 %, aux +0.0013 %, starved 0 = 0.
  - Against the brief's 0.0013 % it **failed**, by a hair on the two test sets.
  - The stored record of repeat runs of the old driver shows the same seed varying by 0.0016 % on the test rows
    (`results/2026-11-23_repeatability/analysis.txt`).
  - The diagnosis written after it (`at_scale/kish_refactor_diagnosis.py`, `results/2026-11-29_kish_refactor_diagnosis/`,
    reduced size, deterministic mode): the old and new drivers agree bit for bit, for H_norev and for H_rev (which
    exercises `kish_split`), and each repeats itself bit for bit.

  **[measured]**
- **The two implementations** (`tests/test_two_implementations.py`; one stored run in
  `results/2026-11-29_two_implementations/result.json`).
  - Setting: DEEP1M, 250,000 rows, k = 4,096, T = 3, seed 99, the same start; B = 16,384 and α₀ = 0.36655 from the
    library; weighted rule, no revival.
  - Train MSE: `gpu_driver` 0.401857, `emeans_np` 0.401823, **−0.0086 %**. Starved clusters: **0 and 0**. No pass
    mark was set.
  - Their shuffles differ (torch against NumPy), so this compares two runs of the same rule, not one trajectory.

  **[measured]**
- **Section 3's identities** (`tests/test_identities.py`; 200,000 replicates, d = 5, twelve weighted rows). Each lies
  well within the four-standard-error tolerance:
  - E‖x − c‖² = tr Σ (1 + 1/m): z = +1.05;
  - the factor m/(m + 1) gives tr Σ: z = +1.05;
  - a row inside the centroid, tr Σ (1 + 1/m − 2a): z = −1.31.

  **[measured, Monte Carlo]**
- **Section 5** (`tests/test_section5.py`, float64):
  - Lemma 1 and eq. (δ) hold to 4.7e-16 on 25 random instances, including both parts of the lemma.
  - The tie example (rows −1, 0, 1; k = 2): two minima at 1/6, the symmetric saddle at 2/9, and a merge level on a
    grid of step 1/600 of 0.222222.
  - The certificate is never below the exact one-dimensional merge level in the 11 cases of the first data set of
    probe 12b (part 2), and the recomputed merge levels and barriers equal the stored ones to 1e-12.

  **[derived and measured, toy]**
- **`probes/test_theory.py`**: its output equals `probes/test_theory.txt` byte for byte in WSL (3 min 43 s). On native
  Windows only the one printed wall-clock time differed (0.1 s against 0.2 s); the comparison now masks it.

## 2. Tier 0: the mismatches, for Davide

Recomputed from the stored outputs and compared with the snapshot of `paper_git/main.tex` (SHA-256 `0928c962…cb59`,
the hash the brief gives). A cell matches when the recomputed value rounds to the printed one.

| where | printed | recomputed | the stored analysis prints | cause |
|---|---|---|---|---|
| Table 1, independent batches, test | +3.12 | +3.1146 | +3.115 % (`results/2026-11-21_s1_starvation/analysis.txt`) | rounded twice; once gives +3.11 |
| Table 2, independent batches, T = 5, train | +1.07 | +1.0645 | +1.065 (`results/2026-11-22_s3_table/analysis.txt`) | rounded twice; once gives +1.06 |
| Table 8, Shuttle k = 256, HK test | −5.7 | −5.646 | −5.65 % (`results/2026-11-23_sn_negative/analysis.txt`) | rounded twice; once gives −5.6 |
| Table 9, h-means, depth range, upper end | 0.12 | 0.1146 | 0.00115 as a fraction (`results/2026-11-23_landscape_certificate/analysis.txt`) | rounded twice; once gives 0.11 |
| Abstract, "13.7" (SIFT1M, starved without revival) | 13.7 | 13.6475 | Table 4 prints 13.65 | rounded twice; once gives 13.6 |

The table cells are row and column of `verify/paper_tables.json`; the per-cell record is in the report's `cells`.

Also listed by tier 0:
- 39 cells within min(1e-3, a tenth of the last digit) of a rounding boundary; they match, and are in the report.
- 20 numeric cells not recomputed, all labels ("Lloyd, 25 iterations", "updates 1--5", the D values heading Table 7's
  rows).
- No table cell quotes another paper. The abstract's "about two passes" is the e-means paper's and is listed as not
  checked.

Two rules were inferred, not read from a stored file, and are written in `verify/recompute.py`:
- Table 8's D uses the clusters of 20+ rows (the asterisk) where fewer than two clusters reach 200 rows;
- Table 7's first row is the largest of the medians for D = 2, 4, 8.

## 3. Tiers on the laptop (block 6)

The clean room was a copy of the export built from commit 3508c5f (526 files, 17.4 MB), made without `.git`. The export has no commit by design,
so it cannot be cloned.
- It was copied into a new folder.
- A new virtual environment was built from `requirements.lock.txt`: 77 packages, all from pip's cache.
- The DEEP1M files were copied from the working copy.
- `verify.py --tier all --label laptop-clean` was run.

The report is in the export as `replication/laptop-clean_2026-11-29T1043Z/`.

| tier | outcome | time | notes |
|---|---|---|---|
| 0 | **FAIL** | 0.1 s | the five numbers of section 2, nothing else |
| 1 | PASS | 248 s | 10 of 10; the GPU test ran |
| 2 | PASS | 167 s | lloyd25 0.404735 (10 starved), L_norev 0.415531 (1,126), H_norev 0.402075 (0): identical to `results/2026-11-29_tier2_reference/result.json`; C1-C4 hold |
| 3 | PASS | 183 s | `reproduce_central.sh` as it is: every number within tolerance of the stored laptop run; C1-C4 hold |

The clean room found three defects of the kit, fixed in the working copy and in the final export. None changes a
number:
- **The lock lacked `Pygments`**, a dependency of `pytest`; pip resolved it.
- **Two runs in the same minute collided** on the report folder's name; it is now stamped to the second.
- **`test_theory.py` prints one wall-clock time**, which made its comparison depend on the machine's speed; it is now
  masked.

Tier 2 runs at the reduced configuration because, at the paper's setting, one Lloyd iteration of `emeans_np` takes
109 s on the laptop's four cores, about 45 minutes for Lloyd 25 alone. The brief allows this fallback, and the claims
C1-C4 hold there with the independent implementation.

The two optional modes of tier 3 (`at_scale/reproduce_more.py`: all five seeds; SPACEV-1M and SIFT1M) were run once,
on DEEP1M seed 2 and SPACEV-1M seed 1 (`results/2026-11-29_reproduce_more_codetest_*`). They are exact repeats of the
stored laptop runs, and their claims hold.

**Native Windows.** The Windows Python 3.12.8 of the laptop (NumPy 2.1.3, SciPy 1.15.1, PyTorch 2.6.0 for the CPU) ran
the export from WSL's file system:
- tier 0: FAIL with the same five numbers, 1.2 s (`replication/laptop-windows-native_2026-11-29T1054Z/`);
- tier 1, first run: every test passed except the comparison of `test_theory.py`, whose only difference was the
  printed time; the GPU test was skipped (`replication/laptop-windows-native_2026-11-29T105523Z/`);
- tier 1 after the fix: **PASS**, 9 of 9 tests; the GPU test was skipped (no CUDA). 376 s, slower than in WSL
  because the files are read over WSL's network path (`replication/laptop-windows-native_2026-11-29T111145Z/`).

## 4. Block 5: what was built

- **`verify.py`** at the root: tiers 0-3, pure Python and `pathlib`.
  - It writes `replication/<label>_<UTC time>/report.txt` and `report.json`.
  - User name, host name, home directory and the repository's absolute path are replaced in everything it writes;
    the label stands for the machine.
- **`verify/`**:
  - `extract_tables.py` and `paper_tables.json`: the snapshot of the nine tables and of the abstract, with the
    SHA-256 of `main.tex`;
  - `recompute.py`: every table recomputed from `results/`, and the abstract's numbers;
  - `tier2.py`;
  - `derived/`: the two companion scripts of `paper_git/` with their stored outputs, rerun unchanged
    (`derived_pairs.py` with the results path);
  - `predictions_index.py`.
- **`tests/`** (block 4); **`at_scale/reproduce_more.py`** (tier 3's options); **`requirements-verify.txt`**;
  **`VERIFY.md`** (one page).

## 5. Block 7: the export

`bash make_export.sh` (`release/make_export.py`) builds the export.
- **What it copies**: the git-tracked files of `RELEASE_MANIFEST.md`, revised on 29 Nov (its new first section).
- **What it adds**:
  - `README.md`, `LICENSE`, `LICENSE-docs`, `CITATION.cff` from `release/`;
  - `SOURCES.md` from `paper_git/` (dated 29 Nov 10:05 CET);
  - `PREDICTIONS.md`, generated: 139 outcome lines held, 54 failed, and 5 checks stored as JSON.
- **What it replaces** in the copy of every text file:
  - the laptop's and the DGX's host names;
  - the Linux user name and the absolute paths of the working copy and the home directory;
  - the DGX login, host and user;
  - the private cloud folder paths and the word "private cloud folder";
  - the other project's name.

  The stored files are not touched.
- **The final search** covers those strings, the home-directory prefix of Linux paths and the owner's personal e-mail
  address. It printed "none left".
- The final export: 537 files, 17.6 MB; 122 replacements in text files (72 of the laptop's host name, 14 of the
  DGX's, 22 of the user name, 10 of the working copy's path; the rest private cloud folder, the other project and the DGX
  login); final search: none left. These figures are printed by `make_export.sh` and stored beside the export in
  `why-centroids-starve_export_report.json`.

**`third_party/faiss_e_means_6074b69e/` is in the export**, with Faiss's MIT `LICENSE`, unchanged and checked against
its `MANIFEST.sha256`.
- `at_scale/cost_revival*.py` need it, hence a row of Table 6 and blocks 1-2 of 29 Nov.
- Fetching by commit would make the package depend on git, the network and GitHub keeping the commit.

**Left out**:
- section 2 of the manifest;
- `audit_phase1_dm1/`, `paper_mari_emeans/`, `paper_git/` (except `SOURCES.md`);
- `CROSSCHECK_DM1_*.md`, the brief, `logs/`, `bibliography/`;
- three machine helpers (`dgx_launch.sh`, `dgx_pull.sh`, `keep_awake.sh`);
- GitHub's HTML release page;
- the manifest itself.

## 6. For Davide (proposals, nothing done)

- **Repository name**: `why-centroids-starve` (the folder's name).
- **Licences**: MIT for the code (`LICENSE`), CC BY 4.0 for documents and stored outputs (`LICENSE-docs`), in the name
  of "the authors"; `CITATION.cff` lists Davide Moroni and Maria Antonietta Pascali. All are proposals.
- **Commit identity**: a commit in the export would carry the git configuration of this machine, the name "Davide
  Moroni" with his ISTI address. It becomes public with the first commit.
- **`third_party/`**: included (section 5). The alternative is a fetch script with the commit and the SHA-256 manifest.
- **The five numbers of section 2**: correct them in `main.tex` (Overleaf), then rerun
  `python verify/extract_tables.py paper_git/main.tex verify/paper_tables.json`. Tier 0 then passes.
- **Sentences for the paper, as notes only.**
  - Data and code: "The scripts, the predictions registered before each run, the stored outputs behind every table
    and figure, and a kit that recomputes every table from them are available at <URL> (tag <TAG>). The data sets are
    public and are downloaded by the scripts, which check their SHA-256 values or the published fingerprints."
  - Last bullet of the limitations: "Every table was recomputed from the stored outputs, and the central comparison
    was rerun on a second machine by a co-author with the released kit; this is not an independent replication."
    Use it only once Maria Antonietta's report is back; until then, "...was rerun from a clean copy of the release on
    the authors' machine".

## 7. Davide's answers after the stop (29 Nov)

- Correcting the five numbers of section 2 in `main.tex`: ok (Davide, on Overleaf). The snapshot is extracted again
  afterwards.
- Repository name `why-centroids-starve`, MIT and CC BY 4.0, `CITATION.cff` as proposed: ok.
- Commit identity as printed by `make_export.sh`: ok.
- The sentence on the rerun by a co-author: to be written in the paper now (Davide). It is true once Maria Antonietta's
  report is in `replication/`.
- Block 2: after an explanation, Davide waived the cross-path check of the gate. The reading is "Also hurts (Covertype
  256, 1,024, 4,096)" (`FINDINGS_last_data_2026-11-29.md`, section 4.1).
- Data and code: the paper's present statement (code not yet public, release planned) stays as it is for now.
- `third_party/`: no answer yet; it stays in.
- Repository: created by Davide, private until Maria Antonietta's rerun (the plan of the brief):
  `https://github.com/davidemoronicnr/why-centroids-starve`. He committed the export of a114228 and pushed it (its
  first commit, 29 Nov, 13:58). At his request the address was then added to `release/README.md` and
  `release/CITATION.cff` (`repository-code`), with an exemption for that one address in `release/make_export.py`
  (manifest, section 3). The export and the zip for review were rebuilt from the commit that adds this line; they
  differ from the pushed tree in `README.md`, `CITATION.cff` and this file only.
