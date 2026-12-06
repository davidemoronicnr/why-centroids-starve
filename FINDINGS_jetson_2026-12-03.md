# The verification kit on an NVIDIA Jetson AGX Orin (3 December 2026)

*Work order of 3 Dec, 10:30, steps 0-6, carried out by Claude
Code in the working copy, on the laptop and, by ssh, on the Jetson. Labels:
- **seen**: reported by Davide from his terminal;
- **read**: read in the files;
- **measured**: run here, with the machine named;
- **derived**: follows from the code or from arithmetic.

Nothing here touches the paper's claims. It is about the kit that checks them.*

*Corrected on 3 Dec, 13:20 CET: tier 1 of the kit of c3e6eb2 runs
twelve test functions of `tests/`, not ten, as its reports list; the three places are marked. Nothing else changed.*

## 0. In short

- **Step 0** (read). The draft of `paper_git/main.tex` of 29 Nov, evening (SHA-256 `ba6431dc…03bc`, unchanged since)
  was checked on 29 Nov:
  - the snapshot `verify/paper_tables.json` is of that file;
  - tier 0 passed (commit 7208143);
  - the numbers of the three new paragraphs and of the ten corrected places matched
    (`results/2026-11-29_text_numbers_evening/`, commit 14b2796). No mismatch.

  The private cloud folder copy of the snapshot was older only because nothing had been synced since. Tier 0 passes again in
  both runs below.
- **The morning's first full run on the Orin failed tier 1** (seen, read). The cause was the kit's way of comparing
  `probes/test_theory.py` with its stored output: character by character. Two residuals at rounding level came out
  with another second digit (1.7e-09 as 1.8e-09, 1.3e-15 as 1.1e-15). Every boolean, count and printed value was
  identical. The other tiers passed.
- **The comparison was changed afterwards** (`verify/probe_compare.py`):
  - every character is still compared, except the time and the five residuals;
  - the residuals are checked against bounds set from the library and measured on its own data: 1e-7 for
    |F(saddle) - death| / death, 1e-13 for |Lloyd(minimum) - birth| / birth.

  The new comparison passes on the laptop, on the Orin, and on the laptop with narrow kernels. Ten altered copies
  fail, each at the altered line, and a test keeps them.
- **The morning's tier 3 on the Orin exited with 0** (C1-C4 hold). Its report also says "Numbers within tolerance of
  the laptop's runs: FAIL". Lloyd's training loss is 0.00202 % from the laptop's, against a tolerance of 0.002 %
  (0.0016 % from the A100's). Every other number is within tolerance.
- The other fixes of the kit:
  - `curl` named, and checked by `reproduce_central.sh`;
  - which platforms the lock files are for, and the line for other machines;
  - a section on the Jetson;
  - a failing tier 3 shows its error;
  - the report carries tier 3's numbers;
  - `VERIFY.md` now says what tier 3 PASS means: C1-C4 hold, with the tolerance reported apart.
- **After the fixes**, the export of commit c3e6eb2 was run on both machines (measured):
  - **laptop**, clean copy: **tier 0 PASS, tier 1 PASS, tier 2 PASS, tier 3 PASS**; every number of tier 3 is within
    tolerance;
  - **Orin**, a new folder, the morning's environment: **tier 0 PASS, tier 1 PASS, tier 2 PASS, tier 3 PASS**.

  On the Orin, tier 1's probe printed the morning's two residuals, within their bounds, and every other character as
  stored. Tier 3 again has Lloyd's training loss just outside the tolerance (0.00224 %); C1-C4 hold.
- **Afternoon (section 7):** the same export on one A100 of the DGX, in a clean environment from the lock file
  (Davide's request). All four tiers pass.
  - Tier 1: on the DGX's AMD EPYC 7742, which is x86-64, the probe prints the Orin's two residuals, not the stored
    ones. The old comparison would have failed there too.
  - Tier 3: Lloyd's training loss is 0.0026 % below the laptop's and 0.0022 % below the stored A100 run.

  A co-author's run on native Windows 11 (2 Dec, kit of 9557b3d) passes tiers 0, 1 and 2; there is no NVIDIA GPU
  there, so tier 3 was not run.

## 1. The machine

The Jetson AGX Orin (read in the reports and measured by ssh on 3 Dec):
- JetPack 6.2.3, Jetson Linux R36.5.2 (`/etc/nv_tegra_release`: R36, revision 5.2), Linux 5.15.199-tegra, Ubuntu
  22.04, aarch64;
- GPU "Orin" with 61.36 GiB shared memory; Python 3.10.12;
- the environment `.venv-gpu` of the morning: PyTorch 2.11.0 for CUDA 12.6, faiss-cpu 1.16.0, NumPy 2.2.6, SciPy
  1.15.3, pytest 9.2.0, no Triton.

It differs from the environment of the stored results in every layer (ARM64, Orin GPU, PyTorch 2.11.0 against 2.15.0,
CUDA 12.6 against 13.2, NumPy 2.2.6 against 2.5.5).

Two observations on the machine (measured, 3 Dec):
- **CPUs.** The morning's report records 8 logical CPUs; at 10:25 there were 12 online in power mode MAXN. The power
  mode was changed between the two runs. The Jetson had been restarted at about 09:36 (up 49 minutes at 10:25),
  which also emptied `/tmp`.
- **cuDSS.** In a non-interactive shell PyTorch does not import: `libcudss.so.0` is not found. With
  `LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/libcudss/12` it imports and sees the GPU, as the work order foresaw.

## 2. The morning (seen and read)

The kit was the zip of the repository's main branch, at Davide's push of 29 Nov, afternoon (9557b3d). Its sizes match
that commit, and it has no report of the evening. Its `verify.py`,
`probes/test_theory.py`, `probes/test_theory.txt`, `probes/emeans_theory.py` and `reproduce_central.sh` have the
same SHA-256 as those of the working copy before today's changes (read).

The report folders, copied into `replication/` byte for byte (SHA-256 compared with the Jetson's):

| folder | what it is |
|---|---|
| `jetson-agx-orin_2026-12-03T053831Z` | tier 3 alone: `reproduce_central.sh` exit 127 after 3.4 s (no `curl`) |
| `jetson-agx-orin_2026-12-03T053953Z` | the same again |
| `jetson-agx-orin_2026-12-03T054242Z` | empty (a run stopped before writing). Git does not hold an empty folder: it is in the working copy and on the Jetson only |
| `jetson-agx-orin_2026-12-03T054332Z` | all four tiers: tier 0 PASS (0.3 s), **tier 1 FAIL** (545.1 s), tier 2 PASS (218.4 s), tier 3 PASS (621.5 s) |

The work order named the second and the fourth; the first and the third were also there, and are kept.

In the full run:
- **Tier 0**: 297 table cells (347 numbers) match, 0 do not; abstract 12 of 12.
- **Tier 1**:
  - the nine tests of `tests/` pass;
  - the comparison of `probes/test_theory.py` with its stored output fails (470.0 s);
  - the report's `message` is empty: it kept neither the output nor the lines that differ.
- **Tier 2**:
  - lloyd25 0.404735 with 10 starved, L_norev 0.415531 with 1,126, H_norev 0.402075 with none;
  - each +0.00000 % and +0 starved against the laptop's reference;
  - C1-C4 hold.
- **Tier 3**: exit 0; its numbers are in section 5.

## 3. Why tier 1 failed

**The diff** (seen in the morning; measured again at 09:25 UTC with the same environment, after `/tmp` had been
emptied: `results/2026-12-03_jetson/test_theory_orin.txt` and `.diff`):
- Line 5 (k = 2 in the plane): max |F(saddle) - death| / death is 1.8e-09, against 1.7e-09 stored; max
  |Lloyd(minimum) - birth| / birth is 1.1e-15, against 1.3e-15.
- The morning's output also printed 0.3s for the time of line 6, which `verify.py` masks; the rerun printed 0.2s.
- Every other character of the 18 lines is identical: the bars to three decimals, the counts of dichotomies and
  edges, the nine rows of the Monte Carlo table and its 2.8 %.

**The same on x86-64** (measured on the laptop, 3 Dec, `results/2026-12-03_jetson/`):
- As is (NumPy 2.5.5): identical to the stored output byte for byte (3 min 55 s).
- With NumPy's dispatched kernels disabled (`NPY_DISABLE_CPU_FEATURES="X86_V3 X86_V4 AVX512_ICL AVX512_SPR"`) and
  OpenBLAS held to its Nehalem core (`OPENBLAS_CORETYPE=NEHALEM`), both checked to take effect: three residuals
  change (1.8e-09, 1.0e-15, 3.7e-16) and nothing else does. These are the same three changes the chat measured in its
  sandbox.

So the comparison fails on one machine as soon as the order of the floating-point operations changes.

**The size of the residuals** (measured on the laptop, `bound_residual_floor.txt` and `bound_lloyd_kappa.txt` in
that folder):
- **|F(saddle) - death| / death.** The death level of a bar is the maximum of a concave function g, found by a
  golden-section search. The residual does not depend on the number of golden steps: 36 to 80 steps give the same
  digits (4.3e-11, 1.7e-09, 6.2e-10). It is set by rounding: near the flat maximum, which way the search goes is
  decided by the last bits of g. When those comparisons are perturbed by a relative 1e-16 to 4e-16, the worst of 20
  draws is 3.9e-09; at 1e-15 it is 6.4e-09, at 1e-14 2.5e-08. It grows as the square root of the perturbation.

  The example bound in the work order (1e-8) would be crossed by an error in g of about 7 units of roundoff. The bound
  chosen is **1e-7**: it covers a relative error in g of about 1.6e-13 (derived from the square-root law, measured
  constant). A wrong saddle would give a residual of the order of the bar's persistence: 2 % of the optimum or more
  for the bars counted.
- **|Lloyd(minimum) - birth| / birth.** Lloyd ends on the exact means of the minimum's partition (read in
  `lloyd_runs`), so this residual is rounding alone. It comes from the formula q - |s|^2 / c used for the births.
  Its worst case n · eps · kappa, with kappa = sum |x|^2 / (n · birth), is at most 1.4e-14 for the bars printed
  (kappa at most 4.3, n at most 40). The bound chosen is **1e-13**, seven times that.

None of the five residuals is printed in the paper (read: `main.tex` ba6431dc searched for them; the one near match,
1.1×10⁻¹⁶ at line 1001, is another quantity) or in the findings: they are checks of the toy library. The claims that the probe "reproduces its stored output byte for byte" hold for the x86-64
machines tried:
- `AT_SCALE_PLAN.md`, section 3a;
- `FINDINGS_s0_reference_2026-11-21.md`;
- `FINDINGS_release_kit_2026-11-29.md`.

`VERIFY.md` now says so.

## 4. What was changed, and where (step 2; commit c3e6eb2)

| fix of the work order | change |
|---|---|
| 1, `curl` | `reproduce_central.sh` checks for `curl` at its start when a data file is missing, and stops with one line and exit 3 (checked without `curl` on the path); `curl` is named in its header, in `VERIFY.md` and in the README |
| 2, platforms | `VERIFY.md` and the README: the lock files pin versions for Python 3.12 on x86-64; for other machines, `pip install numpy scipy pytest faiss-cpu==1.16.0` and a CUDA build of PyTorch |
| 3, tier 3's error | `verify.py`: on a non-zero exit the last 12 lines of the script's error output are printed and kept in the report (checked with a mocked exit 127) |
| 4, Jetson | `VERIFY.md`: a section with the steps that worked on 3 Dec, and `LD_LIBRARY_PATH` for `libcudss.so.0` |
| 5, comparison by content | `verify/probe_compare.py` (rule and bounds in its docstring) and `tests/test_probe_compare.py` (in tier 1) |
| 6, evidence | `verify.py` saves the probe's output as `tier1_test_theory_output.txt` in the report folder; any difference is listed in `report.txt` and `report.json` |
| 7, tier 3 in the report | `verify.py` copies `tier3_reproduce_central/report.txt` (the numbers, C1-C4 and the line on the tolerance) into the report, with the claims and the tolerance flag in `report.json` |
| 8, what PASS means | `VERIFY.md`: tier 3 PASS means that C1-C4 hold. The tolerance (twice the largest laptop-A100 difference over seeds 1-5) is reported apart, and a number outside it on another kind of GPU is not a failure of the claims. `verify.py` prints that line under tier 3 |

The rule of the code was kept, as the kit proposed. `at_scale/reproduce_central.py` was not changed: its docstring
is registered. Its sentence "A result within tolerance of the laptop's run counts as PASS" refers to the line on the
tolerance in its report; its exit status follows C1-C4 (read: `sys.exit(0 if all(c.values()) else 1)`).

The check of fix 5 (`results/2026-12-03_jetson/probe_compare_check.txt`, measured):
- (a) the laptop's output, (b) the Orin's and (c) the narrow-kernel output each pass;
- (d) altered copies each fail at the altered line:
  - a bar in its third decimal;
  - a count of dichotomies;
  - a count of bars;
  - a boolean;
  - a value of the Monte Carlo table;
  - its percentage;
  - an F(saddle) residual above its bound;
  - a Lloyd residual above its bound;
  - a residual that is not a number;
  - a missing line.
- Controls pass: the time changed, and a residual changed within its bound.

`tests/test_probe_compare.py` keeps (d) and the outputs of (a)-(c), so the comparison cannot become empty.

The private strings: the Jetson's login and address and its host name are in the export's replacements and in its
final search (`release/make_export.py`; `RELEASE_MANIFEST.md`, section 3 and the revision of 3 Dec). None of them is
in any file of the export (searched).

## 5. After the fixes (steps 3 and 4; measured)

The export was rebuilt from c3e6eb2: 638 files, 20.0 MB, and the final search found none of the private strings.
It was run with `verify.py --tier all`:
- **laptop**: in a clean copy (a new folder without `.git`, a new environment from `requirements.lock.txt`, the DEEP
  files copied);
- **Orin** (label `jetson-agx-orin`, with `--download`):
  - in a new folder beside the morning's, with the morning's interpreter by its full path and a copy of its `data/`;
  - started with `setsid nohup`, with `LD_LIBRARY_PATH` set for cuDSS;
  - the bytecode, CUDA and XDG caches pointed to `/tmp`;
  - nothing was written in the morning's folder.

| tier | laptop (`replication/laptop-clean_2026-12-03T094807Z`) | Orin (`replication/jetson-agx-orin_2026-12-03T095821Z`) |
|---|---|---|
| machine | WSL 2, i7-11370H, RTX 3050 Ti (4 GB); Python 3.12.3, NumPy 2.5.5, PyTorch 2.15.0+cu132 | 12 CPUs (MAXN), Orin; Python 3.10.12, NumPy 2.2.6, PyTorch 2.11.0 (CUDA 12.6), driver 540.5.0 |
| 0 | PASS, 0.1 s: 297 cells (347 numbers) match, abstract 12 of 12 | PASS, 0.4 s: the same |
| 1 | PASS, 231.6 s: the twelve tests of `tests/` (*corrected 3 Dec, 13:20*: "ten" before); the probe the same as stored, residuals as stored | PASS, 438.8 s: the twelve tests of `tests/` (*corrected 3 Dec, 13:20*: "ten" before); the probe the same as stored, by content (residuals 4.3e-11, 1.8e-09, 1.1e-15, 6.2e-10, 6.0e-16; bounds 1e-7, 1e-13) |
| 2 | PASS, 158.1 s | PASS, 191.5 s |
| 3 | PASS, 181.7 s: exit 0, every number within tolerance | PASS, 210.5 s: exit 0; lloyd25 train outside tolerance, every other number within |

**Tier 2.** On both machines, and on the Orin in the morning:
- lloyd25 0.404735 with 10 starved, L_norev 0.415531 with 1,126, H_norev 0.402075 with none;
- each +0.00000 % and +0 starved against the laptop's reference.

The NumPy implementation gives the same numbers to six decimals on x86-64 and on ARM64.

**Tier 3, the Orin beside the laptop and the A100** (`tier3_reproduce_central/result.json` of each folder; the
stored laptop and A100 runs are those named there: `results/2026-11-22_sh_decompose`, `2026-11-22_sh_paper`,
`2026-11-23_dgx_d1`). In brackets, the difference from the stored laptop run (from the A100's where the laptop has
no value, marked *).

| arm | measure | laptop, stored | A100, stored | laptop, 3 Dec | Orin, morning | Orin, after the fixes | tolerance |
|---|---|---|---|---|---|---|---|
| lloyd25 | train | 0.362116 | 0.362115 | 0.362116 (-0.00004 %) | 0.362109 (-0.00202 %) **out** | 0.362108 (-0.00224 %) **out** | 0.002 % |
| lloyd25 | paper rows | 0.389297 | 0.389334 | 0.389295 (-0.00049 %) | 0.389350 (+0.0136 %) | 0.389352 (+0.0142 %) | 0.03 % |
| lloyd25 | aux rows | 0.385538 | 0.385541 | 0.385538 (-0.00006 %) | 0.385526 (-0.0031 %) | 0.385529 (-0.0023 %) | 0.01 % |
| lloyd25 | starved | 72 | 72 | 72 | 72 | 72 | 5 |
| L_norev | train | 0.371397 | 0.371432 | 0.371397 (0.0000 %) | 0.371638 (+0.0648 %) | 0.371439 (+0.0113 %) | 0.11 % |
| L_norev | paper rows | 0.396794 | 0.396349 | 0.396794 (0.0000 %) | 0.396422 (-0.0936 %) | 0.396466 (-0.0825 %) | 0.25 % |
| L_norev | aux rows | - | 0.392808 | 0.392391 (-0.1060 %*) | 0.393011 (+0.0517 %*) | 0.392582 (-0.0575 %*) | 0.17 % |
| L_norev | starved | 4,630 | 4,680 | 4,630 | 4,754 | 4,673 | 210 |
| H_norev | train | 0.359519 | 0.359521 | 0.359519 (0.0000 %) | 0.359542 (+0.0065 %) | 0.359507 (-0.0032 %) | 0.04 % |
| H_norev | paper rows | 0.387806 | 0.387557 | 0.387806 (0.0000 %) | 0.387480 (-0.0839 %) | 0.387536 (-0.0697 %) | 0.51 % |
| H_norev | aux rows | 0.383519 | 0.383722 | 0.383519 (0.0000 %) | 0.383730 (+0.0550 %) | 0.383501 (-0.0048 %) | 0.17 % |
| H_norev | starved | 0 | 0 | 0 | 0 | 0 | 16 |

The central claims hold in all three runs. Derived from the same files:

| claim | laptop, 3 Dec | Orin, morning | Orin, after the fixes |
|---|---|---|---|
| C1: L_norev starves ≥ 25 % | 28.26 % | 29.02 % | 28.52 % |
| C2: H_norev starves < 0.1 % | 0 | 0 | 0 |
| C3: H_norev train ≥ 0.6 % below lloyd25 | -0.717 % | -0.709 % | -0.718 % |
| C4: L_norev train ≥ 2 % above lloyd25 | +2.563 % | +2.632 % | +2.577 % |

Reading:
- **The laptop repeats itself.** The laptop's run of 3 Dec is within 0.0005 % of its stored run in every loss, with
  the same starved counts. It lies within the 0.0013 % per seed measured on one machine
  (`results/2026-11-23_repeatability/`).
- **The Orin's Lloyd ends slightly lower.** Its Lloyd run ends 0.0020-0.0022 % below the laptop's in training loss in
  both runs, and 0.0016-0.0018 % below the A100's. The laptop and the A100 differ by 0.0004 % on this seed.
- **Why that is outside the tolerance.** The tolerance for this number, 0.002 %, is twice the largest laptop-A100
  difference over seeds 1-5 (0.0005 %), rounded up (read in `at_scale/reproduce_central.py`). It was measured
  between two x86-64 machines. On a third kind of machine the difference is reported, and is not a failure of the
  claims: `VERIFY.md` now says so, as fix 8 proposed.
- **The Orin is not repeatable bit for bit across its two runs** (L_norev: 4,754 and 4,673 starved; training losses
  0.054 % apart), like the GPU runs on the laptop. These runs are without revival.
- **Time.** Tier 3's three arms took 614 s in the morning and 204 s after the fixes. The power mode changed in
  between (section 1); the laptop's take 167 s.

## 6. Step 6, and what is left on the Jetson

Committed in the working copy:
- c3e6eb2: steps 1-2;
- 19e16fa: step 3's report;
- the commit that adds the Orin's report and these findings.

The export is rebuilt from that last commit and committed in the repository folder. Nothing is pushed.

On the Jetson, nothing was deleted or installed. Left there for Davide to keep or remove:
- the new folder `~/why-centroids-starve-2026-12-03`: the export, a 407 MB copy of `data/`, and its `replication/`
  with the run's report;
- in `/tmp`:
  - the probe's output `tt_jetson_rerun.*`;
  - the run's log `verify_jetson_20261203.*`;
  - the caches `verify_20261203_pycache` and `verify_20261203_cuda_cache`.

## 7. The same kit on the DGX's A100, and a co-author's run on Windows (3 Dec, afternoon)

**The A100** (measured, Davide's request of 3 Dec, 11:15).
- The same export as on the laptop and the Orin (commit c3e6eb2, the 638 files with the same SHA-256) ran in a new
  folder on the DGX.
- The environment was new, from `requirements.lock.txt`, and `pip freeze` equals the lock file.
  - Pip was bootstrapped with the project's DGX environment, which was only read.
  - The DGX's system Python has no pip, and its project environment lacks pytest, so it was not used as it is.
- The DEEP files:
  - the training file is the first 387,840,008 bytes of the DGX's own Deep1B file, downloaded there on 22 Nov;
  - the auxiliary rows are a copy of the DGX's;
  - both have the SHA-256 of the laptop's files.
- One GPU was visible (`CUDA_VISIBLE_DEVICES=6`, one of four free). `CPATH` pointed to the Python headers kept in the
  project's DGX environment, for Triton.
- The run is `verify.py --label nvidia-a100 --tier all --download`. The label is not the host name, which is a
  private string.
- The report was brought back and checked by SHA-256 (`replication/nvidia-a100_2026-12-03T102006Z`). Then the run's
  folder on the DGX was deleted, as the machine's rules ask. Nothing else there was touched.

| tier | A100 (AMD EPYC 7742, 256 CPUs; A100-SXM4-40GB; driver 580.196.07; Python 3.12.3, NumPy 2.5.5, PyTorch 2.15.0+cu132) |
|---|---|
| 0 | PASS, 0.2 s: 297 cells, abstract 12 of 12 |
| 1 | PASS, 248.3 s: the twelve tests of `tests/` (*corrected 3 Dec, 13:20*: "ten" before). The probe is the same as stored, by content, but its residuals are **4.3e-11, 1.8e-09, 1.1e-15, 6.2e-10, 6.0e-16**, the Orin's digits. The character-by-character comparison of 29 Nov would have failed here too |
| 2 | PASS, 119.1 s: lloyd25 0.404735 with 10 starved, L_norev 0.415531 with 1,126, H_norev 0.402075 with none (+0.00000 %) |
| 3 | PASS, 35.1 s: exit 0. lloyd25 train outside tolerance; every other number within |

So the residuals of `probes/test_theory.py` do not split x86-64 from ARM64. With the default kernels, the laptop and
the co-author's Windows laptop give the stored digits; the EPYC and the Orin give the other two. Both laptops report
an Intel "Family 6 Model 140" processor, which is Tiger Lake and has AVX-512. The EPYC 7742 has AVX2 and no AVX-512
(both read from the processor models, not measured).

Which kernels NumPy chose on the EPYC was not recorded. That the width of the vector kernels sets the digits is a
conjecture, consistent with the narrow-kernel run of section 3 (measured).

**Tier 3 of the A100** beside the stored runs (`tier3_reproduce_central/result.json`):

| arm | measure | this run | vs laptop, stored | vs A100, stored (D1, 23 Nov) | tolerance |
|---|---|---|---|---|---|
| lloyd25 | train | 0.362107 | -0.00260 % **out** | -0.00217 % | 0.002 % |
| lloyd25 | paper rows | 0.389254 | -0.0110 % | -0.0206 % | 0.03 % |
| lloyd25 | aux rows | 0.385549 | +0.0029 % | +0.0021 % | 0.01 % |
| lloyd25 | starved | 72 | 0 | 0 | 5 |
| L_norev | train | 0.371432 | +0.0092 % | -0.00002 % | 0.11 % |
| L_norev | paper rows | 0.396348 | -0.1122 % | -0.00022 % | 0.25 % |
| L_norev | aux rows | 0.392807 | - | -0.00004 % | 0.17 % |
| L_norev | starved | 4,680 | +50 | 0 | 210 |
| H_norev | train | 0.359540 | +0.0060 % | +0.0054 % | 0.04 % |
| H_norev | paper rows | 0.387718 | -0.0227 % | +0.0416 % | 0.51 % |
| H_norev | aux rows | 0.383806 | +0.0747 % | +0.0218 % | 0.17 % |
| H_norev | starved | 0 | 0 | 0 | 16 |

The claims, derived from the same file:
- C1: 28.56 % starved;
- C2: none starved;
- C3: -0.709 %;
- C4: +2.575 %.

The three arms took 30 s.

Reading:
- **e-means without revival repeats the stored A100 run** to 0.0002 %, with the same 4,680 starved clusters
  (measured).
- **Lloyd does not.** It ends 0.0022 % below the stored A100 run on the same model of GPU, and 0.0026 % below the
  laptop's.
- **Today's three non-laptop runs** (the Orin twice, the A100) all fall 0.0020-0.0026 % below the laptop's. The
  stored A100 run is 0.0004 % from it. The tolerance of 0.002 % was set from that pair.
- **A likely cause (conjecture, not tested).** `gpu_driver.stats` adds the rows into the centroid sums with float32
  `index_add_`, which runs as atomic additions in no fixed order on a GPU. Twenty-five full Lloyd iterations can carry
  a difference in the last bits forward.
- **What follows for the kit** (derived). The tolerance for Lloyd's training loss is narrower than the spread of
  reruns on other GPUs. The rule of fix 8 is the right reading: such a number is reported, and the claims decide.
  Widening the tolerance would need a decision (Davide's) and new runs to set it from; nothing was changed.

**The co-author's run on Windows** (read; Davide put `replication.zip` in the private copy on 3 Dec, SHA-256
`fc630e35…b4a5`).
- What the zip holds:
  - the `replication/` folder of a copy of the kit at 9557b3d (the zip of the main branch);
  - five of our report folders, identical to ours apart from line endings (the export wrote them with LF);
  - four folders of her own, labelled `pc-yourname`, the example label of `VERIFY.md`.
- Her four folders were brought into `replication/` as they were. One is empty (`…T202700Z`, a run stopped before
  writing) and exists only in the working copy, since git does not hold an empty folder.
- The machine: Windows 11 (native), AMD64, Intel "Family 6 Model 140", 8 logical CPUs, no NVIDIA GPU; Python 3.12.3,
  NumPy 2.5.5, SciPy 1.18.1, PyTorch 2.15.0 for the CPU.

| folder | tier | result |
|---|---|---|
| `pc-yourname_2026-12-02T202646Z` | 0 | PASS, 0.3 s: 297 cells, abstract 12 of 12 |
| `pc-yourname_2026-12-02T205353Z` | 1 | PASS, 447.6 s. The GPU test was skipped (no CUDA). The probe's output was identical to the stored one, under the character-by-character comparison of that kit |
| `pc-yourname_2026-12-02T210154Z` | 2 | PASS, 255.7 s, after downloading the DEEP file: lloyd25 0.404735 with 10 starved, L_norev 0.415531 with 1,126, H_norev 0.402075 with none (+0.00000 %) |

This is the first run of tier 2 on native Windows. `VERIFY.md` had said it was not run.

Tier 2 has now given the same six decimals on four machines:
- the laptop under WSL 2 (its stored reference and the clean runs);
- the co-author's laptop on native Windows 11;
- the Orin (twice);
- the EPYC.

**A weakness found while checking her reports** (read in `verify.py`; nothing leaked).
- `verify.py` applies its last scrub to `report.json` after `json.dumps`. A Windows path has doubled backslashes
  there, so a path that reached the report unscrubbed would pass this last check.
- The strings that can hold paths (messages, outputs, tracebacks) are scrubbed before they enter the report.
- Her six files hold no drive path, user folder, user or host name, or e-mail address (searched).
- A fix is to scrub before serialising, or to add the escaped forms to the strings searched. It was **not made**,
  so that every machine of 3 Dec runs one kit; it is for Davide to decide.
  *Added 3 Dec, 13:25 CET:* made at Davide's request: the report is
  scrubbed before serialising and again after, with the escaped and forward-slash forms, ignoring case on Windows;
  `tests/test_report_scrub.py`.

