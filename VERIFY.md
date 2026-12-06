# Checking the numbers of "Why centroids starve" on your machine

*For a co-author who reruns the work on a second machine. One command, four tiers. Each tier answers a
separate question, and the script runs the tiers your machine can do.*

## What you need, and how long it takes

| tier | what it checks | needs | time |
|---|---|---|---|
| 0 | every table of the paper and the numbers of the abstract, recomputed from the stored outputs in `results/` and compared with the paper's LaTeX source | Python 3.10 or later, nothing else | under 1 minute |
| 1 | the tests: the Kish recursion, the identities of Section 3, Lemma 1 and the certificate of Section 5, the toy library | `numpy`, `scipy` (and `torch` for one test) | 4-6 minutes (7-9 on a Jetson AGX Orin) |
| 2 | the central claims, recomputed on the CPU by an independent NumPy implementation (reduced size: 250,000 rows, 4,096 centroids) | tier 1's packages and a 388 MB download | about 5 minutes |
| 3 | the GPU rerun of seed 1 (Lloyd, e-means without revival, the weighted rule) at the paper's size, compared with the stored runs | Linux or WSL 2, an NVIDIA GPU with 4 GB, the full environment, and `curl` for the data | about 10 minutes, plus set-up |

## Commands

In every command below, replace `pc-yourname` with a label of your own (letters, digits, dot, dash and underscore, at
most 40 characters), such as `lab-desktop`. The label names the report folder and stands in the report for your
machine's name; use the same label for every tier you run on one machine.

**Windows (tiers 0-2)**, in a terminal (PowerShell), in the unpacked folder:
```
py -m venv venv
venv\Scripts\python -m pip install -r requirements-verify.txt
venv\Scripts\python verify.py --label pc-yourname --tier 0
venv\Scripts\python verify.py --label pc-yourname --tier 1
venv\Scripts\python verify.py --label pc-yourname --tier 2 --download
```
Native Windows 11 has run tiers 0 and 1 on one computer and tiers 0-2 on another (the notes at the end of this page).
Tier 3 needs Linux or WSL 2.

**Linux or WSL 2 on x86-64, Python 3.12 (all tiers)**:
```
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.lock.txt   # about 5 GB (CUDA libraries)
.venv/bin/python verify.py --label pc-yourname --download
```
Tier 3 downloads its data with `curl` (`sudo apt-get install curl` if it is missing). Add `--tier3-all-seeds` (five
seeds, about 25 minutes) or `--tier3-sets` (two more data sets, 280 MB, about 50 minutes) if you have the time. Both
are optional.

**Other machines (another Python, ARM64).** `requirements.lock.txt` and `requirements-verify.txt` pin versions that
exist only for Python 3.12 on x86-64: on Python 3.10, pip stops at the first pin. Install instead:
```
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy pytest faiss-cpu==1.16.0
# for tier 3, and for one test of tier 1: a CUDA build of PyTorch for your machine
.venv/bin/python verify.py --label pc-yourname --download
```
Keep faiss-cpu at 1.16.0: tier 3 checks it, because later releases change e-means' defaults. The versions of NumPy
and SciPy did not change the results of tiers 0 and 2 on the Jetson below (NumPy 2.2.6, SciPy 1.15.3).

**NVIDIA Jetson AGX Orin (JetPack 6.2.3, Ubuntu 22.04, Python 3.10, CUDA 12.6).** What worked on 3 Dec 2026, in
this order:
- `sudo apt-get install nvidia-jetpack` (CUDA 12.6 and cuDNN 9.3 were not installed);
- PyTorch 2.11.0 for JetPack 6 from the Jetson AI Lab package index, installed by the direct address of the wheel
  (`torch-2.11.0-cp310-cp310-linux_aarch64.whl`), in a new environment;
- `libcudss0-cuda-12` from NVIDIA's apt repository for Ubuntu 22.04 on arm64. The package `cudss` installs version 1.0
  (`libcudss.so.1`), which this PyTorch does not use. If PyTorch then reports that `libcudss.so.0` is not found, set
  `LD_LIBRARY_PATH=/usr/lib/aarch64-linux-gnu/libcudss/12` for the command;
- `pip install faiss-cpu==1.16.0 numpy scipy pytest`. Triton is not needed: `faiss.contrib.e_means` imports without
  it, and tier 3 uses plain PyTorch operations;
- `sudo apt-get install curl`.
All four tiers took about 25 minutes there in the power mode of the first run (tier 1 nine, tier 2 four, tier 3
ten), and 14 minutes in mode MAXN (seven, three, three and a half).

## What PASS means, and what it does not

- **Tier 0 PASS**: every printed number of the nine tables and of the abstract follows from the stored outputs.
  It does not show that the stored outputs are right, only that the paper reports them faithfully.
- **Tier 1 PASS**: the formulas and lemmas hold on test cases, and the code the runs used computes the Kish size as
  stated. It does not test the experiments. The output of the toy library's checks (`probes/test_theory.py`) is
  compared with the stored one by content. Every boolean, count and printed value must be equal. Five residuals at
  rounding level need only stay below their bounds (1e-7 and 1e-13, derived in `verify/probe_compare.py`). The
  output came out identical byte for byte, with the default kernels, on two Intel laptops (one under WSL 2, one on
  native Windows 11) and in the chat's sandbox. On a Jetson AGX Orin (ARM64) and on an AMD EPYC 7742 (x86-64), two
  residuals differed in their second digit. On the laptop with NumPy's wide vector kernels and OpenBLAS's wide core
  disabled, three did. The character-by-character comparison used until 3 Dec 2026 failed on the Orin, and would
  have failed on the EPYC. The output is saved in the report folder (`tier1_test_theory_output.txt`), and any
  difference is listed in the report.
- **Tier 2 PASS**: an implementation that shares no code with the GPU runs finds the same effect, at a smaller size.
- **Tier 3 PASS**: the four central claims C1-C4 hold on your GPU at the paper's size (`reproduce_central.sh` exits
  with 0). The report also lists each number beside the laptop's and the A100's, and says whether it is within the
  laptop's tolerance. That tolerance is twice the largest difference between two x86-64 machines (the laptop's RTX
  3050 Ti and an A100). GPU arithmetic is not exactly repeatable, so it is not a test of equality. A number outside
  it on another GPU is to be reported, and is not a failure of the claims. In two runs on a Jetson AGX Orin and a
  rerun on an A100, Lloyd's training loss ended 0.0020-0.0026 % below the laptop's, against a tolerance of 0.002 %,
  while C1-C4 held.
- None of this is an independent replication: the code and the data choices are ours. The report is a rerun on a
  second machine by a co-author.

## What to send back

The folder `replication/<your label>_<date>/`, with `report.txt`, `report.json`, the output of tier 1's probe and the
folder of tier 3. It contains no user name, host name or path. Send it whatever the outcome: a FAIL or a crash is as useful as a PASS. If a tier stops with an error,
the traceback is in the report.

*Native Windows was run once on 29 Nov with Python 3.12.8 (NumPy 2.1.3, SciPy 1.15.1, PyTorch 2.6 for the CPU): tier 0
gave the five known mismatches, tier 1 passed with the GPU test skipped (about 6 minutes). Tier 2 was not run
natively then. On 2 Dec a co-author ran tiers 0-2 on native Windows 11 (Python 3.12.3, NumPy 2.5.5, PyTorch 2.15 for
the CPU): all three pass, and tier 2 gives the laptop's numbers (`replication/pc-yourname_2026-12-02T*`, with the
example label of this page). On 5 Dec the second author ran tiers 0-2 again on native Windows 11, with this repository
as it was that afternoon, before its public release (Python 3.13.0, NumPy 2.5.5, SciPy 1.18.1, without PyTorch): all three pass, tier 1 with the three
tests that need PyTorch skipped, and tier 2 gives the laptop's numbers to the last bit (`replication/pc-mari_2026-12-05T*`).*

*A Jetson AGX Orin (ARM64, JetPack 6.2.3, Python 3.10.12, NumPy 2.2.6, PyTorch 2.11.0 for CUDA 12.6) was run on
3 Dec 2026: `FINDINGS_jetson_2026-12-03.md`. The first full run failed tier 1 on the character-by-character
comparison above, which was then changed; the run after the change passed all four tiers. The reports are in
`replication/jetson-agx-orin_*`. The same kit passed all four tiers on an A100 of a DGX the same day
(`replication/nvidia-a100_*`).*
