# The DGX A100: machine check (D0), the central comparison again (D1), S7 at k = 65,536 (D2) and 262,144 (D3)

*23 November 2026, night (D0-D2) and afternoon (D3). Claude Code on the laptop drove the ISTI DGX A100 over ssh. Davide
approved the steps D0-D2 of `AT_SCALE_PLAN.md`, section 4d, on 22 Nov at about 23:40, and D3 on 23 Nov at about
07:35. The code:
- `at_scale/dgx_scale.py`: settings, predictions, the quote of the code test, and the additions made after it;
- `at_scale/dgx_scale_analyse.py`: the analysis;
- `at_scale/dgx_launch.sh`: the launcher;
- `at_scale/dgx_pull.sh`: the copy back.

Outputs:
- `results/2026-11-23_dgx_codetest/` and `results/2026-11-23_dgx_triton_codetest/`;
- `results/2026-11-23_dgx_d0/` to `results/2026-11-23_dgx_d3/`, each with `analysis.txt`;
- `results/2026-11-23_dgx_across_k/analysis.txt`, the steps side by side (`at_scale/dgx_across_k.py`);
-  the job logs in `logs/`, and the final centroids in `centroids/<same folder>/` (out of git). Every
DGX copy was deleted after a SHA-256 check of the copy here.*

Status labels as in the other documents. "Measured" here means:
- an A100-SXM4-40GB, one process per GPU, at most two GPUs at a time for this project;
- the authors' `QuantizedEmeans` in FP32, driven by `gpu_driver.py` in mode `epoch_own`: the code path of S-H and
  block 2 on the laptop;
- torch 2.15.0+cu132 on driver 580.196.07.

## 0. In short

1. **The central comparison does not depend on the machine** (D1: the paper's setting, 5 seeds, the laptop's starts).
   - L without revival ends with 28.68 % of the clusters starved, against 28.66 % on the laptop. H ends with none.
   - Every arm's median train MSE is within 0.013 % of the laptop's, and its test MSE on the 100,000 auxiliary rows
     within 0.037 %.
   - Seed by seed, Lloyd matches the laptop within 0.0005 %. The mini-batch arms, with or without revival, part by up
     to 0.05 % in train and 0.35 % on the paper's test rows: GPU roundoff, amplified by the mini-batch dynamics. The
     laptop's own repeat runs with revival spread as much (`FINDINGS_sh_decompose_2026-11-23.md`, section 5).

   **[measured]**
2. **R3 as approved fails on one number, so its kill is triggered.** H without revival is +0.109 % on the paper's
   5,000 test rows, against a tolerance of 0.1 %; on the auxiliary rows the same runs are +0.003 %.
   - A rule written after the code test and before D0 says when the cause counts as found (`dgx_scale.py`, under D1).
     Davide has not seen it. Under it the cause counts as found, because R3' holds (train and auxiliary rows only).
   - D2 was therefore started at 04:08. Its outcome (item 5) does not depend on the rule's reading: it compares the A100
     with itself.

   **[measured; the rule is a disclosed addition]**
3. **D0 fails on one of its three criteria: the library's Triton path does not run on the DGX.** Triton compiles a C
   stub at its first kernel and needs `Python.h`; python3.12-dev is not installed there, and installing it needs root.
   - The other two criteria pass. The train MSE is within 0.011 % of the laptop's, and the fingerprints match.
   - The A100 draws different starts from the laptop for the same seed (`torch.randperm` on the CUDA generator). D1
     therefore used the laptop's starts, as planned.
   - D1's arms do not use Triton.

   **[measured]**
4. **Speed.** The A100 is 7.8 times faster than the laptop GPU per update and per Lloyd run (medians over seeds 1-5 of
   `time_per_update_median_s` and `seconds_run` in the two `runs.jsonl`). D1's 25 runs took 14 minutes on two GPUs.
   **[measured]**
5. **The account is not local to k near 16,000 (D2: k = 65,536, n = 3,997,696, 61 rows per cluster, 5 seeds).** All
   four predictions hold and the kill is not triggered.

   | prediction | k = 65,536 | k = 16,384 (D1) |
   |---|---|---|
   | L1: L without revival, starved at the end | 30.09 % | 28.68 % |
   | L2: H without revival, starved at the end | none | none |
   | L3: e-means' train gain over Lloyd | 0.393 % | 0.387 % |
   | L4: H against e-means, train / aux | −0.360 % / −0.107 % | |

   **[measured]**
6. **Nor near 65,000 (D3: k = 262,144, n = 15,990,784, 3 seeds).** All four predictions hold again, and the kill is
   not triggered. Across the three sizes (`results/2026-11-23_dgx_across_k/analysis.txt`):

   | k | L without revival, starved | H without revival, starved | e-means' gain over Lloyd | H against e-means, train / aux |
   |---|---|---|---|---|
   | 16,384 | 28.68 % | 0 | 0.387 % | −0.329 % / −0.133 % |
   | 65,536 | 30.09 % | 0 | 0.393 % | −0.360 % / −0.107 % |
   | 262,144 | 30.95 % | 0.001 % | 0.389 % | −0.404 % / −0.123 % |

   - The starved fraction without revival rises slowly with k.
   - e-means' gain over Lloyd stays flat.
   - H's lead over e-means in train grows; on fresh rows it stays at 0.11-0.13 %.

   **[measured]**

---

## 1. What ran, and what was added after the code test

- **Code test**, 02:47, seed 99 at the reduced configuration, quoted in the docstring. The ten runs were fine, at
  1.8 GiB of GPU memory or less. It showed two things:
  - Runs with revival are not repeatable bit for bit. The laptop shows the same: block 2 against S-H
    (`results/2026-11-23_repeatability/analysis.txt`).
  - The paper's 5,000 test rows moved by 0.1-0.4 % per seed between the machines.
- **Correction after D1.** At seed 99 the two machines most likely drew different starts, as D0 found at seed 1. So
  the code test's shifts between machines mix starts and roundoff. With shared starts (D1), Lloyd agrees within
  0.0005 %.
- **Additions made after the code test** (about 03:40, commit d33c2ca, before D0; disclosed in the docstring; not
  approved by Davide):
  - R3': train MSE within 0.05 % and auxiliary-row test MSE within 0.1 %, the paper's 5,000 rows left out;
  - a rule: if R3 fails only on the paper's rows while R1, R2 and R3' hold, the cause counts as found and D2 starts.

  R3 and the kill were kept as approved and are reported.
- **GPUs.**
  - The launcher waited from 23:41 to 02:47 for a free GPU. After that all eight were idle (03:33).
  - Runs: D0 at 03:44 on one GPU; D1 at 03:51-04:05 on GPUs 0 and 1; D2 at 04:08-04:36 on GPUs 0 and 1.
  - This project never held more than two GPUs.

---

## 2. D0: the machine check (seed 1, the paper's setting)

Runs against the laptop's run of the same arm and seed (block 2), from `results/2026-11-23_dgx_d0/analysis.txt`:

| arm | train | test | aux | run (A100 against laptop) | peak GPU memory |
|---|---|---|---|---|---|
| H_norev | +0.002 % | +0.025 % | +0.041 % | 8.0 s against 89.5 s | 2.53 GiB |
| L_rev | +0.011 % | +0.129 % | −0.044 % | 8.2 s against 80.3 s | 2.52 GiB |
| lloyd25 | −0.007 % | +0.183 % | +0.061 % | 11.9 s against 93.2 s | 2.53 GiB |

- The starts differ from the laptop's at seed 1, yet train MSE agrees within 0.011 %. **[measured]** At this size
  the spread of train MSE across starts is small.
- The fourth arm, L_rev_lib (the library's own statistics and Triton kernels), stopped at its first Triton kernel:
  `fatal error: Python.h: No such file or directory` (`logs/2026-11-23_dgx_d0.log`).
- Verdict: train criterion holds; fingerprints match; Triton path fails. So D0 fails.
- *Addressed on 23 Nov, afternoon* (Davide's OK).
  - The Python 3.12 headers were placed in `.venv/pyheaders/` without root
    (`results/2026-11-23_dgx_pyheaders/README.txt`).
  - The library's path then ran in a code test (seed 99, reduced configuration; 16:02, after the GPUs had been
    taken by another user all day): `results/2026-11-23_dgx_triton_codetest/`.
  - Train MSE within +0.034 % of our path's L_rev on the same starts, and 1.48 ms per update against 2.41: 1.6 times
    faster. **[measured]**

---

## 3. D1: the central comparison on the A100 (seeds 1-5, the laptop's starts)

Medians over the seeds, from `results/2026-11-23_dgx_d1/analysis.txt`:

| arm | starved at the end | revivals | train MSE | test MSE | aux MSE | ms per update |
|---|---|---|---|---|---|---|
| lloyd25 | 0.44 % | | 0.362093 | 0.389485 | 0.385541 | |
| L_rev | 0.00 % | 6,899 | 0.360707 | 0.387819 | 0.384228 | 31.6 |
| L_norev | 28.68 % | 0 | 0.371547 | 0.396544 | 0.392928 | 31.6 |
| H_norev | 0.00 % | 0 | 0.359521 | 0.387606 | 0.383722 | 38.1 |
| H_rev | 0.00 % | 14 | 0.359539 | 0.387473 | 0.383822 | 38.1 |

- **R1 holds** (28.68 % against 28.66 % ± 2). **R2 holds** (0.000 %). **[measured]**
- **R3 fails on H_norev's paper test MSE** (+0.109 %); every other number of R3 is inside its tolerance.

  | arm | train | test (paper) | aux |
  |---|---|---|---|
  | lloyd25 | −0.000 % | +0.002 % | +0.001 % |
  | L_rev | +0.013 % | +0.033 % | +0.037 % |
  | L_norev (against S-H) | −0.003 % | −0.063 % | |
  | H_norev | +0.002 % | +0.109 % | +0.003 % |
  | H_rev (against S-H) | +0.005 % | +0.023 % | |

  **[measured]**
- **R3' holds.** By the rule added after the code test, the cause of the failed R3 counts as found: the noise of the
  paper's 5,000 rows when roundoff makes the trajectories part.
- The gaps between arms are the laptop's (S-H and block 2) to within these differences. H without revival is 0.33 %
  below e-means in train MSE, and e-means 0.38 % below Lloyd. **[derived from the table]**

---

## 4. D2: S7 at k = 65,536 (seeds 1-5, the A100's own starts)

*Settings.* n = 3,997,696: the paper's 10⁶ rows, then rows 1,110,000 onwards. k = 65,536, T = 3, the law's recipe
(B = 262,144, α₀ = 0.355431, 48 updates). Measurements 'light': checkpoints as block 2, no audit, no Lloyd iterations
after. Runs: 23 Nov, 04:08-04:36, on GPUs 0 and 1. Medians over the seeds, from
`results/2026-11-23_dgx_d2/analysis.txt`:

| arm | starved at the end | revivals | train MSE | test MSE | aux MSE | ms per update | run |
|---|---|---|---|---|---|---|---|
| lloyd25 | 0.64 % | | 0.326201 | 0.351035 | 0.347752 | | 186.7 s |
| L_rev | 0.01 % | 28,679 | 0.324904 | 0.349258 | 0.346331 | 489.0 | 119.1 s |
| L_norev | 30.09 % | 0 | 0.334761 | 0.357046 | 0.354185 | 490.5 | 119.5 s |
| H_norev | 0.00 % | 0 | 0.323724 | 0.348780 | 0.345975 | 589.2 | 123.7 s |

- **L1 holds** (30.09 % against D1's 28.68 %, within 3 points). **L2 holds** (none starved). **L3 holds** (0.393 %
  against 0.387 %). **L4 holds** (−0.360 % train, −0.107 % aux). **The kill is not triggered.** **[measured]**
- Every seed tells the same story (`logs/2026-11-23_dgx_d2.part*.log`). L without revival starves 19,641-19,832
  clusters of 65,536. H starves none. e-means ends 1-12 clusters starved after about 28,700 revivals. **[measured]**
- On the paper's 5,000 test rows H is also below e-means (0.348780 against 0.349258, medians). **[measured]**
- Scaling [measured]:
  - Per update, k = 65,536 costs 15.5 times k = 16,384 (489 against 31.6 ms), for 16 times n k. H costs 20 % more
    than L, as on the laptop.
  - An e-means run here is 22.5 s of updates and about 97 s of measurements: 13 exact assignments of all rows (11
    checkpoints, the start, the closing), about 7.5 s each.
- **D3 estimate** (k = 262,144, n = 15,990,784, seeds 1-3, measurements at the epoch ends) [estimate, from these
  times scaled by n k]:
  - about 7.8 s per update and 120 s per exact assignment;
  - an e-means run about 18-19 minutes, a Lloyd 25 run about 52 minutes;
  - in all about 5.4 GPU-hours. That is about 3.5 hours on two GPUs with the script's present split of jobs (one
    part would hold the three Lloyd runs), or about 2.7 hours if rebalanced.
  - GPU memory roughly 11 GB, against 40: the rows take 6.1 GB, and one chunk of distances 4.3 GB.
  - This replaces the plan's 8-15 GPU-hours, which assumed a speed-up of 4-8 over the laptop.

## 4b. D3: S7 at k = 262,144 (seeds 1-3, the A100's own starts)

*Settings.*
- n = 15,990,784: the paper's 10⁶ rows, then rows 1,110,000 to 16,100,783, every row on the DGX.
- k = 262,144, T = 3, the law's recipe (B = 1,048,576, α₀ = 0.349955, 48 updates).
- Measurements 'epochs': exact assignments at the start, after updates 16, 32 and 48, and at the end.
- Runs: 23 Nov, 16:05-19:34, on GPUs 0 and 1 (the part without Lloyd ended at 17:56). They followed the Triton code test. Another user had held all eight
  GPUs from before 07:37 to about 16:00.

Medians over the seeds, from `results/2026-11-23_dgx_d3/analysis.txt`:

| arm | starved at the end | revivals | train MSE | test MSE | aux MSE | s per update | run |
|---|---|---|---|---|---|---|---|
| lloyd25 | 0.82 % | | 0.295104 | 0.316572 | 0.314900 | | 2,983 s |
| L_rev | 0.01 % | 117,673 | 0.293957 | 0.316215 | 0.313626 | 7.81 | 953 s |
| L_norev | 30.95 % | 0 | 0.302828 | 0.323165 | 0.320638 | 7.83 | 954 s |
| H_norev | 0.001 % | 0 | 0.292769 | 0.315217 | 0.313241 | 9.43 | 1,027 s |

- **L1 holds** (30.95 % against D2's 30.09 %). **L2 holds** (0, 2 and 3 clusters of 262,144). **L3 holds** (0.389 %
  against 0.393 %). **L4 holds** (−0.404 % in train, −0.123 % on the auxiliary rows). **The kill is not
  triggered.** **[measured]**
- On the paper's 5,000 test rows H is also below e-means: −0.333 % median, below it in every seed
  (`results/2026-11-23_dgx_across_k/analysis.txt`). **[measured]**
- **Cost** [measured].
  - Per update 16.0 times D2's (7.81 s against 0.489 s), for 16 times n k. H costs 21 % more than L.
  - Lloyd 25 took 50 minutes per run, an e-means run 16-17 minutes. In all 5.3 GPU-hours (field `seconds_total`).
  - The estimate of section 4 was 5.4 GPU-hours. Its memory figure was low: torch's peak was 15.4 GiB, about 20 GB
    per process in nvidia-smi.

---

## 5. Open

- The library's Triton path on the DGX: solved on 23 Nov with headers in the project's folder (section 2). Its timing
  at the paper's setting on the A100 has not been run.
- D3 is done (section 4b). Beyond it, k = 10⁶ would need about 16 times D3's cost per run: not planned.
