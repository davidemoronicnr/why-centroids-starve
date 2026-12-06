# External baselines at the paper's setting (block 3)

*22 November 2026, Claude Code on the laptop (WSL 2), CPU only, three threads, beside S3 on the GPU. Block 3 of the
brief for the session of 22-23 Nov. Script `at_scale/baselines_cpu.py` (settings, predictions and code test in its
docstring, committed before the run); analysis `at_scale/baselines_cpu_analyse.py`. Stored outputs:
`results/2026-11-22_baselines_cpu/`:
- `analysis.txt`;
- `derived_sizes_recipes_revivals.txt` and `derived_sh_paper_sizes.txt`, medians of fields of the run records;
- `runs.jsonl`, `meta.json`, `starts.npz`.

Final centroids are in `centroids/2026-11-22_baselines_cpu/`, out of git. Every number below is in one of these files.*

Status labels as in the other documents. "Measured" here means DEEP* 1M (n = 10⁶, k = 16,384, T = 3), five seeds,
on the CPU of the laptop (i7-11370H, three threads).

## 0. In short

1. **Faiss k-means is our Lloyd reference** (P1 holds). From the same starts, Faiss's k-means at 25 iterations ends
   within 0.005 % of our GPU Lloyd in train MSE and within 0.023 % in test MSE, in every seed. Every "against Lloyd"
   of the earlier findings stands against the paper's baseline. **[measured]**
2. **PISCES reproduces its claim** (P3 holds). Its test MSE is 0.283 % below that of the library's e-means from the
   same starts (range −0.344 to −0.192 %; 5 of 5 seeds). Its README reports −0.27 % [−0.35, −0.19]. On the
   auxiliary 100,000 test rows it is −0.266 %. **[measured]**
3. **h-means gains in train MSE only** (P4 holds; test unpredicted).
   - Train MSE is 0.477 % below e-means; every seed is below e-means' median.
   - Test MSE is +0.066 % on the paper's 5,000 rows and −0.053 % on the auxiliary rows.

   **[measured]**
4. **Against H** (Hartigan–Kish without revival, from S-H; no prediction), from the same starts:
   - PISCES ends level with H in train MSE (+0.012 %), but below it in test MSE: −0.186 %, range −0.323 to −0.046 %.
   - h-means ends below H in train (−0.153 %) and above it in test (+0.095 %), medians against medians.

   On the paper's test rows PISCES is the best of the methods compared here. Seeds 6-10, added afterwards and not
   registered, give the same: over ten seeds PISCES is level with H in train MSE (+0.013 %) and 0.227 % below it in
   test MSE, in 10 of 10 seeds (section 4). **[measured]**
5. **e-means on the CPU against the GPU class** (P2 fails narrowly).
   - Train MSE agrees: +0.001 %.
   - The median test difference is −0.109 %, just outside the registered 0.1 %. Per seed it ranges from −0.346 to
     +0.102 %.

   Two e-means runs that share the start but not the batch order differ by up to a third of a per cent on the 5,000
   test rows. **[measured]**
6. **Wall-clock with three CPU threads** (fit only; medians):

   | method | fit time | against e-means |
   |---|---|---|
   | e-means | 73.5 s | 1× |
   | PISCES | 43.0 s | 0.59× |
   | h-means | 182 s | 2.5× |
   | Faiss k-means | 567 s | 7.7× |

   This is one machine under shared load (S3 ran on the GPU, which needs one core). **[measured]**

---

## 1. What was run

Paper's setting: DEEP* 1M, n = 10⁶, k = 16,384, T = 3 (25 iterations for Faiss), seeds 1-5. Test MSE on the paper's
5,000 test rows ("paper") and on the auxiliary 100,000 rows 1,010,000-1,109,999 of the same Deep1B file ("aux").

| method | what | start |
|---|---|---|
| `faiss25` | `faiss.Kmeans(d, k, niter=25)`, faiss 1.16.0's defaults otherwise | the start of S-H for the seed |
| `emeans_cpu` | the library's `NumpyEmeans`, `batch_law="throughput"`, `unused_threshold=0.1`, seed = the seed | the same |
| `pisces` | `aries.pisces(x, k, nepochs=3, seed=seed, init=start)`, default configuration; huggingface.co/Nabidnur/PISCES at commit c09a3f48 (SHA-256 of its files checked); numba 0.68.1 | the same |
| `hmeans` | `hmeans.HMeans(n_clusters=k, n_passes=3, random_state=seed, backend="numpy")`, defaults otherwise; github.com/heldernoid/hmeans at commit f7a11428 | its own warm start |

- The starts of S-H are the first k rows of `torch.randperm` from a CUDA generator seeded with the seed. They were
  computed in a child process, the only GPU work of the script, and stored in `starts.npz`.
- h-means at its defaults resolved to two moving-average passes at B = 32,768, α0 = 0.2018, then one exact Hartigan
  pass, with revival threshold 0.1. It spent 3.10 passes, warm start included.
- PISCES resolved to B = 65,536, α0 = 0.5053 (the law × 1.4) and threshold 0.2 (`derived_sizes_recipes_revivals.txt`).
- A code test on seed 99 at the reduced configuration ran after the predictions were written; the docstring quotes it.
  Nothing was changed after it.

## 2. Results

Medians over the five seeds (`analysis.txt`):

| method | train MSE | test (paper) | test (aux) | clusters < 10 rows | imbalance | revivals | fit |
|---|---|---|---|---|---|---|---|
| Faiss k-means, 25 it. | 0.362093 | 0.389476 | 0.385563 | 225 (1.37 %) | 1.232 | 0 | 567 s |
| e-means (CPU) | 0.360684 | 0.387553 | 0.384065 | 30 (0.18 %) | 1.186 | 6,867 | 73.5 s |
| PISCES | 0.359547 | 0.386653 | 0.382991 | 1 | 1.192 | 14,444 | 43.0 s |
| h-means | 0.358964 | 0.387808 | 0.383862 | 1 | 1.256 | 1,783 | 182 s |
| *H without revival (S-H, GPU, seeds 1-5)* | *0.359513* | *0.387183* | — | *0* | *1.185* | *0* | — |

The clusters, imbalance and revival columns are from `derived_sizes_recipes_revivals.txt`. The row for H is from
`derived_sh_paper_sizes.txt`; S-H had no auxiliary test set, so the decomposition will give H on it.

**Predictions as registered:**
- **P1 holds.** faiss25 against lloyd25 of S-H: train −0.001 % (−0.005 to −0.000), test −0.004 % (−0.023 to +0.002);
  every seed within 0.1 %.
- **P2 fails** (median test difference outside 0.1 %). emeans_cpu against L_rev of S-H: train +0.001 % (−0.010 to
  +0.038) holds; test −0.109 % (−0.346 to +0.102) does not.
- **P3 holds.** pisces against emeans_cpu, test on the paper's rows: −0.283 % (−0.344 to −0.192), 5 of 5 seeds below.
  Reported: test aux −0.266 %, train −0.320 %.
- **P4 holds.** h-means' median train MSE is 0.477 % below emeans_cpu's median; 5 of 5 seeds are below it.

**Reported without prediction:**
- Faiss k-means against e-means: train +0.393 %, test +0.478 % (paper), +0.402 % (aux).
- PISCES against H, paired by start: train +0.012 % (−0.000 to +0.025), test −0.186 % (−0.323 to −0.046).
- h-means against H, medians: train −0.153 %, test +0.095 %.

## 3. What this says, and what it does not

- **The reference is the paper's.** P1 ties our GPU Lloyd to Faiss's k-means seed by seed. The gains over Lloyd
  reported in S1-S3 and S-H are gains over the paper's baseline. **[measured]**
- **PISCES' report checks out on this machine.** Its test-MSE gain, its revival counts and its counts of small clusters
  agree with what it states:

  | quantity | here (median of seeds 1-5) | report (seed 10, or 10 seeds) |
  |---|---|---|
  | revivals, PISCES / e-means | 14,444 / 6,867 | 14,426 / 6,982 |
  | clusters with fewer than 10 rows, e-means | 0.18 % | 0.19 % |
  | imbalance, PISCES / e-means | 1.192 / 1.186 | 1.194 / 1.187 |
  | wall-clock, PISCES against e-means | 0.59 | 0.30 (4 threads, their machine) |

  **[measured; the report read on 22 Nov]**
- **Equal training loss, different test loss.** PISCES and H reach the same train MSE, but PISCES' test MSE is lower,
  in every seed, by 0.05 to 0.32 %. The codebooks are equally balanced (1.192 against 1.185), so imbalance is not the
  difference. [conjecture] The principal-axis split places new centroids where the data are dense, and that helps on
  fresh rows more than on the training rows. The test sets will tell more once H is scored on the auxiliary rows in
  the decomposition. **[pending]**
- **h-means fits the training rows.** It has the lowest train MSE of all methods but no test gain. This is consistent
  with its own note, which says held-out gains are about a fifth of the training gains. Its exact Hartigan pass
  optimises the training partition. **[measured; the reason is its note's, not tested here]**
- **The test-set noise of 5,000 rows is about 0.3 % per seed between two runs of the same algorithm** (P2). A single
  seed on the paper's test rows cannot separate methods closer than that. Medians over five or ten seeds, and the
  auxiliary 100,000 rows, can. **[measured]**
- **Not shown.** Wall-clock on a GPU for PISCES or h-means; other data sets; T = 5; the audit of these codebooks (the
  centroids are saved, so it can be run later on the GPU).

## 4. Exploratory addition: seeds 6-10 (not registered)

After the analysis above, seeds 6-10 of `emeans_cpu` and `pisces` were run with the same script and settings, so that
PISCES and H could be compared on the ten seeds of S-H. The run took 22 Nov, 18:03-18:18
(`results/2026-11-22_baselines_cpu_seeds6-10/`, with a README). No prediction was registered for it.
- On seeds 6-10 alone, PISCES is 0.396 % below e-means in test MSE (−0.733 to −0.155). That is outside P3's band, in
  the favourable direction.
- e-means on the CPU agrees with the GPU class: train −0.002 %, test +0.079 % (`analysis.txt` there).

Over the ten seeds (`derived_ten_seed_pairs.txt`; paired per seed):

| comparison | train MSE | test MSE (paper) | test MSE (aux) |
|---|---|---|---|
| PISCES against H | +0.013 % (−0.008 to +0.025) | **−0.227 % (−0.531 to −0.046), 10 of 10 below** | pending (decomposition) |
| PISCES against e-means (CPU) | −0.320 %, 10 of 10 | −0.324 %, 10 of 10 | −0.291 %, 10 of 10 |
| e-means (CPU) against e-means (GPU class) | −0.002 % | −0.055 % (−0.346 to +0.152) | — |
| *H against e-means (GPU class), S-H, for reference* | *−0.327 %* | *−0.176 % (−0.475 to +0.142), 9 of 10* | — |

The test-loss advantage of PISCES over H is in every one of ten seeds. With equal train MSE, it generalises better on
the paper's test rows. **[measured: ten seeds, the first five registered; the comparison itself unpredicted]**
