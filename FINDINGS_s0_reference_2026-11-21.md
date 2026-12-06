# Set-up at scale and step S0: our update against the authors' code

*21 November 2026, first session in Claude Code (laptop, WSL 2). Covers the set-up of
`AT_SCALE_PLAN.md` (its section 3), step S0 at the reduced configuration (section 3) and at
the paper's own setting (section 7, added later the same evening), and the reading of PISCES
that the plan asks for before S1. Scripts: `at_scale/`. Stored outputs: `results/2026-11-21_*`.*

Status labels: **[read: where]** read in the paper or in code; **[measured: scale,
implementation]**; **[derived]**; **[conjecture]**. What was read:

- the paper, in the HTML version of arXiv:2611.09501 fetched on 21 Nov;
- `faiss/contrib/e_means/` as installed by faiss-cpu 1.16.0 (`base.py`, `e_means.py`,
  `torch_backend.py`, `README.md`);
- `benchs/e_means/` and `demos/demo_e_means.py` of the faiss repository, main at commit
  c11a75cb6c75 (20 Nov 2026);
- PISCES, https://huggingface.co/Nabidnur/PISCES at commit c09a3f48 (18 Nov 2026):
  `paper/pisces.tex`, `README.md`, `docs/DERIVATIONS.md`, `docs/ABLATIONS.md`.

"The library" below is `NumpyEmeans` of faiss-cpu 1.16.0, the authors' CPU class. "Ours" is
`at_scale/emeans_np.py`.

---

## 0. In short

1. **S0 holds at the reduced configuration.** On DEEP* (n = 250,000, k = 4,096, T = 3, five
   seeds, same starts) ours ends within 0.3 % of the library on average, which is the plan's
   criterion: train MSE +0.05 % with revival and +0.11 % without, test MSE -0.09 % and
   +0.15 %. **[measured: reduced configuration, real embeddings, the authors' CPU class]**
2. **The library is not the paper's Algorithm 1 in every detail** (section 2.2): it keeps
   the last partial batch of each epoch, starts the counts at 2⁻¹⁶ and perturbs a split by
   10⁻⁴. Ours followed the paper. Put back one at a time, none of these choices moves the
   loss by more than 0.1 %; only the dropped tail is visible (+0.08 % train). **[measured]**
3. **With the library's choices and its random draws, ours is as close to the library as the
   library is to itself after a one-bit change.** Past the first revival no code reproduces
   another digit for digit: the two children of a split are 2δ apart and float32 rounding
   decides which child a few points go to. The criterion I had written for this (C2) fails
   as written; the control added for the cause (C2b) holds. **[measured]**
4. **The reduced configuration reproduces the paper's ablation of revival.** With the
   library, no revival costs +2.8 % train and +2.0 % test MSE (paper at n = 10⁶, k = 16,384:
   +2.97 % and +2.24 %) and leaves 28 % of the clusters with fewer than ten points (paper:
   26.3 %), against 0.2 % with revival and 0.9 % for Lloyd from the same starts.
   **[measured: reduced configuration]**
5. **The margin over Lloyd is small on these embeddings:** at T = 3 the library ends 0.34 %
   (train) and 0.29 % (test) below our Lloyd at 25 iterations. The 3.8 % of the synthetic
   mixture of probe 9 does not carry over. **[measured: reduced configuration]**
6. **The laptop can run the authors' GPU class at the paper's ablation size:** 2.0 s per run
   of n = 10⁶, k = 16,384, T = 3 on the 4 GB card, with 0.5 GB of GPU memory.
   **[measured: 30 seeds, section 7]**
7. **PISCES does not explain why clusters starve** (section 4). **[read]**
8. **The paper's Table 1 is reproduced at its own setting, its count of dead clusters is not**
   (section 7). With the authors' GPU class, 30 seeds: removing revival costs +2.27 % test MSE
   and +3.02 % train MSE (paper: +2.24 % and +2.97 %), and the four levels are within 0.1 % of
   the paper's. Without revival 31.3 % of the clusters have fewer than ten rows, whatever the
   seed, T = 3 to 5, BF16 or FP32; the paper's Table 14 says 26.3 %, and its test error for
   that run is not the one of its own Table 1. **[measured: paper's setting, authors' GPU class]**
9. **Two by-products, exploratory** (section 7.4): with the same code the starved fraction is
   29.1 % at k = 4,096 and 31.3 % at k = 16,384, so locality in k is approximate; and with the
   batch divided by 8 at the same peak window, 48 % of the clusters starve without revival.

Not done: SIFT, anything of S1-S10.

---

## 1. Set-up (section 3 of the plan)

| step | state |
|---|---|
| git repository | Done. Commit 8603496 holds the 85 files exactly as copied from the private copy; `.gitignore` has `data/`, `.venv/`, `__pycache__/`. Nothing else is committed yet. |
| environment | Done, in `.venv/`: Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2, faiss-cpu 1.16.0, PyTorch 2.15.0 with CUDA 13.2 libraries, Triton 3.9.0 (`requirements.txt`, `requirements.lock.txt`). |
| data | DEEP* 1M done: `data/deep1b/base.1B.fbin` holds the first 1,010,000 rows of Deep1B (388 MB) and matches the three SHA-256 fingerprints the authors publish. SIFT not done (section 2.4). |
| the two checks | Done, both pass: `results/2026-11-21_setup_checks/`. |

Different from what the plan said:

- **Python 3.12.3, not 3.11.** Ubuntu 24.04 has 3.12 only, its package `python3-venv` is
  missing and `sudo` asks for a password. The environment was made with
  `python3 -m venv --without-pip` and filled by the system pip, which installs nothing
  outside the folder.
- **The check script rewrote a stored result.** `probes/test_theory.py` wrote
  `probes/test_theory.txt` on every run, the file `EXPLAINING_EMEANS.md` cites for the ρ
  check. It now prints, and stores only in a new file given as argument. Every other script
  of `probes/` still writes next to itself: none was rerun.
- **`python probes/test_theory.py` reproduces the stored output byte for byte** on this
  machine (other Python, other NumPy, other CPU): `diff` of `probes/test_theory.txt` and
  `results/2026-11-21_setup_checks/test_theory.txt` is empty. 188 s. **[measured]**
- **The smoke test of `emeans_np.py`** ran in 164 s (`emeans_np_smoke.txt`). After the
  switches of section 2.2 were added it printed the same numbers
  (`emeans_np_smoke_after_switches.txt`), so the defaults are unchanged. **[measured]**

The machine, measured (`results/2026-11-21_setup_checks/`):

- **CPU.** i7-11370H, 4 cores and 8 threads; WSL sees 6.8 GB of RAM. One pass of assignment
  at the reduced configuration (2.0 × 10¹¹ flop) with `faiss.knn`: 116 and 133 GFLOP/s on 4
  threads, 88 and 115 on 8, 105 on 2, 74 on 1 (`throughput.txt`; two runs for 4 and 8). The
  NumPy product of `emeans_np.assign` stays at 40 to 53 GFLOP/s whatever the threads. So: 4
  threads, and `faiss.knn` for the assignment in our code too. The plan's estimate for the
  laptop CPU was 60 GFLOP/s.
- **GPU.** GeForce RTX 3050 Ti Laptop, 4 GB, visible inside WSL to `nvidia-smi` and to
  PyTorch. The authors' `Emeans` picks its Triton kernels on it (`gpu_check.txt`). Reduced
  configuration: 0.18 s per run with BF16 operands (the default), 0.46 s in FP32, 0.55 s with
  the plain PyTorch kernels, after 1 to 7 s of compilation at the first call. Paper's
  ablation size (n = 10⁶, k = 16,384, T = 3): 2.2 s per run in BF16 and 4.4 s in FP32, peak
  GPU memory 492 MiB, test MSE 0.38783 in BF16 and 0.38807, 0.38849 in FP32 for one seed
  (the paper's Table 1 gives 0.3880 as the median of 30 seeds, with other starts).
  **[measured: one seed, two calls each]**
- **The FP32 kernels are not repeatable.** Two identical calls gave different centroids in
  FP32 (test MSE 0.432272 and 0.432402 at the reduced size), and identical ones in BF16.
  **[measured: one seed]**

---

## 2. The reference: the paper, the shipped library, and our code

### 2.1 The classes **[read: `faiss/contrib/e_means/__init__.py`, `README.md`]**

`NumpyEmeans` (NumPy arrays, CPU, assignment by `faiss.knn`); `Emeans` (PyTorch tensors;
on a GPU the assignment runs on Triton kernels, on CuTe kernels on H100/H200, on plain
PyTorch as fallback; FP32 data is searched in BF16 by default); `QuantizedEmeans`
(`quantizer=None` keeps FP32); `DistributedEmeans`, `DistributedNumpyEmeans`,
`EmeansShardedCentroids`, `EmeansShardedCentroidsIVF`. `TorchEmeans` does not exist.
`train(x, init_centroids=None)` accepts the starting centroids, so the same starts can be
given to both codes. The library has no option for independent batches or for updates on the
full data: those variants exist in ours only.

### 2.2 Where the paper and the library differ **[read]**

Ours was written from the paper. The library does not follow the paper everywhere, and says
so in the docstring of `NumpyEmeans` for the first two lines of this table.

| | the paper | the library | ours, by default |
|---|---|---|---|
| updates per epoch | ⌊n/B⌋: "a run therefore performs M = T⌊n/B⌋ updates" (section 3.1) | ⌈n/B⌉: the n mod B points left at the end of a shuffle form a last, smaller batch (`tail_policy: keep`) | ⌊n/B⌋ |
| initial count N_j | 10⁻¹⁰ (Algorithm 1) | 2⁻¹⁶ (`_INIT_USAGE`) | 10⁻¹⁰ |
| perturbation δ of a split | "the machine epsilon for the lowest precision floating point representation that we support (BF16)" (Appendix H.1), which is 2⁻⁷ | 10⁻⁴ (`_SPLIT_EPSILON`) | 2⁻⁷ |
| coefficients of the laws | Table 2: 0.824, -0.46, 0.90, -0.45, -0.11 and 0.035, 0.13, 0.88, 0.81 | 0.8244, -0.4617, 0.9003, -0.4498, -0.1057 and 0.035134, 0.134749, 0.876473, 0.813344 | the paper's |
| batch divided by 8 | when n > 2M (section 3.3) | `batch_law="auto"` does it when d ≤ 16; the authors' benchmark scripts ask for it themselves above 2M rows (`benchs/e_means/paper_xb.py`) | when n > 2M |
| cap of the batch | n | the power of two nearest to n/2 | n |
| revival in low dimension | as elsewhere | off when d ≤ 2 | as elsewhere |
| a cluster revived during the last epoch | not said | keeps, in its last-epoch mean, the points it received before | forgets them |
| step equal to 1, cluster without points in the batch | the formula gives 0/0 | the cluster keeps its position and its count | NaN centroid until 21 Nov; now as the library |
| statistics | | float32 | float64 |

At the reduced configuration (n = 250,000, k = 4,096, T = 3) and at the paper's ablation
setting (n = 10⁶, k = 16,384, T = 3) the consequences are: the same batch (16,384 and 65,536);
16 updates per epoch in the library against 15 in the paper, the 16th on 4,240 and 16,960
points; α0 = 0.3665 and 0.3609 in the library against 0.3678 and 0.3628 from the printed
coefficients. At T = 25 and n = 10⁶ the batch is 262,144 and the paper's rule leaves 213,568
points (21 %) out of every epoch. **[derived from the two sets of coefficients:
`results/2026-11-21_setup_checks/laws_library_vs_paper.txt`]**

Switches added to ours so that each line can be set either way (`tail`, `init_mass`, `delta`,
`reset_last`, and `draws` for the library's random draws): docstring of `emeans_np.py`.

**A latent bug in ours, fixed.** With a step equal to 1 a cluster that received no point in
the batch got N = 0 and S = 0, hence a NaN centroid. No stored result used a step of 1 (probes
9 and 9b have α0 = 0.53). The laws give α0 = 1 at n = 10⁶, k = 16,384, T = 25 (same file),
so the first run at that setting would have failed.

**On a GPU the split is not the one of the paper.** The assignment on a GPU works in BF16
by default, which resolves 2⁻⁷. With the library's δ = 10⁻⁴ the two children of a split,
once cast to BF16, are equal in 96 % of their coordinates: the median pair differs in 3
coordinates of 96, and 2 % of the pairs are equal everywhere (1,000 random unit vectors in
dimension 96; same file). For the pairs that are equal the library moves one coordinate of
the child by one unit in the last place (`_separate_splits` in `torch_backend.py`). So in the
default GPU path the two children are separated along the few coordinates where rounding
happens to separate them, not along the alternating-sign direction of the paper's equation
8; with the paper's δ = 2⁻⁷ all 96 coordinates differ. **[derived from the code and a check
of the cast; what this does to a run is not measured]**

### 2.3 What the paper says that our notes had wrong or did not have **[read]**

- The data sets are described in the paper's **Appendix A**, not K (K is the DINO10B data
  set). The exact rows and the split are in `benchs/e_means/paper_data.py`.
- **DEEP* 1M** is the first 10⁶ rows of the Deep1B base file. The evaluation set is the next
  10,000 rows, cut in two by the permutation `RandomState(1234)`: the first half is the
  validation set on which the laws were fitted, the second half the test set. Every test
  error of the paper on DEEP* 1M is on these 5,000 rows. `at_scale/deep_data.py` loads them
  and checks the authors' fingerprints.
- The **scorer**: nearest centroid by a float32 product, distance recomputed in float64 by
  direct difference (`benchs/e_means/paper_xb.py`). Ours in `s0_compare.py` does the same
  with `faiss.knn`.
- **Table 1** (the ablation: no revival +2.97 % train, +2.24 % test) is DEEP*, n = 10⁶,
  k = 16,384, T = 3, medians over 30 seeds, random starts; its training error is measured on
  the assignments of the last epoch over a fixed subset of 200,000 vectors, not on a final
  assignment of all rows.
- **Table 14** (dead clusters: 4,313 of 16,384 without revival, 47 with it) counts a cluster
  as dead "when fewer than ten database vectors are assigned to it in the final assignment".
  It does not state its number of epochs, and its test errors (0.38762 with revival, 0.39448
  without, +1.77 %) are not those of Table 1 (0.3880 and 0.3967): the two tables are not the
  same runs.
- The paper's starting centroids are the first k rows of a permutation drawn by a seeded CUDA
  generator (`paper_xb.py`); ours and the library's CPU class use NumPy. Results agree with
  the paper's in distribution only.

### 2.4 SIFT

Not downloaded. The authors' scripts define SIFT at 10M and 100M only (BigANN, either
normalised or divided by 512) and ship no fingerprints for a 1M subset, while Table 14 has
a "SIFT 1M" row (test MSE 0.196). Which rescaling that row uses is to be settled before S1
is run on SIFT: the test error of a run on each candidate decides it.

---

## 3. S0 at the reduced configuration

Script `at_scale/s0_compare.py`: its docstring holds the settings, the criteria C1 to C3, the
prediction P4, and what was added after a code test. Analysis: `at_scale/s0_analyse.py`.
Outputs: `results/2026-11-21_s0_reduced/` (`runs.jsonl`, `analysis.txt`, and the files named
below). Every number of this section is in `analysis.txt` unless another file is named.

### 3.1 The design in brief

DEEP*, n = 250,000 (the first rows of the paper's training set), k = 4,096, T = 3, the paper's
5,000 test rows, seeds 0 to 4. For each seed the starting centroids are the ones the library
draws for that seed, and every variant gets them. Train and test MSE come from a final exact
assignment of all rows.

| variant | what it is |
|---|---|
| `ref` | the library with its default recipe |
| `ours` | `emeans_np.py` as it was before S0: the paper's Algorithm 1 and printed laws |
| `aligned` | ours with the library's choices of section 2.2, its own random draws and assignment code |
| `mirror` | aligned, with the library's random draws and `faiss.knn`: only float32 against float64 is left |
| `mirror-tail`, `-mass`, `-delta`, `-alpha`, `-reset` | mirror with one choice put back to the paper's (or, for the reset, to ours) |
| `ref_ulp` | the library, with every coordinate of the clusters created by its first revival moved once by one unit in the last place |
| `lloyd25` | Lloyd, 25 iterations, same starts, empty clusters keep their centroid |

`ref`, `ours`, `aligned` and `mirror` were also run without revival (`_norev`).

### 3.2 What was changed after seeing a result

- Two code tests ran on seed 99, outside the registered seeds, before the registered run
  (`results/2026-11-21_s0_codetest_seed99/`). The first gave the mirror equal to the library
  to six digits without revival and 0.02 to 0.04 % away with revival. `at_scale/s0_trace.py`
  found why (3.4). The variant `ref_ulp` and the criterion C2b were then added; C2 was left
  as written. No other setting changed.
- The look at seed 0 (3.5) came after the registered run, because its loss without revival
  stood out. It is post hoc.
- The two traces were stored after the registered run, with the code used before it.

### 3.3 Results

Means over the five seeds:

| variant | train MSE | test MSE | revived clusters | clusters under ten points | updates |
|---|---|---|---|---|---|
| `ref` | 0.403281 | 0.433213 | 1,592 | 0.21 % | 48 |
| `ours` | 0.403479 | 0.432828 | 1,598 | 0.09 % | 45 |
| `aligned` | 0.403162 | 0.432953 | 1,613 | 0.11 % | 48 |
| `mirror` | 0.403262 | 0.432823 | 1,590 | 0.16 % | 48 |
| `ref_ulp` | 0.403226 | 0.432750 | 1,592 | 0.11 % | 48 |
| `ref_norev` | 0.414522 | 0.441858 | | 28.25 % | 48 |
| `ours_norev` | 0.414989 | 0.442526 | | 28.67 % | 45 |
| `aligned_norev` | 0.414829 | 0.442469 | | 29.08 % | 48 |
| `mirror_norev` | 0.414494 | 0.441906 | | 28.14 % | 48 |
| `lloyd25` | 0.404652 | 0.434466 | | 0.86 % | 25 |

A run with revival re-creates 1,592 clusters, 39 % of k. The spread of `ref` over the seeds
(standard deviation over mean) is 0.026 % in train MSE and 0.157 % in test MSE. Below,
differences are per seed and relative, given as mean (standard deviation over the seeds).

**C1 holds** (the plan's criterion: ours within 0.3 % of the library on average).

| | train | test |
|---|---|---|
| `ours` against `ref` | +0.049 % (0.013) | -0.088 % (0.229) |
| `ours_norev` against `ref_norev` | +0.113 % (0.240) | +0.152 % (0.200) |
| `aligned` against `ref` | -0.029 % (0.027) | -0.060 % (0.238) |
| `aligned_norev` against `ref_norev` | +0.074 % (0.227) | +0.139 % (0.241) |

The large spread without revival comes from seed 0 of the library (3.5).

**C2 fails as written.** It asked that the mirror reproduce the library seed by seed, every
difference being at most a fifth of the spread of `ref`: 0.005 % in train and 0.031 % in test.
With revival the mirror is up to 0.018 % (train) and 0.184 % (test) away. Without revival
the criterion is met (0.013 % and 0.030 %, limits 0.043 % and 0.046 %). The numbers of revived
clusters agree within 1 % for every seed (1,605 against 1,620 at the most distant). The
criterion asked for more than any code can give: the library itself, moved by one unit in the
last place, ends up to 0.024 % (train) and 0.212 % (test) away from itself.

**C2b holds** (the control added for this cause: the mirror is as close to the library as
`ref_ulp` is). Root-mean-square difference over the seeds: mirror against `ref` 0.010 % in
train and 0.117 % in test; `ref_ulp` against `ref` 0.017 % and 0.125 %. Ratios 0.59 and
0.93; the criterion allowed 1/3 to 3. So no difference between the two codes is left
unexplained at the resolution of this test, about 0.01 % of train MSE.

**C3 holds** (prediction: no single choice moves the mean loss by more than 0.1 %).

| choice put back, against `mirror` | train | test | revived clusters |
|---|---|---|---|
| tail dropped: 45 updates | +0.079 % (0.020) | +0.094 % (0.064) | 1,556 |
| initial count 10⁻¹⁰ | -0.000 % (0.008) | +0.047 % (0.130) | 1,591 |
| δ = 2⁻⁷ | +0.005 % (0.026) | -0.056 % (0.167) | 1,596 |
| α0 from the printed coefficients | +0.000 % (0.023) | +0.056 % (0.100) | 1,595 |
| reset at revival | -0.001 % (0.000) | -0.000 % (0.001) | 1,590 |

Only the tail is distinguishable from zero. The mirror itself revives 1,590.

**P4 is inside its predicted range** (not a criterion: a first look at the paper's ablation
and at locality in k).

| | train, no revival | test, no revival | clusters under ten points, without / with revival |
|---|---|---|---|
| the library, reduced configuration | +2.79 % (0.20) | +2.00 % (0.30) | 28.25 % / 0.21 % |
| ours, reduced configuration | +2.85 % (0.08) | +2.24 % (0.08) | 28.67 % / 0.09 % |
| the paper, n = 10⁶, k = 16,384 | +2.97 % | +2.24 % | 26.3 % / 0.3 % |

With the definition of S1 (fewer than 5 % of the mean size, here at most 3 points) the
library without revival has 25.44 % of its clusters starved, against 0.01 % with revival and
0.23 % for Lloyd. None is empty. The same points per cluster (61) at a quarter of the paper's
k gives the paper's numbers: this is what locality in k (section 3 of `EXPLAINING_EMEANS.md`)
predicts, measured here at two values of k only, one of them not ours.
*Corrected by section 7: with the same code at both k the fraction under ten rows is 29.1 % at
k = 4,096 and 31.3 % at k = 16,384, and the paper's 26.3 % is reproduced at neither. The
agreement above with 26.3 % was a coincidence; the agreement on the loss is real.*

A quarter of the centroids nearly unused and a loss 2.8 % higher is what the high-resolution
law MSE ∝ k^(-2/D) gives for D between 21 and 24 (from 25.4 % or 28.3 % of the centroids
lost); the paper's two numbers give D = 21 (`derived_effective_dimension.txt`). **[derived;
assumes that law and that the starved clusters carry nothing]**

**Against Lloyd** (25 iterations, same starts; a reference line): `ref` ends at -0.339 %
(0.053) in train and -0.288 % (0.149) in test; `ours` at -0.290 % and -0.377 %; `ref_norev`
at +2.44 % and +1.70 %. Lloyd leaves 0.86 % of its clusters under ten points.

**What the test set can resolve.** It has 5,000 rows. Two codebooks of the same quality
differ on it by about 0.1 % (`ref_ulp` against `ref`), so with five seeds a test difference
below about 0.1 % is not resolved. The train MSE resolves 0.01 to 0.02 %.

**Time per run** on 4 threads: 6.5 s for the library and for the mirror, 13.7 s for ours with
its NumPy assignment, 121 s for Lloyd at 25 iterations.

### 3.4 Why two codes part at the first revival **[measured: two seeds]**

`trace_seed99.txt` and `trace_seed1.txt` follow the library and the mirror update by update.

- Up to and including the first revival, which comes after the fifth update, the two codes
  hold the same state to 6 × 10⁻⁸ and split the same clusters from the same donors: 1,123
  clusters for seed 99 and 1,145 for seed 1. More than a quarter of the clusters are
  re-created at the first check.
- In the next batch, 16 points of 16,384 go to the other child of a split, in both seeds, and
  nothing else differs. For those points the two squared distances, which are about 0.4,
  differ by about 10⁻⁷: float32 rounding decides.
- Over all the points of the split pairs (more than half of that batch) the gap between the
  two children has a median of 1.3 × 10⁻⁵, and 4 % of the gaps are below 10⁻⁶. The children
  are 2δ = 2 × 10⁻⁴ apart in relative terms.
- With 4 points per cluster per batch one point moves a centroid by a few hundredths. From
  there the two runs are two draws of the same process: at the end almost every centroid
  differs.

### 3.5 Seed 0 of the library is not like the other seeds **[measured, post hoc]**

For seed 0 the library draws its starting centroids and the shuffle of its first epoch from
the same permutation. Its first batch then contains all 4,096 starting rows, where chance
gives 268 and seeds 1 to 4 have 230 to 282 (`seed0_first_batch.txt`). Every cluster receives
at least its own starting point in the first batch.

| | seed 0 | seeds 1 to 4 |
|---|---|---|
| `ref_norev`, clusters under ten points | 1,034 | 1,159 to 1,210 |
| `ref_norev`, train MSE | 0.413018 | 0.414502 to 0.415311 |
| `ref`, revived clusters | 1,496 | 1,561 to 1,642 |
| `ours_norev` (its own shuffles), clusters under ten points | 1,182 | 1,148 to 1,183 |

Two consequences. With the library's draws, seed 0 should not be mixed with other seeds.
And giving every cluster one sure point in the first batch removes only 13 % of the dead
clusters (1,034 against a mean of 1,188): starting with no point in the first batch is not
what kills most of them.

### 3.6 What S0 decides for the next steps

- Our update can stand for the library in S1 to S3 at the level of 0.1 %. Its two variants
  that the library does not have, independent batches and updates on the full data, are not
  checked by S0: they share all the code except the lines that draw the batch.
- S1 to S3 should use the library's choices (the `mirror` settings): the comparisons are
  with the library, and `faiss.knn` halves the time.
- With the library's draws, use seeds 1 to 5.
- Effects below 0.1 % have to be read on the train MSE, or with more seeds.
- **The prediction of S3 needs rewording before S3 is run.** It says that only mini-batches
  with revival beat Lloyd "by more than a fraction of a per cent", from the 3.8 % of probe
  9. On DEEP the full algorithm beats Lloyd by 0.3 %. What is large here is the cost of
  removing revival (2.8 %), so the four cells of S3 should be compared with one another
  and with that number.

---

## 4. PISCES **[read: `paper/pisces.tex` and the files listed above]**

The plan asks to check, on the report itself, whether PISCES explains why clusters starve
under e-means. It does not.

- It takes dead clusters as given ("clusters whose mass collapses") and changes how they are
  re-seeded: children at c ± sqrt(2λ1/π) u1 along the donor's principal axis, donor with the
  largest N λ1, revival at every batch during the first 30 % of the steps with threshold 0.2,
  the step multiplied by 1.4, sparse assignment.
- Its "mechanism" section shows when revivals happen, tests its Lemma 2 (a split removes
  (2/π) N λ1) on real clusters, and counts the profitable split-and-merge moves left in a
  codebook. There is no variant without sampling noise, nothing on duplicates and nothing on
  the dimension of a cluster.
- Two things in it touch our account. (a) It reports the starved tail: "e-means leaves 0.19%
  of its clusters with fewer than 10 rows" (README; DEEP* 1M, k = 16,384, 3 epochs, one seed,
  with revival). (b) It attributes the failure of its every-batch revival at k = 65,536 to
  the noise of the counts: about one row per cluster per batch, "a Poisson count with relative
  standard deviation 1". That is the noise of the revival decision, which is our section 6
  of `EXPLAINING_EMEANS.md`, not the starvation of section 7.
- It reads the benefit of approximate assignment as "annealing-like noise" and says this is
  "a hypothesis, not a proven mechanism".

Useful for our steps: its baseline is the same class as ours (`NumpyEmeans`, faiss 1.16.0),
on the same fingerprint-checked DEEP* rows, with 4 threads; its development proxy is our
reduced configuration (250,000 rows, k = 4,096); and its audit prices the deletion of a
cluster exactly, as the sum over its rows of the distance to the runner-up centroid minus
the distance to their own, which is the quantity S2 needs.

---

## 5. Limits

- One data set, one configuration (61 points per cluster), T = 3, five seeds, one of which
  is special for the library (3.5).
- The comparison of ours with the library (section 3) was run at the reduced configuration
  only. At the paper's size only the authors' GPU class was run (section 7).
- Section 7 uses the library, not the research code that produced the paper's tables. Its
  criterion R3 failed and the reason is not identified. The T-scan and the small-batch run have
  10 seeds, and the two observations of 7.4 had no prediction written before them.
- C2 failed as written. C2b and `ref_ulp` were added after a code test on a held-out seed
  and before the registered run; the factor 3 in C2b was my choice.
- The paper's own numbers were produced by other code than the library (research code on an
  H100, BF16 assignment, starts drawn by a CUDA generator, 30 seeds). We agree with them in
  distribution at best.
- Lloyd here is ours (empty clusters keep their centroid), not the Faiss k-means that the
  paper uses as baseline.
- The independent-batch and full-data variants of ours have no counterpart in the library
  and are not validated by S0.
- Of the library I read the CPU class and the base it shares with the others in full, and of
  the GPU classes only the constructor, the training loop's shuffles and `_separate_splits`.
- The GPU numbers and the two traces are one or two seeds.
- The effective dimension of 3.3 is a back-of-envelope reading, not a measurement (S4 is).

---

## 6. Next

1. **S1.** Its first prediction is met as a by-product, at both sizes: with the authors' code
   and no revival, 25 % (k = 4,096, CPU class) to 29 % (k = 16,384, GPU class) of the clusters
   are below 5 % of the mean size at the law's window, against 0.2 % for Lloyd. What S1 still
   has to show is the control (the same schedule on the full data: no starvation) and the
   dependence on the window. Both can be run with the authors' own classes: their
   `begin` / `accumulate` / `update` loop takes whatever batch the caller sends, so independent
   batches and full-data statistics can be fed to it, on the GPU, in seconds per run. That
   would remove the need to trust our NumPy variants for the controls. **[read in the
   library's README and `base.py`; not tried]**
2. **S6 and S7 have a first data point each** (7.4): the starved fraction is not a function of
   the peak window alone, and it grows slowly with k at fixed points per cluster.
3. **Reword the prediction of S3** (3.6) before running it.
4. **SIFT**: identify the rescaling of the paper's "SIFT 1M" (section 2.4).
5. **The dead clusters of Table 14.** If it matters, ask the authors what the "off" row is: it
   is not their Table 1's run without revival.

---

## 7. The paper's row at n = 10⁶: the second half of S0 (added the same evening)

Davide allowed the laptop GPU for runs of the authors' GPU class at this size. Script `at_scale/s0_paper_row.py`: its docstring holds the settings, the criteria
R1 to R4, the T-scan and R5 added after a code test, and the two exploratory runs added after
the registered results. Analysis: `at_scale/s0_paper_row_analyse.py`. Outputs:
`results/2026-11-21_s0_paper_row*/`, each with its `analysis.txt`. The script and its criteria
were committed (ae4ca36) before the registered run.

### 7.1 The design in brief

The authors' `Emeans` on the laptop GPU (Triton kernels), DEEP* 1M, k = 16,384, T = 3, the
throughput batch (B = 65,536, α0 = 0.3609, 48 updates), with and without revival, seeds 1 to
30. The starts are the library's own for the seed, a permutation drawn by a CUDA generator,
which is also how the paper draws its starts; the runs of one seed share them. Two arms: BF16
operands in the assignment (the library's default and the paper's format) and FP32.

Measured as the paper does: test MSE on its 5,000 test rows; train MSE "on the codes the final
epoch itself produced", over the first 200,000 training rows (the paper's subset is not
specified); dead clusters as those with fewer than ten rows in a final assignment of all 10⁶
rows. The exact assignment runs on the GPU; on the rows checked it picks the same centroid as
the CPU scorer of section 3 for every row and gives the same MSE to the eight digits printed.

### 7.2 What was changed after seeing a result

- A code test on seed 99, outside the registered seeds
  (`results/2026-11-21_s0_paper_row_codetest_seed99/`), gave the levels of Table 1 and 31.5 %
  of the clusters under ten rows, outside the range I had set for R3. R3 was left as written.
  A scan over T = 4 and 5 (BF16, seeds 1 to 10) and a criterion R5 were added, to see whether
  Table 14 is another number of epochs.
- After the registered run and the T-scan were analysed, two exploratory runs were added,
  with no criterion: the batch divided by 8, and the reduced configuration with the same code.

### 7.3 Results

BF16 arm, medians over the 30 seeds (`results/2026-11-21_s0_paper_row/analysis.txt`):

| | here, with revival | here, without | paper, with | paper, without |
|---|---|---|---|---|
| test MSE (paper: Table 1) | 0.38761 | 0.39642 | 0.3880 | 0.3967 |
| train MSE, last-epoch codes (Table 1) | 0.36093 | 0.37182 | 0.3613 | 0.3721 |
| clusters under ten rows (Table 14) | 26 (0.16 %) | 5,134 (31.3 %) | 47 (0.3 %) | 4,313 (26.3 %) |
| imbalance (Table 14) | 1.188 | 1.807 | 1.194 | 1.647 |
| test MSE (Table 14) | 0.38761 | 0.39642 | 0.38762 | 0.39448 |

| cost of removing revival, per seed | here: median (standard deviation) | paper |
|---|---|---|
| test MSE | +2.27 % (0.15) | +2.24 % |
| train MSE, last-epoch codes | +3.02 % (0.05) | +2.97 % |
| train MSE, final assignment | +3.00 % (0.04) | |

- **R1 holds**: the cost of removing revival is the paper's.
- **R2 holds**: with revival both levels are 0.10 % below the paper's.
- **R3 fails**: 31.33 % of the clusters under ten rows without revival (30.95 to 31.90 over
  the seeds), where my range was 23 to 30 % around the paper's 26.3 %. With revival 0.16 %.
- **R4 holds**: the FP32 arm gives +2.30 %, +3.02 % and 31.37 %.
- **R5 fails**: no T matches Table 14 without revival. At T = 3, 4, 5 the fraction under ten
  rows is 31.3 %, 31.4 %, 31.6 % and the test MSE 0.39642, 0.39594, 0.39582, against 26.3 %
  and 0.39448. With revival, T = 3 gives Table 14's number (0.38761 against 0.38762), and
  T = 3 and 5 give those of the paper's Table 5 (0.38761 and 0.38680 against 0.38788 and
  0.38692).
- The batch divided by 8 is not Table 14 either: 48.2 % under ten rows (7.4).

What this says:

- The plan's first target is met. With the authors' code at the paper's setting, removing
  revival costs +2.27 % of test MSE, and the four numbers of the paper's Table 1 are
  reproduced within 0.1 %. **[measured: 30 seeds, authors' GPU class, laptop GPU]**
- The second target is not. The library leaves 5,134 clusters under ten rows, not 4,313, and
  this count hardly moves with the seed, with T or with the precision. The paper's two tables
  disagree with each other on the run without revival (test MSE 0.3967 in Table 1, 0.39448
  in Table 14), and the library agrees with Table 1. So the "off" row of Table 14 is some
  other condition. I could not identify it. **[measured; cause not identified]**
- For our account the starved fraction is larger than the 26 % we had quoted from the paper:
  with the library, 31.3 % of the clusters end under ten rows and 28.7 % under 5 % of the mean
  size (4,694 of 16,384); none is empty.
- Each run takes 2.0 s in BF16 and 4.3 s in FP32, with 488 MiB of GPU memory.

### 7.4 Two observations from the exploratory runs **[measured; no prediction was written]**

**The starved fraction grows slowly with k at fixed points per cluster.** Same class, same
kind of starts, seeds 1 to 30, 61 points per cluster, BF16
(`results/2026-11-21_s0_paper_row_reduced/analysis.txt`):

| | k = 4,096, n = 250,000 | k = 16,384, n = 10⁶ |
|---|---|---|
| clusters under ten rows, no revival (range over seeds) | 29.14 % (27.81 to 29.93) | 31.33 % (30.95 to 31.90) |
| clusters under 5 % of the mean size, no revival | 26.4 % | 28.7 % |
| cost of removing revival: test, train (final assignment) | +2.15 %, +2.90 % | +2.27 %, +3.00 % |
| clusters re-created with revival | 1,622 (40 % of k) | 6,902 (42 % of k) |

The two ranges do not overlap. Locality in k holds to a first approximation, not exactly: a
fourfold k adds two points to the starved fraction and a tenth of a point to the loss.
The CPU class at k = 4,096 (section 3) agrees with the GPU class there: 29.0 % for its seeds
1 to 4.

**At the same peak window, a batch eight times smaller starves many more clusters.** The
"quality" batch at the paper's setting is B = 8,192 with α0 = 0.0555 and 369 updates: 0.5
points per cluster per batch, and a peak window of 17.5 points per cluster against 18.2 for
the throughput batch (`results/2026-11-21_s0_paper_row_quality/`, 10 seeds). Without revival
48.2 % of the clusters end under ten rows (47.9 to 48.8) and the loss is 4.5 % (test) and
6.2 % (train) higher than with revival. With revival the result is as good as with the large
batch (test 0.38736, train 0.36022) and 18,730 clusters are re-created, more than k. So the
starved fraction is not a function of the peak window alone: at the same window it grows
with the number of updates. Probe 10b saw the same on one blob, where the window at which
half of the runs starve doubled when the step went from 0.35 to 0.1.
