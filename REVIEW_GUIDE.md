# Review guide: where the central comparison is computed

*24 November 2026. For a colleague who checks the code behind "Why centroids starve". Line numbers are those of
commit `HEAD` of branch `at-scale` on 24 Nov. To rerun seed 1 of the three arms and compare with the stored numbers:
`./reproduce_central.sh` (about 5 minutes on a 4 GB GPU; details in `at_scale/reproduce_central.py`).*

Every reported run at n = 10⁶ goes through **`at_scale/gpu_driver.py`**. It drives the authors' `QuantizedEmeans`
(faiss 1.16.0, FP32) batch by batch through its public loop: `begin`, `update`, `end_epoch`, `finalize`. The update,
schedule, shuffles, revival and closing are the library's. The driver replaces only the assignment of each batch
(mode `epoch_own`), and observes what the library does.

## 1. The weighted assignment, argmin_j w_j ‖x − c_j‖²

- **`gpu_driver.py:54-68`, `assign(x, c, xn, w)`.** Squared distances in float32 by the expansion
  ‖x‖² − 2x·c + ‖c‖², clamped at 0, multiplied column-wise by `w` (line 65), then the row minimum.
  - With `w = None` it is nearest-centroid assignment: arms L_*, lloyd25, and every scoring.
  - TF32 is switched off by every caller (`torch.backends.cuda.matmul.allow_tf32 = False`).
- **`gpu_driver.py:206-208`, the weight.** For `rule='hartigan_kish'`, w_j = m_j / (m_j + 1) with
  m_j = max(N_j² / Q_j, 1).
  - N_j is the library's own decayed mass `m._usage`, read before the update.
  - The weight is computed before every batch, from the state after the previous update.
- **`gpu_driver.py:212-229`, the batch.** The labels from `assign(rows, C, xn, w)` give the batch's sums and counts
  (`stats`, line 86). These go to the library's `update`, which applies its EMA and, every five updates, its revival.

## 2. The effective sample size m_j = N_j² / Q_j (Kish)

Q_j is the sum of the squared weights of the rows behind c_j:
- **Start, `gpu_driver.py:161`.** Q = N(0)²: a starting centroid is one row, m = 1.
- **Every update, line 230.** Q ← (1 − a)² Q + a² n_j, with a the library's scheduled step for that update and n_j
  the batch count (each of the n_j rows enters with weight a; the old ones are scaled by 1 − a).
- **At a revival, lines 231-233.** Donor and child get Q_donor / 4 while the library halves their N, so m is
  unchanged.
- **The donors and targets of a revival** are taken from the library's own choice. A wrapper around its private
  `_choose_splits` (lines 165-178) records them and changes nothing.

The derivation is in `EXPLAINING_EMEANS.md` (section 7), and the paper's Section 3 gives it. A second, independent
implementation of the same rule is `at_scale/emeans_np.py:36-43` (definition) and `:159, 187-197, 218` (NumPy, CPU). It
was used at the reduced size in S2 (`FINDINGS_s2_sh_2026-11-22.md`).

## 3. Revival switched off

- **The arms `*_norev` pass `tau = 0.0`.**
  - `gpu_driver.py:146` hands it to the library as `unused_threshold=tau`.
  - Line 155 asserts that the library's resolved recipe carries exactly that threshold.
- **The library at τ = 0** (`faiss/contrib/e_means/e_means_torch.py:323-332` of the installed 1.16.0,
  `_choose_splits`):
  - its threshold is sum(N) · τ / k = 0, so no cluster qualifies and no split is made;
  - the check still runs every five updates (`base.py:278`).
- **What is recorded.** `revivals.total` (line 247) is the library's `n_splits` counter. Every stored `*_norev` run
  has 0 there, and the analyses print it (for example `results/2026-11-22_sh_paper/analysis.txt`, column
  "revivals").

## 4. Starved clusters

- **`gpu_driver.py:106-109`, `sizes(lab, k, n)`.** A cluster is starved when it holds fewer than 0.05 · n / k rows
  (at most 3 at n/k = 61). It also counts clusters below 10 rows and empty ones.
- **The labels are an exact nearest-centroid assignment of all training rows** (`assign` with `w = None`). They are
  taken at the checkpoints `CHECK` (line 50, lines 238-239), after the closing step (line 243), and in `score_sets`
  (lines 326-333). They are not the library's last-pass labels.

## 5. What protects each part

| part | protection | where |
|---|---|---|
| data | the authors' SHA-256 fingerprints of the training and test rows; SHA-256 of the auxiliary rows | `deep_data.py:59-74, 84-91` |
| recipe | assertion that B, α₀ and τ are those the library resolved | `gpu_driver.py:155` |
| modes and rules | assertions on the mode, the rule, and that a weighted rule runs only with our own assignment | `gpu_driver.py:137-139` |
| revival bookkeeping | assertions that a revival's donors and targets are distinct and disjoint (else Q / 4 would apply once for two splits) | `gpu_driver.py:169-170` |
| driver against the library | the driver's loop reproduced the class's own `train()` bit for bit (nearest rule) | `results/2026-11-21_s1_codetest_seed99/` |
| repeatability | repeat runs: lloyd25 and H_norev within 0.0013 % per seed on one machine; A100 against laptop, same starts: up to 0.05 % (train) | `results/2026-11-23_repeatability/`, `results/2026-11-23_dgx_d1/` |
| results finite | `finite` recorded per run | every `runs.jsonl` |

**Not protected by a test**:
- the recursion for Q and the weight w. No unit test compares them with a direct sum of squared weights on a small
  case.
- the two implementations of section 2 were never run on the same seed and compared.

Both are cheap to add, and a reviewer may want to start there.
