# The second version of the e-means paper against the text and the library (5 Dec 2026)

Read by Claude Code on 5 Dec 2026, 09:13-09:20 CET, from `bibliography/pdf/2611.09501v2.pdf` (SHA-256
`37447b17…9df3`) and, for the first version, `bibliography/pdf/bessa2026emeans.pdf` (SHA-256 `94bc2768…a411`), both as
text extracted by `pdftext.py` (in this folder; the text itself is not stored). Places are given by section, table
and appendix of the second version. The library is `third_party/faiss_e_means_b14b3d69/e_means` (its
`MANIFEST.sha256` checked: all files match). Labels: **read**, **derived**.

## 1. Is the revival of Appendix J.1 the code at b14b3d69? **[read]**

Yes, point by point, with three edge cases where the code is more specific than the text. The class is the torch
`Emeans` run in Section 4.7 (`at_scale/cost_revival_head.py`); its device path is the one the runs took.

| Appendix J.1 | b14b3d69 |
|---|---|
| A check every F = 5 batches | `base.py:21` `_CHECK_UNUSED_EVERY = 5`; `base.py:366` |
| Removal cost R_i: an EMA, with the centroids' rate, of the sum of d2(x) - d1(x) over the batch rows assigned to i, both distances from the batch's assignment before the update (Eq. 17) | `e_means_torch.py:1117`: `[U | R] <- decay [U | R] + alpha * batch sums`, after the batch's assignment and before the centroid update |
| Candidates: R_i = 0 or R_i < 0.3 R_med, R_med the median over all k | `e_means_torch.py:541-543`: `removal <= 0` or `< 0.3 * median` over all k (sorted, mean of the two middle values); `base.py:36` |
| Candidates by increasing R_i, each paired with the next donor | `e_means_torch.py:497-521`: candidates ordered by (R, index), donors by (-\|U\|, index) |
| Donors: the non-candidates, by decreasing \|U_j\| | the same, **and only centroids with positive mass** (`e_means_torch.py:510`, `self._usage > 0`) |
| Long axis by Oja's rule on y = x - c_j, c_j before the update; U_j starts at zero, u_j at a random unit vector; u_j = U_j / \|U_j\| (Eq. 18) | `e_means_torch.py:846-851` (U zero, random unit axes), `:1117-1122` (u = U / \|U\| where \|U\| > 0); the Triton kernel adds (u^T y) y |
| A pair moves only if (2/pi)\|U_j\| > R_i; the list stops at the first failing pair | `e_means_torch.py:519-521`: `pays = (cost <= 0) \| (2/pi * \|U\| > cost)`, then the prefix up to the first failure (`cumprod`). **A candidate with R <= 0 moves whatever the donor's gain**; the text's condition differs only when that donor has \|U\| = 0 |
| The pair is placed at c_j +/- s_j u_j, s_j = sqrt(2 \|U_j\| / (pi N_j)) (Eq. 19) | `torch_backend.py:25-36` (N_j before halving) |
| Donor and revived centroid each get half of N_j, R_j, U_j (and S = cN); the revived one takes the donor's axis | `e_means_torch.py:600-612`: the donor's [U \| R] halved and copied, the axis copied; the masses in the split kernel |
| R_i = 0 | the code tests R <= 0 (equal in exact arithmetic: d2 >= d1) |
| Closing: last-epoch means; a revived centroid's earlier last-epoch rows go to their second-nearest unless that one moved after them, else to the nearest current centroid; a donor's rows to the nearer of the two | `e_means_torch.py:640-684` (`_handover_finish`) and the class docstring, lines 136-145 |

The rule of the pinned 6074b69e has no pair condition (every candidate moves): Appendix J.1 describes b14b3d69, the
rule with the condition of pull request 5975, not 6074b69e. **[derived]** Whether Faiss's main branch changed the rule
after b14b3d69 is step 3.

## 2. The paper's statements about the two versions **[read]**

| Where in `main.tex` (c7a26f20) | Statement | In the versions |
|---|---|---|
| Abstract | "in under three passes" | first version 1.4 to 2.6 epochs, second 0.7 to 1.6 (both abstracts) |
| Section 1, l. 102-103 | 1.4 to 2.6 passes and 0.7 to 1.6 | as above |
| Section 1, l. 104-106 | the two versions share the update, the initial counts, the schedule and the scaling laws | Algorithm 1 of both: random initialization, N_j = 10^-10, the same EMA update. "We modify the initialization rule" (Section 3 of both) is the same sentence in both versions, about e-means against mini-batch k-means. Schedule and scaling laws not compared line by line here |
| Section 1, l. 106-108 | the first selects by decayed count, the second by an estimate of the removal cost | Appendix J and J.1 of the second |
| Section 1, l. 112-115 | revival the most influential component; +2.24 % (first) and +2.62 % (second) test error without it; the largest increase among the removals | Table 1 of both: no revival 0.3721 / 0.3967 (+2.97 %, +2.24 %) and 0.3720 / 0.3966 (+3.51 %, +2.62 %); the next largest, revival by resampling, +1.15 % and +1.62 %. Second version, Section 3.1: "Dead-cluster revival has the highest influence" |
| Section 1, l. 116-118 | without revival 26 % of the clusters with fewer than ten points (first) and 32 % (second) | 4,313 (26.3 %) in the first; 5,172 (31.6 %) in Table 22 of the second (Appendix J.2; "A cluster counts as dead when fewer than ten database vectors are assigned to it") |
| Section 1, l. 119-120 | "Both versions describe the event, a cluster that stops receiving points, without proposing a cause." | Section 3.1 of the second: "a cluster can stop receiving points and remain unused"; Appendix J: "it sometimes happens". **But** Appendix B.6 of the second (ablations of e-means-balanced, Table 12): "Capacity cap. Without the cap, an early batch can send many points to the same cluster, which then absorbs its neighbors. On the Zipf mixture, the MSE increases by 3.9% and 55 clusters die." See section 3 |
| Section 2.1, l. 299-302 | first version and release 1.16.0: every five updates, N_j below a tenth of the mean count; the second replaces the rule | Algorithm 1 (t mod 5) and Appendix J |
| Section 2.2, l. 344-347 | the second version describes cost-based revival with the follow-up condition as the revival of e-means and credits Weiss with showing that the mass-based rule removes small clusters that are not redundant | Appendix J ("Weiss (2026) showed that this rule cannot tell apart a cluster that is small because it is redundant from one that is small but useful") and J.1 (the pair condition); it also notes a pull request of Sahai |
| Section 2.2, l. 347-349 | on DEEP1M, k = 16,384, a test error 0.26 % below that with the first version's revival | Table 22: 0.38630 against 0.38729 ("mass-based e-means"), 0.256 % lower. Table 22 does not print k; 5,172 = 31.6 % of 16,384 **[derived]** |
| Section 2.2, l. 349-351 | a balanced variant adds a learned bias per cluster to the squared distance and keeps the mass-based test | Appendix B.2: "adds a learnable bias term b_j to each cluster"; B.1: "the bias is subtracted from the distance" (a sign convention); B.6: revival "whose running count N_j falls below a tenth of the mean count … i.e. the mass-based test of Appendix J" |
| Section 2.2, l. 353-355 | apart from this variant, no change touches the cold start, the batch law or the assignment | none found in the parts read; the approximate-assignment and IVF appendices not read |
| Section 4.1, l. 629-633 | the ablation of the first version, 2.24 % | Table 1 of the first |
| Section 6, l. 1798-1801 | a median of 59 % of revivals at the first check and 92 % in the first three, single-epoch runs, four sets of 10^7 rows | Appendix J.1 and Figure 33 (k = 65,536; 61 % and 93 % for five epochs) |

## 3. The one statement that does not match as written

Section 1 says both versions describe the death of a cluster without proposing a cause. The second version does
state a mechanism once, for its balanced variant without the capacity cap: an early batch sends many points to one
cluster, which then absorbs its neighbours (55 clusters die on its Zipf mixture). It is said of that variant and of
that ablation, not of e-means' dead clusters in general, and the chat's note (section 7) read page 30, where it is,
without remarking on it. **[read]** Whether the sentence stays, is narrowed to e-means' own recipe, or names that
remark is for the authors.
