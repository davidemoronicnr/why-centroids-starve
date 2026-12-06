# The negative control on low-dimensional tabular data (S-N)

*23 November 2026, night. Claude Code on the laptop; the authors' GPU class on the laptop GPU. Step S-N of
`AT_SCALE_PLAN.md` (sections 4b and 4c), made specific in the docstring of `at_scale/sn_negative.py` (data, settings,
predictions N1-N7 and the kill, the code test, and the reading on the excess over Lloyd added after it). Data:
`at_scale/uci_data.py`. Analysis: `at_scale/sn_analyse.py`. Stored outputs: `results/2026-11-23_sn_negative/`
(`runs.jsonl`, `meta.json`, `analysis.txt`; code at 604f6f6, clean); final centroids in
`centroids/2026-11-23_sn_negative/` (out of git). Section 3 is a diagnostic written after the run:
`at_scale/sn_concentration.py`, `results/2026-11-23_sn_concentration/analysis.txt`.*

Status labels as in the other documents. Unless stated otherwise, "measured" means:
- the three UCI sets as prepared by `uci_data.py`: duplicates removed, standardised, 10,000 test rows;
- T = 2 and the library's recipe;
- the authors' class in FP32 driven by `gpu_driver.run` in mode `epoch_own`, the code path of S-H;
- seeds 1-5, medians over the seeds.

## 0. In short

1. **The effective dimension is low on all three sets (N1 holds).** The plugin D at k = 256, over clusters with at
   least 200 rows, is 3.5 on Shuttle, 4.1 on KDD Cup 99 and 5.0 on Covertype. On DEEP it is 31-44. **[measured]**
2. **Nearest-centroid assignment adds little starvation of its own (N2' holds; kill' not triggered).**
   - L without revival leaves at most 1.56 % of k more starved clusters than Lloyd leaves from the same starts
     (Covertype, k = 256). On DEEP the figure is 28 %.
   - N2 as registered fails, and its kill is triggered. On KDD at k = 256, 16.41 % of the clusters are below 5 % of
     the mean size, but Lloyd leaves 16.80 % there.
   - The code test had shown this before the run (docstring). The reading on the excess over Lloyd was added then.
     The registered N2 and kill are reported as they stand.

   **[measured]**
3. **Few revived clusters are duplicates (N3 holds in all eight configurations):** 0.01-0.17 of them. **[measured]**
4. **Revival hurts the test MSE in every configuration (N4's first list holds; its second fails).**
   - Without revival L ends 13-96 % below L with revival. That includes Covertype at k = 1,024 and 4,096, where
     Weiss's table has the two level: −91.9 % and −95.7 %.
   - The same holds under H (N7 holds).

   **[measured]**
5. **But on Covertype and Shuttle that harm is a handful of rows** (section 3, written after the run).
   - On Covertype at k = 1,024 and 4,096, the 10 largest of 10,000 test errors carry 92-96 % of the test MSE of the
     arms with revival. Without those 10 rows, the arms with revival are level with Lloyd and with the arms without
     revival: 1.663 against 1.661 and 1.673.
   - On Shuttle the 10 largest errors carry 93-98 % of every arm's test MSE, Lloyd's included.
   - On KDD the harm is spread over the data. Without the 10 largest errors, L without revival is still 63 % below L
     with revival at k = 256.

   **[measured]**
6. **H without revival differs from L without revival more than predicted (N5 and N6 fail).**
   - N6 fails in the favourable direction on KDD: −25.6, −28.6 and −6.9 % in test MSE. Without the 10 largest errors
     the gaps are smaller but stay: medians 3.34 against 3.80, 1.62 against 1.93 and 0.50 against 0.57.
   - N5 fails in two of eight configurations. H without revival leaves more clusters starved than L at Covertype 1,024
     (18 against 15) and at KDD 1,024 (74 against 53).

   **[measured]**

**Reading.**
- On these data nearest-centroid assignment starves almost nothing beyond Lloyd, and the revived clusters are not
  duplicates. Revival removes clusters that hold real, isolated rows. On Covertype and Shuttle these are a few
  extreme rows whose centroid revival takes away. **[derived from items 2, 3 and 5]**
- This is the account's low-D half, and it agrees with Weiss (2026a) and Assylbekov (2026).
- The account does not predict that H helps on KDD (item 6). **[conjecture]** Hartigan's rule is a better local
  search than Lloyd's on its own (block 2, DR2), and on KDD's clumped data that matters more.

---

## 1. Design and what was seen before the run

- **Settings and predictions**: written on 22 Nov, evening, before the code test.
  - Data as Weiss (2026a, Section 5) describes; the KDD 10 % file from scikit-learn's mirror.
  - k from his Table 2 (256, 1,024, 4,096; Shuttle 256 and 1,024); T = 2.
  - Arms: L and H, each with and without revival, and Lloyd 25, from the same starts.
- **Code test** (seed 99, k = 256): Lloyd's own solution left up to 16 % of the clusters below 5 % of the mean size,
  so N2 and the kill counted small clusters that the data contain. N2' and kill' (the excess over Lloyd of the same
  seed) were added before the run. Nothing else was changed.
- **The run**: 200 runs, 23 Nov, 03:37-03:49, on the laptop GPU.

---

## 2. Results (from `analysis.txt`)

| set | k | B/k | window | D (plugin) | starved after update 1 | starved at the end, L_norev / lloyd25 | revivals (L_rev) | duplicates / calibration |
|---|---|---|---|---|---|---|---|---|
| Covertype | 256 | 64 | 69.8 | 4.98 | 3.12 % | 3.91 / 1.95 % | 33 | 0.01 / 0.07 |
| Covertype | 1,024 | 16 | 47.4 | 4.82 | 1.27 % | 1.46 / 1.17 % | 33 | 0.02 / 0.03 |
| Covertype | 4,096 | 4 | 26.1 | 4.80 | 0.15 % | 0.12 / 0.29 % | 108 | 0.04 / 0.03 |
| KDD | 256 | 16 | 43.4 | 4.05 | 11.33 % | 16.41 / 16.80 % | 131 | 0.06 / 0.15 |
| KDD | 1,024 | 4 | 24.2 | 3.95 | 3.42 % | 5.18 / 26.66 % | 144 | 0.05 / 0.08 |
| KDD | 4,096 | 1 | 12.4 | 2.80 * | 0.61 % | 1.88 / 4.05 % | 556 | 0.17 / 0.09 |
| Shuttle | 256 | 4 | 26.2 | 3.48 | 0.78 % | 7.03 / 8.20 % | 41 | 0.04 / 0.09 |
| Shuttle | 1,024 | 2 | 13.4 | n/a † | 0.29 % | 0.88 / 0.39 % | 95 | 0.07 / 0.06 |

\* one cluster with 200 rows or more; over clusters with 20 or more rows, 3.21. † no cluster with 200 rows; over
clusters with 20 or more, 2.68.

Test MSE, median of the paired differences, % (from `analysis.txt`):

| set | k | L_norev against L_rev | H_norev against H_rev | H_norev against L_norev | H_rev against L_rev |
|---|---|---|---|---|---|
| KDD | 256 | −69.5 | −75.3 | −25.6 | +7.9 |
| KDD | 1,024 | −58.5 | −66.8 | −28.6 | −9.8 |
| KDD | 4,096 | −12.9 | −14.9 | −6.9 | +0.6 |
| Shuttle | 256 | −64.2 | −66.6 | −3.9 | +1.5 |
| Shuttle | 1,024 | −34.8 | −38.0 | −0.8 | −4.5 |
| Covertype | 256 | −87.2 | −87.0 | +0.0 | −1.0 |
| Covertype | 1,024 | −91.9 | | +0.1 | −0.4 |
| Covertype | 4,096 | −95.7 | | −0.6 | −3.5 |

Verdicts as registered: N1 holds; N2 fails and the kill is triggered; N2' holds and kill' is not triggered; N3 holds
(eight configurations testable); N4 fails (both Covertype configurations of its second list); N5 and N6 fail; N7 holds.

---

## 3. How concentrated the test errors are (diagnostic written after the run)

Why: on Covertype the arms with revival have test MSE up to 20 times Lloyd's, while their train MSE is less than
twice Lloyd's. The diagnostic recomputes each row's squared distance to its nearest centroid from the saved centroids
(float64, CPU). It reports the share of the MSE carried by the 10 and 100 largest errors, and the MSE without the 10
largest (`results/2026-11-23_sn_concentration/analysis.txt`; medians over seeds). Its MSEs match `analysis.txt` to
the digits shown.

| set | k | arm | test MSE | share of the 10 largest | test MSE without them | train MSE | train share of the 10 largest |
|---|---|---|---|---|---|---|---|
| Covertype | 1,024 | lloyd25 | 1.708 | 0.017 | 1.661 | 1.666 | 0.0006 |
| | | L_rev | 20.82 | 0.921 | 1.663 | 2.333 | 0.293 |
| | | L_norev | 1.699 | 0.017 | 1.673 | 1.664 | 0.0006 |
| Covertype | 4,096 | lloyd25 | 0.807 | 0.014 | 0.797 | 0.767 | 0.0007 |
| | | L_rev | 19.12 | 0.958 | 0.802 | 1.432 | 0.456 |
| | | L_norev | 0.810 | 0.015 | 0.800 | 0.773 | 0.0007 |
| Shuttle | 256 | lloyd25 | 0.739 | 0.933 | 0.0498 | 0.251 | 0.557 |
| | | L_rev | 2.104 | 0.975 | 0.0534 | 1.944 | 0.661 |
| | | L_norev | 0.754 | 0.931 | 0.0506 | 0.235 | 0.500 |
| KDD | 256 | lloyd25 | 15.94 | 0.268 | 12.03 | 22.80 | 0.270 |
| | | L_rev | 19.27 | 0.473 | 10.16 | 27.62 | 0.313 |
| | | L_norev | 5.813 | 0.381 | 3.798 | 9.374 | 0.322 |
| | | H_norev | 5.272 | 0.322 | 3.339 | 7.578 | 0.286 |

- **Covertype** [measured].
  - With revival, 10 training rows carry 29 % (k = 1,024) and 46 % (k = 4,096) of the train MSE. Under Lloyd and
    without revival they carry 0.06-0.07 %.
  - These are isolated rows. Lloyd and the runs without revival keep a centroid on them. Revival takes it away, since
    such a centroid has almost no mass, and the rows then lie very far from every centroid.
  - **[conjecture]** The rows are extreme because of rare binary features, which standardisation stretches; their
    features were not inspected.
  - At k = 256 Lloyd too misses such rows (share 0.856), while both arms without revival keep them.
- **Shuttle** [measured]. Ten test rows dominate every arm, Lloyd's included. Without them the arms differ by a few
  per cent (L_rev +7 % over Lloyd at k = 256), not by the +185 % of the untrimmed MSE.
- **KDD** [measured]. Not dominated by a few rows: the 10 largest carry 27-70 % of the test MSE. Without them, the
  ordering stays: H_norev < L_norev < L_rev, H_rev and Lloyd at k = 256 and 1,024.
- **Consequence.** N4 and N7 hold as registered, but on Covertype and Shuttle their percentages measure a handful of
  rows. Weiss's Table 2 reports test MSE on the same data, and the same caution may apply to it. **[conjecture: his
  per-row errors are not available]**

---

## 4. What this changes

- **The account** (`EXPLAINING_EMEANS.md`, section 7.1). Its low-D half holds where it makes a prediction about
  mechanism. Little starves beyond Lloyd (N2'), few revived clusters are duplicates (N3), and revival removes real
  clusters (N4, section 3). Block 5 adds a synthetic counterpart: nothing starves at D ≤ 8.
- **The outline, table T5**: filled from section 2, with section 3 as its caveat.
- **The case for H.** On KDD, H without revival is the best arm by a wide margin, though nothing starves there. So
  "H helps where it repairs starvation" is too narrow. **[measured; conjecture for the cause]**

---

## 5. Limits

- The KDD 10 % file, not the full one that Weiss used. Five seeds. T = 2 only.
- D is estimated on Lloyd's clusters of the first seed only.
- The diagnostic of section 3 was not registered. It reads stored centroids and changes no verdict.
