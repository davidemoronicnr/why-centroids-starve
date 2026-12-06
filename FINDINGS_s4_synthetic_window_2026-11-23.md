# The window law on mixtures of known effective dimension (block 5)

*23 November 2026, night. Claude Code on the laptop; the authors' GPU class on the laptop GPU. Block 5 of the session of
22-23 November (`AT_SCALE_PLAN.md`, section 4c). Script `at_scale/s4_synthetic_window.py` (settings, predictions and
the two code tests in its docstring); analysis `at_scale/s4_synthetic_window_analyse.py`. Stored outputs:
`results/2026-11-23_s4_synthetic_window/` (`runs.jsonl`, `meta.json`, `analysis.txt`); code at d5cac31, clean.*

All results here are on synthetic data. By rule 7 they say nothing directly about real embeddings: they test the
law's form where D is known by construction.

**The set-up.**
- Data: 256 well-separated Gaussian components in d = 96, 2,000 rows each. The participation ratio D of each
  component's covariance is 2, 4, 8, 16, 32 or 64.
- Centroids: two per component (k = 512), from the start without the cold start.
- Run: the library's update without revival, B = k, T = 3. The window per centroid is w = 1 to 256, set through α₀.
- Seeds: 1-3.
- Measured: the starved fraction at the end (centroids below 5 % of the mean size) and the components that lost one
  of their two centroids.

## 0. In short

1. **Nothing starves for D ≤ 8 at any window, even w = 1**, and almost nothing at D = 16: at most 0.39 % per seed,
   for w ≤ 4. **[measured]**
2. **The critical window W_c, where the median starved fraction crosses 1 %:**

   | D | W_c | W_c / D |
   |---|---|---|
   | 32 | 17.7 | 0.55 |
   | 64 | 57.3 | 0.90 |

   - Below W_c starvation is massive. At D = 64 every component loses one of its two centroids for w ≤ 16 (50 % of k
     starved). At D = 32, 7-13 % of k starves for w ≤ 8.
   - From D = 32 to D = 64, W_c grows by a factor of 3.2.

   **[measured]**
3. **The registered predictions.**
   - W1 (the starved fraction falls as w grows) fails at D = 32 only. The fraction rises from 7.23 % (w = 1) to
     10.16 % (w = 2), more than the two points allowed per step, and to 11.13 % at w = 4, before it falls.
   - W2 (W_c between D and 2 D) fails at every D: W_c lies below D, and for D ≤ 16 there is no crossing at all.
   - The kill (W_c(64) < 4 W_c(4)) is not triggered: the ratio is at least 57, against the law's 16.

   **[measured]**
4. **Reading [derived; the cause is conjecture].**
   - D does set the scale of the window that protects a pair of centroids, and the dependence is steep. Low D needs no
     window at all.
   - The constant is not the one of section 7.1 of the account. On these mixtures a pair coexists from w ≈ 0.5-0.9 D,
     not from w ≈ D-2 D.
   - On DEEP, S1b found W_c' = 55-56 rows for D = 31-44 (1.3-1.8 D) [measured there]. The synthetic components are
     isolated and isotropic within their spectrum, and the DEEP clusters are neither. Which difference moves the
     constant is not tested here.
   - For S-N, the reading fits: there D ≈ 3.5-5, and on these mixtures nothing starves at such D.

---

## 1. Design and what was seen before the run

- The predictions were written on 22 Nov, evening, before any code test.
- First code test (22 Nov, 21:26): it stopped on a record bug, fixed with no change of setting.
- Second code test (23 Nov, 03:49; seed 99; D = 4 and 32; w = 2 and 32). D = 4 showed no starvation at w = 2, and
  D = 32 none at w = 32. Both pointed below W2's band. Nothing was changed after it (docstring).
- The registered run: 162 runs, 03:53-04:11, on the laptop GPU.
  - From about 04:00 a CPU-heavy diagnostic of S-N (`at_scale/sn_concentration.py`) ran at the same time.
  - The per-update times recorded in `runs.jsonl` (1.1-1.6 ms, against 0.7-0.8 ms in the code test) are therefore
    not clean.
  - No prediction uses them.

---

## 2. Results

Median over seeds 1-3 of the starved fraction at the end, % of k (from `analysis.txt`):

| D \ w | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | W_c |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | ≤ 1 |
| 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | ≤ 1 |
| 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | ≤ 1 |
| 16 | 0.20 | 0.20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | ≤ 1 |
| 32 | 7.23 | 10.16 | 11.13 | 10.74 | 1.17 | 0 | 0 | 0 | 0 | 17.7 |
| 64 | 50.0 | 50.0 | 50.0 | 50.0 | 50.0 | 6.25 | 0 | 0 | 0 | 57.3 |

- Per seed (`runs.jsonl`), the crossings are sharp. At D = 32, w = 16, the seeds give 0.78, 1.17 and 1.76 %. At
  D = 64, w = 32, they give 7.03, 6.25 and 4.88 %. **[measured]**
- The lost components follow the starved centroids. Their threshold is higher: a centroid below 5 % of its component
  (100 rows), against 5 % of the mean size (50 rows). So there are at least as many lost components as starved
  centroids: 66-80 lost against a median of 52 starved at D = 32, w = 2; all 256 lost, one starved centroid each, at
  D = 64, w ≤ 16.

---

## 3. What this changes

- **The account, section 7.1** (the window law). The form "a pair of centroids coexists when the window exceeds a
  multiple of D" survives the kill. The multiple measured here is 0.5-0.9, below the registered band. The law's
  constant is therefore not fixed by this control, and the DEEP value (1.3-1.8 D) remains a single point.
  **[measured on synthetic data]**
- **Open risk 4 of the outline** (the estimator of D) is unchanged, but its stakes are lower. The steepness (nothing
  at D ≤ 16, massive at D ≥ 32) matters more for the S-N reading than the exact constant.
- **Not tested:** anisotropy across components, overlap between components, more than two centroids per component,
  the cold start.
