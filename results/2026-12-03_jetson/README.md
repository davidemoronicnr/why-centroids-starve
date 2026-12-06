# The output of probes/test_theory.py on three set-ups, and the bounds of the new comparison (3 Dec 2026)

Steps 1 and 2 of the work order of 3 Dec. Findings: `FINDINGS_jetson_2026-12-03.md`.

| file | what it is |
|---|---|
| `test_theory_orin.txt` | `probes/test_theory.py` on the Jetson AGX Orin, run again on 3 Dec at 09:25:23 UTC (finished 09:31:37), with the morning's environment (Python 3.10.12, NumPy 2.2.6, aarch64). Davide's output of the morning (`/tmp/tt_jetson.txt` there) was gone, as the work order foresaw. Run with `python -B` so as to write nothing in the morning's folder; stderr empty. Start and end in `test_theory_orin.start` |
| `test_theory_orin.diff` | its `diff` against `probes/test_theory.txt`: line 5 only (1.7e-09 → 1.8e-09, 1.3e-15 → 1.1e-15). Davide's diff of the morning had the same two changes, and also the masked time of line 6 (0.3s), which here reads 0.2s as stored |
| `test_theory_laptop.txt`, `.diff`, `.start`, `.stderr` | the same on the laptop (WSL 2, Python 3.12, NumPy 2.5.5, `OPENBLAS_NUM_THREADS=4`): identical byte for byte (empty diff), 3 min 55 s |
| `test_theory_laptop_narrow.txt`, `.diff`, `.start`, `.stderr` | the laptop with NumPy's dispatched kernels disabled (`NPY_DISABLE_CPU_FEATURES="X86_V3 X86_V4 AVX512_ICL AVX512_SPR"`; the baseline is X86_V2) and OpenBLAS held to its Nehalem core (`OPENBLAS_CORETYPE=NEHALEM`; both checked to take effect before the run). Lines 5 and 6 differ: 1.8e-09, 1.0e-15, 3.7e-16 instead of 1.7e-09, 1.3e-15, 6.0e-16, the same three changes the chat measured in its sandbox. Every other character is identical |
| `bound_residual_floor.py`, `.txt` | the data of lines 1-3 replicated; the F(saddle) residuals with 36-80 golden-section steps and with the comparisons of the search perturbed by a relative 1e-16 to 1e-14. Sets the bound 1e-7 of `verify/probe_compare.py` |
| `bound_lloyd_kappa.py`, `.txt` | the cancellation factor kappa of the bars of lines 2 and 3 and the worst case n·eps·kappa (at most 1.4e-14) of the formula for the births. Sets the bound 1e-13 |
| `probe_compare_check.py`, `.txt` | the new comparison: (a) the laptop's output, (b) the Orin's and (c) the narrow-kernel output each PASS. (d) Ten altered copies of the stored output each FAIL at the altered line. Three controls (the time changed, a residual changed within its bound) PASS |

Note on `probe_compare_check.txt`: its column "character-by-character with the time masked" compares the texts
without masking the time. All four outputs print 0.2s, so the reading is the same. The file is kept as written
(rule 4).

Scripts written and run once on 3 Dec 2026; outputs not overwritten.
