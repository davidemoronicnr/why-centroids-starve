# The text of 5 Dec, third round (main.tex 6711f777), and the footnote's claim on the library

5 Dec 2026, 10:52-10:57 CET, Claude Code, laptop (WSL 2), after section 9 of the note of 5 Dec. The text is paper_git
01f8eae (10:51 CET), `main.tex` SHA-256 6711f7777b1f1734dc288e56601bd2698b9b990e8604e1eee7d5131aa60ebd7b: 144,038 bytes
and 2,069 lines with Unix line ends, as committed. It was read with `git --no-optional-locks`; nothing was written in
paper_git. Labels: **read**, **derived**.

| file | what it is |
|---|---|
| `tier0_stdout.txt`, `tier0_result.json` | tier 0 on the snapshot of 6711f777. Result: PASS, 297 cells, abstract "12 of 12", 1,915 characters in the checklist's form. Tables and abstract identical to the snapshot of d3bce14c |
| `compare_all_classes.py`, `.txt` | written before it was run. It compares the revival of every standard (not balanced) class at b14b3d69 and v1.16.1: `Emeans`, `NumpyEmeans`, `QuantizedEmeans`, `DistributedEmeans`, `DistributedNumpyEmeans`, `EmeansShardedCentroids`, `EmeansShardedCentroidsIVF`. For each file it lists the functions; it prints the diff of every changed one whose source names revival (a broad pattern), and lists the native names `NumpyEmeans` calls |
| `compare_native.py`, `.txt` | written after part (2) of the above, which looked only at changed files that name e-means. Of the 87 files of `faiss/` that differ, two hold the native functions of `NumpyEmeans`: `faiss/utils/distances.cpp` and `.h` |
| `compare_native_bodies.py`, `.txt` | written after: the definitions and declarations of `accumulate_cluster_sums`, `accumulate_removal_stats` and `update_removal_axes` at both commits. All six are identical |
| `distances_diff.txt` | the diff of `faiss/utils/distances.cpp` and `.h` between the two commits |

## 1. The two places of Section 2.2 against the records of today **[read]**

1. **Footnote:** "Release 1.16.1, of 4 December 2026, contains both rules, with cost-based revival as the default. By
   a comparison of the code, the revival of its standard e-means classes is that of commit b14b3d69; we did not rerun
   experiments with that release." **Matches.**
   - Release 1.16.1 is tag 44f29b1c, cut on 4 Dec at 14:29 PST and published on GitHub at 22:37 UTC
     (`results/2026-12-05_library_state/`, `git_evidence.txt` and `api/`).
   - "Contains both rules": the tag contains 16a95d63 (#5915) and 0c0f2036 (#5975).
   - "Cost-based revival as the default":
     - `unused_threshold=None` is the constructor default of `Emeans` and `NumpyEmeans`, and is set by
       `QuantizedEmeans` and `EmeansShardedCentroidsIVF`;
     - `_resolve_removal_revival` and the default threshold are identical to b14b3d69's.
   - "The revival of its standard e-means classes is that of commit b14b3d69": the morning's comparison
     (`compare_ast.txt`) covered the torch class `Emeans`. This round covers every standard class:
     - The Python functions that select candidates, pair them with the net-gain condition, choose donors, split and hand
       over are identical in `Emeans`, `NumpyEmeans` and `base.py`. So are the removal-cost accumulation of the
       backends and the native functions that `NumpyEmeans` calls.
     - The files of the sharded class, the grouping and the quantizer are identical whole.
     - `QuantizedEmeans` changed only in `check_codec_fit`.
     - The distributed `_revive` changed only in how the coordinating rank is found (`model._root_rank`).
     - `NumpyEmeans`'s training loop moved, verbatim, into the shared `_prepare_resident` / `_run_epochs` /
       `_finish_resident`. They call the same hand-over functions under the same condition and in the same order.
     - The new hooks (`_before_update`, `_apply_batch_statistics`, `_complete_epoch`, `_validate_epoch`,
       `_initialize_algorithm`, `_start_algorithm_epoch`, `_finish_algorithm`) are empty in `base.py`. Only the
       balanced classes override them, and `_revival_before_update` is False except in those classes.
     - The torch class's removal check gained a different CUDA-graph wrapper; the function it captures is identical.
     - Two Triton kernels on the revival path changed only for half-precision input (`_twin_distances`,
       `_closing_partials_kernel`: fp16 widened to fp32 before the cast to bf16). The paper's runs are in single
       precision.
   - **[derived]** The claim holds as worded: it is about the code of the revival, and says nothing was rerun.
2. **The cap of the balanced variant:** "For this variant run without its cap on the points that a cluster takes from a
   batch …". **Matches** Appendix B.2 of the second version: "keeps at most ⌈2c̄/σ⌉ points per cluster in each batch"
   (`results/2026-12-05_paper_text_d3bce14c/README.md`, place 2, and `check_places.txt`, stream 47).

## 2. What else changed on the path, recorded for completeness **[read]**

The footnote does not claim the following.
- **The Triton EMA update** (`_ema_update_kernel`, which moves the centroids, not the revival) changed how it writes its
  rounding: explicit round-to-nearest PTX instructions became plain FP32 operations, and the launch disables fusion and
  denormal flushing. It also gained a "wide" path for batches above 2^24 rows. Same intent, different code; identical
  numbers are not established.
- **The native exhaustive search** that `NumpyEmeans`'s assignment calls (`faiss.knn`) was refactored
  (`distances_diff.txt`):
  - the BLAS block sizes became parameters with the same defaults, and the inner-product buffer shrinks to the
    matrix;
  - a new rule, `should_use_blas`, sends small query slices to BLAS only on aarch64 and only inside an OpenMP parallel
    region (an IVF search's quantizer); elsewhere the old test `nx * d >= distance_compute_blas_threshold` is
    unchanged.
  - **[derived]** On x86, and for calls outside a parallel region, the arithmetic is the same.
- **`paper_git/SOURCES.md`**, row **(5 Dec, library)**, has "In the plain e-means classes … the assignment … byte-identical
  to b14b3d69". The morning's record supports this for the torch class only. With this round:
  - the Python of every standard class's assignment is identical;
  - the native search under `NumpyEmeans` changed in text but not, on x86, in arithmetic.
  - Nothing here contradicts the footnote, so the work went on as asked.
