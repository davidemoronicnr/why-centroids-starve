# The library and the literature on 5 Dec 2026

5 Dec 2026, 09:45-09:50 CET, Claude Code, laptop (WSL 2). This is step 3 of the prompt in section 6 of the note of
5 Dec, done as block 0 of the brief of 29 Nov (`results/2026-11-29_library_state/`). Labels: **read** (a record or the
code), **derived**.

| file | what it is |
|---|---|
| `git_evidence.txt` | Faiss fetched at 09:45:05 CET into the blobless clone `.venv/src/faiss_main`: the head of main, the tags, the tags containing 16a95d63, 0c0f2036 and b14b3d69, the log and diff of `contrib/e_means` since b14b3d69, and what tag v1.16.1 contains |
| `api/releases_latest.json`, `releases_list.json`, `release_tag_v1.16.1.json` | GitHub API: the release marked latest, the last ten releases, the record of v1.16.1 (with its notes) |
| `api/pypi_faiss-cpu.json`, `pypi_faiss-gpu-cu12.json` | PyPI JSON of the two packages |
| `api/pr_5908.json`, `issue_5907.json`, `pr_6000.json`, `pr_6025.json`, `pr_6042.json` | GitHub API: the proposal for separation-based revival and its issue (cited in Section 2.2), Balanced e-means, Optimal k-means, the release's version bump |
| `api/arxiv_id_list.xml` | arXiv API, `id_list` of twelve works: the e-means paper, the five arXiv works of 2026 that the paper cites, and the six others of section 7 of the note |
| `api/arxiv_search_emeans.xml` | arXiv API, title or abstract containing "e-means", newest first, 60 results |
| `api/openalex_emeans_work.json`, `openalex_cites_emeans.json` | OpenAlex: the record of arXiv:2611.09501 (W7225644861) and the works citing it (no e-mail registered) |
| `compare_functions.py`, `.txt`; `compare_backend_classes.py`, `.txt` | the standard classes at b14b3d69 against v1.16.1, function by function. **Superseded**: their line-based parser ends a function at a multi-line signature's closing "):" (at the def's own indent), so such functions were compared by their signature only |
| `compare_ast.py`, `compare_ast.txt` | the same with Python's `ast` (each function from its decorators to its last line, qualified by class), with the diff of every changed function on the standard path. This is the comparison relied on below |

## 1. The library **[read]**

- **Release 1.16.1 exists and is the latest.**
  - The tag v1.16.1 is commit 44f29b1c, "Increment to next release, v1.16.1 (#6042)", 4 Dec 2026, 14:29 PST, on main.
  - GitHub's API marks it latest, published 4 Dec, 22:37 UTC.
  - faiss-cpu 1.16.1 has been on PyPI since 4 Dec, 23:13 UTC (`info.version` 1.16.1). faiss-gpu-cu12 has no 1.16
    release.
  - The tag contains 16a95d63 (#5915, cost-based revival), 6074b69e, 0c0f2036 (#5975, the net-gain condition) and
    b14b3d69. On 29 Nov no tag contained 16a95d63.
- **What it adds to e-means since b14b3d69:**
  - Balanced e-means (#6000, 4 Dec). It has two new classes, "with the paper's recipe as the default", and its
    description says "Plain e-means is unchanged".
  - The fused Triton EMA for the IVF auto backend (#5935).
  - The release notes also list Optimal k-means (#6025), not in `contrib/e_means`.
  - The head of main (8347d00d, 4 Dec, 15:27 PST) has no later change to `contrib/e_means`.
- **The standard classes at v1.16.1 against b14b3d69** (`compare_ast.txt`):
  - *Added at 10:57.* `compare_ast.txt` covers the torch class `Emeans` with `base.py` and `torch_backend.py`, not
    every standard class as this heading reads.
    - The others (`NumpyEmeans` with its native functions, `QuantizedEmeans`, the distributed and sharded classes) were
      compared at 10:52-10:56 in `results/2026-12-05_paper_text_6711f777/`. Their revival code is b14b3d69's.
    - The native search under `NumpyEmeans`'s assignment changed in text, not on x86 in arithmetic.
  - The module constants are identical: batch laws, initial count 2^-16, a check every five updates, removal
    threshold 0.3, split gain 2/pi, mass threshold 0.1, no revival at d <= 2.
  - Identical, byte for byte:
    - the default revival (`_resolve_removal_revival`, cost-based when `unused_threshold` is None and k > 1) and the
      default threshold;
    - the candidates, the pairs with the net-gain condition, the donors, the check and the split;
    - the closing hand-over;
    - the initial values and counts, the assignment and the batch statistics;
    - the split placement and the backends' `assign`, `accumulate`, `accumulate_removal` and `split`.
  - The changed functions on the standard path carry only hooks for the balanced variant, each a no-op for the
    standard class:
    - a guard `not self._revival_before_update` (False for it);
    - `_commit_batch`, which leads to the same `_apply_statistics`;
    - `_wide_statistics(b)`, the same test `b > 2^24`;
    - a `wide=False` flag in the backends' `update`, whose path without it does the same arithmetic.
  - **[derived]** So by reading, the revival of release 1.16.1 is the rule of b14b3d69 evaluated in Section 4.7, and
    the start, the batch law and the assignment are unchanged.
  - Not compared: the training loop, refactored into shared epoch execution with new CUDA-graph handling; the Triton
    kernels (`triton_assignment.py`, 50 lines changed); and the mass-based path of 1.16.1 against 1.16.0.
  - No run was made: identical numbers are not established.
- PR 5908 (separation-based revival) and issue 5907 are still open. Section 2.2 says "remained open when checked".
- The kit pins `faiss-cpu==1.16.0` (`requirements.txt`, `requirements.lock.txt`), so it is unaffected.

## 2. The literature **[read]**

- **arXiv API (`arxiv_id_list.xml`):**
  - The e-means paper is at v2 (first version 6 Nov, v2 27 Nov), with eight authors.
  - The works on e-means that the paper cites are all at v1: 2611.18238 (Weiss, 13 Nov), 2611.22065 (Assylbekov,
    17 Nov), 2611.29241 (Tiwari and Rathore, 22 Nov), 2611.36708 (Weiss, "Revive What Pays", 26 Nov). So is
    2611.01207 (Raff and Slawinski, 31 Oct, before e-means).
  - The six others of section 7 exist with the stated numbers. Two have a second version: 2611.39057 (MA-Means, v2 of
    1 Dec) and 2611.27910 (v2 of 2 Dec).
- **Works citing arXiv:2611.09501 (OpenAlex):** 10, exactly the ten of section 7. The arXiv search for "e-means" in
  titles and abstracts finds no work after 28 Nov. Its other hits match the words, not the method. Nothing else is new.
- **Two abstracts read:**
  - "Revive What Pays": a center moves only if the predicted gain of the split it funds is more likely than not to
    exceed the predicted cost of its removal, with each estimate shrunk by its evidence. This is the "net-gain rule"
    of Sections 1 and 2.2. It reports a test error 2.9 % lower than cost-based revival; the paper quotes no number
    from it.
  - MA-Means v2 still says that EMA solvers such as e-means "cannot cross uphill barriers, destroy rare modes under
    mass-gated revival". Citing it was left to the authors in section 7.

## 3. What differs from the text, and the stop

The text is `main.tex` d3bce14c, footnote of Section 2.2: "At the snapshots checked on 24 November 2026 (commit
6074b69e …) and 29 November 2026 (commit b14b3d69 …), release 1.16.0 remained the latest release and contained neither
rule; on the main branch, cost-based revival is the default across exhaustive e-means classes".
- That remains true of those two dates.
- Since 4 Dec, however, the latest release is 1.16.1, which contains both rules, with cost-based revival (net-gain
  condition included) as the default of the standard classes. Its revival code is b14b3d69's.
- The other sentences on the library hold as worded, because each is dated or tied to the installed release:
  - Section 1, "e-means denotes here the first version, as implemented in Faiss release 1.16.0";
  - Section 2.2, "Subsequent main-branch updates introduced cost-based revival";
  - Section 4.7, "absent from the installed release when checked";
  - the limitation "outside the installed release".

As the prompt asks, the work stopped after step 3: steps 4 and 5 (export, clean-room run, findings, repository commit,
copy to the shared folder) were not done. Whether and how the text names release 1.16.1 is for the authors.
