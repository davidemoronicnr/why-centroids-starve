# The text of 5 Dec, fourth round (main.tex b1e3f9de)

5 Dec 2026, 14:45-14:47 CET, Claude Code, laptop (WSL 2), after section 10 of the note of 5 Dec. The text is paper_git
d6934bc (14:43 CET), `main.tex` SHA-256 b1e3f9deafa932c039cdcc6fd1ba96237e262126e76316c2315732a4c5e13bda: 144,042 bytes
and 2,069 lines with Unix line ends, as committed. It was read with `git --no-optional-locks`; nothing was written in
paper_git. The only change against 6711f777 is in Section 6 (line 1894): "five executions" became "repeated
executions". Labels: **read**, **derived**.

| file | what it is |
|---|---|
| `tier0_stdout.txt`, `tier0_result.json` | tier 0 on the snapshot of b1e3f9de: PASS, 297 cells, abstract "12 of 12", 1,915 characters. Tables and abstract identical to the snapshot of 6711f777 |
| `check_repeatability.py`, `.txt` | written before it was run: the sentence of Section 6 recomputed from every laptop tier 3 result in `replication/` |
| `clean_copy_tier0/` | tier 0 run from a clean copy of the export (`FINDINGS_paper_text_2026-12-05.md`, section 5) |

## The sentence and the two rows of `paper_git/SOURCES.md` (d6934bc)

- **Section 6**, "On the laptop, repeated executions of seed 1 of NC without revival ended in one of two outcomes,
  0.0002 % apart in training error, 0.07 % apart on the 5,000 test rows and 6 starved clusters apart". **Matches.**
  - The laptop's six executions in `replication/` fall into two outcomes: two runs at 0.371397414, 0.396793581, 4,630;
    four at 0.371396724, 0.396512906, 4,636. The run of 5 Dec is among the four.
  - The outcomes are 0.00019 %, 0.0708 % (0.0707 % with the other base) and 6 clusters apart, and 0.0282 % on the
    auxiliary rows.
- **The row of that sentence**, marked (5 Dec): its two outcomes, its distances and the sixth execution "in the second
  outcome" all **match** `check_repeatability.txt`.
- **The row on release 1.16.1** (5 Dec, library). **Matches** section 3 of the findings and the records
  (`results/2026-12-05_library_state/`, `results/2026-12-05_paper_text_6711f777/`):
  - the dates (tag commit 4 Dec, 22:29 UTC; faiss-cpu on PyPI that evening, 23:13 UTC);
  - the commits contained;
  - the identity of the revival functions, of the native functions for the removal statistics, of the constants and of
    the default;
  - the two changes outside the revival.

  **A remark, for the authors.** The row says that "the functions that changed gained hooks for the balanced variant
  only". That was the morning's reading of the torch class. Over every standard class, three other changes lie on the
  revival path; none changes what the revival computes:
  - the distributed `_revive` finds the coordinating rank in another way (`model._root_rank`);
  - two Triton kernels used at the closing hand-over (`_twin_distances`, `_closing_partials_kernel`) widen fp16 input to
    fp32 before casting to bf16; the paper's runs are in fp32;
  - the torch class's removal check is captured through a new CUDA-graph wrapper.

  Off that path, the training loops moved into shared code. **[derived]** The row's claim about the revival holds;
  this one clause is narrower than the record.
