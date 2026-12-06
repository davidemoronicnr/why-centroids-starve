# The text of 3 Dec against the kit and the reports

3 Dec 2026, Claude Code. Laptop (WSL 2), the working copy at e1d7f6a plus the files below.

**The text checked is not the one the work order names.** The work order gives `main.tex` SHA-256 e52c1fb1… (124,567
bytes, 1,769 lines: paper_git commit 01038e5, the chat's edits). At 12:48 Davide merged an Overleaf commit of 05:14 UTC
(29e0f72) into it: paper_git 4d92a21, `main.tex` SHA-256 143b86c2… (126,719 bytes, 1,787 lines). The merge changes the
abstract's wording and Sections 1-3 only; "Data and code" and Section 6 are as in 01038e5. The synced checkout of
4d92a21 has Windows line ends (SHA-256 43574b90…, 128,506 bytes); the text is the same. Everything here was run on the
committed blob of 4d92a21 (`git show 4d92a21:main.tex`), with Unix line ends.

| file | what it is |
|---|---|
| `tier0_stdout.txt`, `tier0_result.json` | tier 0 (`verify.tier0`, in-process, no report folder) on the snapshot of 4d92a21: **FAIL**. 297 table cells match; one abstract check reports "phrase not found": the abstract now reads "persistence bound below $10^{-6}$" where it read "bound of" |
| `tier0_after_phrase_stdout.txt`, `tier0_after_phrase_result.json` | the same after the phrase in `verify/recompute.py` was changed to the new wording (the comparison, `hb < 1e-6`, is unchanged): **PASS**, 297 cells, abstract 12 of 12 |
| `check_passages.py`, `check_passages.txt` | every report in `replication/` read: tiers, tier 2's three training errors, tier 3's exit and claims C1-C4 (recomputed from `result.json` where the report predates the claims field), the machine; the two Jetson runs of NC without revival; the convention of `at_scale/repeat_compare.py` |
| `abstract_form_length.txt` | the abstract of 4d92a21 in the form of `paper_git/ARXIV_CHECKLIST.md`: 1,939 characters, over arXiv's 1,920. The same method gives the checklist's 1,857 on the abstract of e1548ed |

The snapshot `verify/paper_tables.json` was extracted from the blob of 4d92a21: the nine tables are identical to the
previous snapshot (e1548ed); the abstract differs in wording, with the same numbers. In the working copy, tier 0 reports
`snapshot_matches_source_on_disk: false`, because `paper_git/main.tex` on disk has Windows line ends.

The findings are in the answer of 3 Dec to Davide and, when the round is completed, in its findings file.
