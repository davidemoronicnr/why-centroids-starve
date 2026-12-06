# The text checked again, on main.tex 3c50decc

3 Dec 2026, 13:28-13:32 CET (commit 8d783fe), Claude Code, laptop (WSL 2). The text: paper_git 5fd58d8, `main.tex` SHA-256
3c50deccda2c8371a97d32f3c938d9302d896b8907153c614063c0841b1b324c (126,888 bytes, Unix line ends): the text of
4d92a21 (checked in `results/2026-12-03_paper_text/`) with the five changes of section 7.

| file | what it is |
|---|---|
| `tier0_stdout.txt`, `tier0_result.json` | tier 0 (in-process, no report folder) on the snapshot of 3c50decc: **FAIL**. 297 table cells match; one abstract check reports "phrase not found": the abstract now reads "0.1--0.2\% on held-out data", without "lower" |
| `tier0_after_phrase_stdout.txt`, `tier0_after_phrase_result.json` | the same after that phrase in `verify/recompute.py` was changed to the new wording (the comparison is unchanged): **PASS**, 297 cells, abstract 12 of 12; the snapshot matches the file on disk |
| `check_text.py`, `check_text.txt` | (a) the abstract in the checklist's form: 1,908 characters; (b) Section 3, Lemma 1, Section 5.2 as the references of the tier 1 sentence; (c) `tests/test_two_implementations.py`: no pass mark, both results printed in every report with a GPU, skipped without CUDA; (d) the Jetson's first two attempts: `curl: command not found`, exit 127; its first complete run failed check 10 of 10 of tier 1, the probe; (e) the six reports with a failed tier are tracked by git; (f) 0.053 % with the earlier run as base |

The nine tables of the snapshot are identical to those of 143b86c2 and e1548ed.
