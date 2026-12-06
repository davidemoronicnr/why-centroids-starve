# The public export checked before the repository is made public (3 Dec 2026, evening)

Claude Code, laptop (WSL 2). The export of commit 9c2b37d, the first with the passages that named the assistant's
working files reworded (`release/make_export.py`, `WORK_FILE_EDITS`; `RELEASE_MANIFEST.md`, revision of 3 Dec
evening), was copied to a new folder without its `.git`. Every script outside `third_party/` compiles. Then, with the
clean-room environment of the afternoon (made from `requirements.lock.txt`):

| file | what it is |
|---|---|
| `tiers01_stdout.txt` | `verify.py --label laptop-clean --tier 0`, then `--tier 1`, started 14:53:39 UTC: tier 0 PASS (297 cells, abstract 12 of 12); tier 1 PASS with one test skipped, `test_two_implementations`, because no data had been copied into the folder. The probe is the same by content (residuals 4.3e-11 to 6.0e-16) |
| `two_impl_stdout.txt` | the skipped test alone (`pytest tests/test_two_implementations.py`), with the DEEP files linked into the copy: passed; the two implementations of the weighted rule 0.0086 % apart in training error, 0 clusters (no pass mark, as in every report) |

Their report folders stayed in the scratch copy: the changes are to documents, comments and docstrings only, and
tiers 2 and 3 were not rerun.
