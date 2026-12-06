# The text of 5 Dec against the kit, the stored outputs and the second version of e-means

5 Dec 2026, 09:12-09:22 CET, Claude Code, laptop (WSL 2); step 1 of the prompt of section 6 of the note of 5 Dec. The
text: paper_git f0f2fce, `main.tex` SHA-256 c7a26f205d9af0bba565eaac84f294da572848950852d729b5a5b589c9f34bc5 (143,558
bytes and 2,063 lines with Unix line ends, as committed; the synced checkout has Windows line ends, 145,621 bytes, and
the same text without the carriage returns).

| file | what it is |
|---|---|
| `tier0_stdout.txt`, `tier0_result.json` | tier 0 (in-process, no report folder) on the snapshot of c7a26f20: PASS, 297 cells, abstract "12 of 12". The nine tables are identical to the snapshot of 3c50decc. But the quoted entry still named "in about two passes", no longer in the abstract, and passed because a quoted entry was marked NOT CHECKED without the presence check of the others |
| `tier0_after_phrase_stdout.txt`, `tier0_after_phrase_result.json` | the same after `verify/recompute.py` was changed: the quoted phrase is "in under three passes" and is held to the presence check (a missing one is now PHRASE NOT FOUND). PASS, 297 cells, 12 of 12. No other phrase needed changing |
| `check_text.py`, `check_text.txt` | written before it was run: (a) the abstract in the checklist's form, 1,915 characters, ASCII, equal to the text in `ARXIV_CHECKLIST.md`; (b) Section 4.8 and the Discussion from the tabular runs; (c) the tolerance of tier 3 in every report; (d) the repeatability sentences; (e) Section 5.4 from the certificate's runs |
| `check_text_d.py`, `check_text_d.txt` | written after: part (d) of `check_text.py` grouped the laptop's runs by exact float equality and printed five "outcomes"; at nine significant digits they are two (relative differences inside a group 7.3e-11 and 3.3e-11) |
| `v2_statements.md` | Appendix J.1 of the second version against the library at b14b3d69, and each statement of the text about the two versions against them |
| `pdftext.py` | the standard-library text extractor used to read the two PDFs (no PDF reader is installed) |

Outcome: every number checked matches its source (below). One statement about the second version does not match as
written (`v2_statements.md`, section 3), so the work stopped after step 1.
- (b) Starved % of k, medians over seeds 1-5 (the analysis script's formula): cost-based 13.96 to 42.43, without
  revival 0.78 to 15.62, more under cost-based revival in each of the five configurations and in every seed; the
  median test error lower under cost-based revival in all five. The script registers "No prediction on the training
  error or on the starved fraction".
- (c) In each of the five tier 3 runs on the Jetson and the A100 the only number outside its tolerance is Lloyd's
  training error, below the laptop's by 0.00202 to 0.00447 %; on the laptop nothing is outside.
- (d) Laptop: two outcomes, 0.00019 % apart in training error, 0.0708 % on the test rows, 6 starved clusters. Jetson:
  the two runs with 12 CPUs agree to 1.4e-11; the run with 8 CPUs has the higher training error, the difference being
  0.05349 % of its own (0.053, the base fixed on 3 Dec, the earlier run) and 0.05352 % of theirs (0.054 at three
  decimals), and 81 more starved clusters.
- (e) 0.892 (0.829 to 0.924) of the gap; -0.422 % and -0.214 %; 4,927 to 5,079 moves.
