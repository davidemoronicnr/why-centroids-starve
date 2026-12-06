# The numbers of the running text of Sections 4-7 against the stored outputs (29 Nov 2026, afternoon)

Step 2 of the brief of 29 Nov, afternoon. The draft checked is `paper_git/main.tex` at paper_git commit 2ef2d0a
(SHA-256 `a98e7f20…01b4`); line numbers refer to it.

- **Scope**: every numeric token of the running text and the captions of Sections 4-7 (lines 511-1687), not the
  table bodies (checked by tier 0) and not plot coordinates. Spelled-out numbers that restate outputs ("three", "a
  quarter") were included where found.
- **Rule**: a printed number restating a stored output must equal the stored value at full precision rounded once to
  the printed precision. Values were recomputed from `runs.jsonl` (medians with `statistics.median`, per-seed paired
  differences 100(a/b - 1) as in the analysis scripts) or from stored files printing more digits; where a printout
  ended in an exact half, from the runs. `paper_git/SOURCES.md` was the map.
- **Who**: four subagents of the Claude Code session, one per range (`agents/A`-`D`, scope in `check.json`), reading
  the repository only. Each folder holds its `result.json` (one row per token: class, source, stored value, single
  rounding, verdict) and the scripts that computed the values; the scripts write only to the session's scratch
  folder and are kept as the record of the computation. Every MISMATCH and AMBIGUOUS row was recomputed again by the
  main session from the stored runs (`checked_by_claude_code` in `check.json`; `FINDINGS_paper_checks_2026-11-29.md`,
  section 2).
- **Result**: `analysis.txt`. 560 tokens: 282 outputs (274 match, 3 mismatch, 5 ambiguous), 275 settings (2 wrong:
  the caption of Figure 2), 3 quoted.
- **Not part of `verify.py`**: the values were recomputed by one-off scripts per number, so tier 0 does not rerun
  this check. Status: measured (recomputation from stored outputs), at the scale of each stored run.
