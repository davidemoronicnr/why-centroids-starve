# The last round of 3 Dec: every tier 3 report in `replication/`

3 Dec 2026, 14:06 CET, Claude Code, laptop (WSL 2). The three reports of the round are in `replication/`
(`laptop-clean_2026-12-03T125257Z`, `jetson-agx-orin_2026-12-03T124911Z`, `nvidia-a100_2026-12-03T125152Z`), made
from the export of the working copy at commit 6285a66; this folder holds only the check across all reports.

| file | what it is |
|---|---|
| `tier3_all_reports.py` | written before it was run, with its prediction in the docstring. For every report with a tier 3 run: the exit and claims C1-C4 recomputed from `tier3_reproduce_central/result.json`; then the repeated runs of seed 1 on each machine at full precision, relative to that machine's earliest run, with the CPU count each report records |
| `tier3_all_reports.txt` | its output (run once): 12 tier 3 runs, 2 without a result (the Orin's attempts that stopped on `curl: command not found`, exit 127), C1-C4 hold in all 10 with a result |

What the second part shows (measured; read from the reports):
- Orin: the two runs with 12 CPUs online (095821Z, 124911Z) agree to the ninth digit in every arm and measure; the
  morning run (054332Z, 8 CPUs online) differs from them by 0.05349 % in the training error of NC without revival and
  by 81 starved clusters. The prediction holds; what changed between the morning and the later runs (the CPU count,
  the power mode) cannot be separated with these runs.
- Laptop (five runs, 8 CPUs): NC without revival ends in one of two codebooks (4,630 or 4,636 starved; 0.00019 % apart
  in training error, 0.071 % on the paper's test rows, 0.028 % on the auxiliary rows); Lloyd's within 0.00003 % in
  training error; H without revival in one of two states, 0.00015 % apart.
- A100 (two runs, GPU 6 both times): NC without revival identical; Lloyd's 0.0019 % apart in training error, H without
  revival 0.0055 %.
- So in training error the prediction holds on all three machines (largest difference at a fixed configuration
  0.0055 %, against 0.053 %); on the laptop's test rows NC without revival moves by 0.071 % between runs at a fixed
  configuration.
