# The second author's runs of 5 Dec (native Windows 11, tiers 0 to 2)

5 Dec 2026, 21:17-21:22 CET, Claude Code, laptop (WSL 2). Labels: **read**, **measured** (by the second author, on her
computer), **derived**.

**What came back.** One zip, `pc-mari_2026-12-05T140259Z.zip`, put by Davide in the `replication/` folder of the
shared copy (zip written 21:14 CET; 15,946 bytes, SHA-256 13278d4a15689a4203dfeee2a35188d9659897585b8ade379ddc287f1e0b536b).
It holds three folders, one per tier, with the label `pc-mari`:

| folder | tier | report |
|---|---|---|
| `replication/pc-mari_2026-12-05T140259Z` | 0 | PASS, 0.3 s: 297 of 297 cells, abstract "12 of 12 fine" |
| `replication/pc-mari_2026-12-05T140311Z` | 1 | PASS, 557.9 s: 14 tests pass, the 3 that need PyTorch skipped (not installed); the probe's output equal to the stored one by content, the five residuals equal |
| `replication/pc-mari_2026-12-05T201000Z` | 2 | PASS, 209.8 s, after downloading the DEEP file: lloyd25 0.404735 with 10 starved, L_norev 0.415531 with 1,126, H_norev 0.402075 with none; +0.00000 % and +0 against the laptop's reference; C1-C4 hold |

The machine, as the reports give it: Windows 11 (native), AMD64, Intel64 Family 6 Model 140, 8 logical CPUs, no GPU;
Python 3.13.0, NumPy 2.5.5, SciPy 1.18.1, pytest 9.2.0, no PyTorch or Faiss. The co-author's runs of 2 Dec
(`replication/pc-yourname_2026-12-02T*`) give the same processor model with Python 3.12.3 and PyTorch for the CPU.

The folders were unpacked unchanged (Python's `zipfile`, in a new folder, entries checked first), given the file times
of the zip and copied into `replication/`. The reports keep their CRLF line ends, as those of 2 Dec.

| file | what it is |
|---|---|
| `check_reports.py`, `.txt` | written before it was run: five checks, each with its prediction in the docstring |
| `check_reports_followup.py`, `.txt` | written after, on the two checks that printed NO |

`check_reports.py` reads its list of private strings from the export script of the authors' working copy. That script
is not in the public repository, so there the run stops at check 5 with a missing file; checks 1 to 4 print what
`check_reports.txt` holds (tried on the export at 21:21 CET). The follow-up runs in both.

**Outcome.**
- **The kit.** Tier 0 ran on the snapshot of `main.tex` b1e3f9de, the one in this repository from commit cd1a3c6 on
  (a7cc384 had 6711f777). **[derived]** The runs used the files of cd1a3c6 (committed 14:48 CET; tier 0 started at
  15:02 CET). At 21:20 CET GitHub's `main` was cd1a3c6 (`git ls-remote`). The reports do not record the commit. Tier 1
  ran the same 17 tests, in the same order, as the laptop's clean copy of 5 Dec. No file that tiers 1 and 2 run
  differs between a7cc384 and cd1a3c6.
- **No private string.** No path, user or host name, e-mail address or work-file name is in the seven files (check 5).
  The label is the second author's own.
- **Two checks printed NO; both criteria were mine and too strict** (`check_reports_followup.txt`):
  - the abstract's twelfth check is the phrase quoted from the e-means paper, "NOT CHECKED" by design since 5 Dec;
    the laptop's tier 0 on the same snapshot counts the same (11 MATCH, 1 NOT CHECKED), and the report says "12 of 12
    fine";
  - tier 2's three training errors are equal to the last bit to every x86-64 run in `replication/` (the laptop's six,
    the EPYC of the A100's two, the co-author's of 2 Dec). The Orin's three runs (ARM64) differ by one rounding unit
    (2.2e-16, relative) in L_norev and H_norev, as stored on 3 Dec. They agree to six decimals, which is what the
    paper says.
