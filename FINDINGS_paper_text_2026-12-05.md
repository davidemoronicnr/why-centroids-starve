# The text of 5 December against the kit, the second version of e-means and Faiss 1.16.1 (5 December 2026)

*Work order of 5 Dec, 09:15 (written in the chat for Davide), steps 1-5. Carried out by Claude Code in the working
copy, on the laptop, over three versions of the text, with the resumptions of 09:40 and 10:40. Labels: **read** (in
the files, the code or a record), **measured** (run here, machine named), **derived**. Times are CET, from the
commits and the files.*

## 0. In short

- **Step 1** passes on the final text. The three rounds:
  - c7a26f20 (paper_git f0f2fce; 09:12-09:22, commit 6ed5049): it stopped on one sentence. Section 1 said that
    neither version of the e-means paper proposes a cause for dead clusters, but Appendix B.6 of the second version
    (page 30) gives one for its balanced variant run without its cap. Davide narrowed the sentence.
  - d3bce14c (paper_git 50e483f; 09:38-09:42, commit a70ff5b).
  - 6711f777 (paper_git 01f8eae; 10:52-10:57, commit 4ddd977).
  - Tier 0 passes on each: 297 cells, abstract 12 of 12, 1,915 characters. Every changed sentence matches its source.
- **Step 2** (commit f500e50):
  - the public copy of `SOURCES.md` has no unresolved citation;
  - the work order of 5 Dec stays out;
  - three bare mentions of the assistant's work files had passed the export's final search of 3 Dec and are in the
    repository's commit 7131b4e. The search now takes the names without their underscore, and the copy rewords the
    three.
- **Step 3** (09:45-09:51, commits f14f7a9 and 7dd6cbd) stopped:
  - **Faiss release 1.16.1**, published 4 Dec, contains both cost-based rules, with cost-based revival the default;
    Section 2.2 said 1.16.0 was the latest at the snapshots of 24 and 29 Nov;
  - the literature holds nothing new.
  - Davide added the release to the footnote of Section 2.2. The comparison of the code behind its claim was then
    extended from the torch class to every standard class (section 3).
- **Step 4** (the export of 4ddd977, clean copy): all four tiers pass, every number of tier 3 within tolerance (`replication/laptop-clean_2026-12-05T100534Z`). The Jetson and the A100 were not rerun, because no code
  that tiers 1 to 3 run has changed since their round of 3 Dec (section 4).
- **Evening** (section 6): the second author's runs on native Windows 11, tiers 0 to 2, all pass
  (`replication/pc-mari_2026-12-05T*`); tier 2 gives the laptop's numbers to the last bit.

## 1. Step 1: the text against the kit and its sources (measured, laptop; read)

**First round, c7a26f20.** Record: `results/2026-12-05_paper_text_c7a26f20/`.
- **Tier 0's quoted phrase.** Tier 0 first passed although the abstract no longer held the quoted phrase "in about two
  passes": a quoted entry was marked NOT CHECKED without the presence check of the others.
  - `verify/recompute.py` now holds the quoted phrase, "in under three passes", to that check.
  - Then PASS: 297 cells, 12 of 12. The abstract is 1,915 characters in the arXiv form, equal to the text of the
    paper's checklist.
- **The numbers** were recomputed from the stored runs, each with its own script's formula (`check_text.py`):
  - The starved fractions of Section 4.8 are medians over seeds 1-5: 13.96-42.43 % of k under cost-based revival
    against 0.78-15.62 % without, more in every configuration and every seed.
  - The tier 3 tolerance: in the five runs on the Jetson and the A100, Lloyd's training error is the only number
    outside it, below the laptop's by 0.00202-0.00447 %.
  - Repeatability: on the laptop, two outcomes. On the Orin, the 12-CPU runs agree to 1.4e-11, and the 8-CPU run is
    0.0535 % higher, with 81 more starved clusters.
  - Section 5.4: 0.892 (0.829-0.924), −0.422 % and −0.214 %, 4,927-5,079 moves.
- **Appendix J.1 of the second version is the library at b14b3d69** (`v2_statements.md`), with three edge cases where
  the code is more specific:
  - a zero-cost candidate moves whatever the donor's gain;
  - donors need positive mass;
  - the code tests R <= 0 where the text has R = 0.
- **The stop.** Every other statement about the two versions held. One did not: Section 1's "both versions … without
  proposing a cause", against Appendix B.6 of the second version.

**Second round, d3bce14c** (`results/2026-12-05_paper_text_d3bce14c/`). The tables and the abstract are unchanged.
The four changed places match (`check_places.py`):
- "For the standard algorithm …": every mechanism in either version belongs to the balanced variant.
- The B.6 remark, quoted from page 30.
- The Jetson's run with 8 CPUs online, "0.05 % higher … 81 more" (0.05352 % or 0.05349 %, either base).
- "By more than the 0.002 % allowed, at most by 0.0045 %".

One wording note was passed on and taken up: B.2 defines the cap per batch, at most ⌈2c̄/σ⌉ points per cluster in
each batch.

**Third round, 6711f777** (`results/2026-12-05_paper_text_6711f777/`). The tables and the abstract are unchanged. Both
changed places of Section 2.2 match:
- the footnote on release 1.16.1 (section 3 below);
- the cap "on the points that a cluster takes from a batch".

## 2. Step 2: the public copy (read)

- `SOURCES.md` of paper_git gained, on 5 Dec, rows marked (5 Dec), (5 Dec, v2) and (5 Dec, library).
  - The export marks 30 citations of private files on 19 lines; among them are the two PDFs of the e-means paper
    ("copies of the cited papers", as the note under the title says).
  - None is left unresolved. `results/2026-12-05_library_state/`, cited by the new row, is exported.
- **A gap of 3 Dec.** The final search looked for the names of two kinds of work order followed by an underscore, as
  in their file names. Three mentions of the bare names passed it: one in `FINDINGS_paper_checks_2026-11-29.md`, two
  in `FINDINGS_jetson_2026-12-03.md`.
  - They are in the repository's 7131b4e, which is therefore not to be made public.
  - `release/make_export.py` now rewords them (41 passages in 28 files) and searches for the stems without the
    underscore.

## 3. Step 3: the library and the literature (read)

**The library** (`results/2026-12-05_library_state/`, fetched at 09:45).
- **The release.** Tag v1.16.1 (commit 44f29b1c, 4 Dec, 14:29 PST, on main) was published on GitHub at 22:37 UTC as
  the latest release; faiss-cpu 1.16.1 has been on PyPI since 23:13 UTC.
  - It contains 16a95d63 (#5915), 6074b69e, 0c0f2036 (#5975) and b14b3d69.
  - It adds Balanced e-means (#6000; "Plain e-means is unchanged") and #5935. The release notes also list Optimal
    k-means (#6025).
  - PR 5908 and issue 5907 are still open.
- **The comparison of the code, b14b3d69 against v1.16.1** (text, no run). In the morning, the torch class
  (`compare_ast.txt`). The two line-based comparisons before it ended a function at a multi-line signature's closing
  `):`, so they are superseded.
- **The other standard classes, at 10:52-10:56** (`results/2026-12-05_paper_text_6711f777/`), after the footnote
  claimed "the revival of its standard e-means classes":
  - The Python functions that select candidates, pair them under the net-gain condition, choose donors, split and hand
    over are identical in `Emeans`, `NumpyEmeans` and `base.py`.
  - The native functions that `NumpyEmeans` calls (`accumulate_cluster_sums`, `accumulate_removal_stats`,
    `update_removal_axes`) are identical, definitions and declarations.
  - The constants and the default revival (`unused_threshold=None`, cost-based) are unchanged.
  - The rest of the standard path:
    - `QuantizedEmeans` changed only in `check_codec_fit`;
    - the distributed `_revive` changed only in how the coordinating rank is found;
    - the sharded class's file is identical;
    - `NumpyEmeans`'s loop moved verbatim into shared code;
    - the new hooks are empty outside the balanced classes;
    - two Triton kernels on the revival path changed only for fp16 input.
- **Not established.** The Triton EMA update now writes its round-to-nearest arithmetic as plain FP32 with fusion
  disabled at launch. The native exhaustive search under `NumpyEmeans`'s assignment was refactored: the same
  defaults, and a new BLAS rule that applies only on aarch64 inside OpenMP parallel regions.
  - **[derived]** These touch the update and the assignment, not the revival, so the footnote's claim holds as worded.
  - Identical numbers would need a run, which the text says was not made.
- **`SOURCES.md`, row (5 Dec, library).** It speaks of "the plain e-means classes" being byte-identical in the
  assignment too. That is true of the Python of every standard class. The native search under `NumpyEmeans` changed
  in text, but on x86 not in arithmetic.
- **The kit** pins faiss-cpu 1.16.0 and is unaffected.

**The literature.**
- **arXiv API** (`api/arxiv_id_list.xml`):
  - The e-means paper is at v2 (27 Nov, eight authors).
  - The cited works on e-means are all at v1: 2611.18238, 2611.22065, 2611.29241 and 2611.36708.
  - Of the uncited works, MA-Means (2611.39057) and 2611.27910 have a v2 (1 and 2 Dec).
- **OpenAlex:** ten works cite arXiv:2611.09501, the ten of the chat's list. The arXiv search for "e-means" finds
  nothing after 28 Nov.
- **"Revive What Pays"** is the net-gain rule that Sections 1 and 2.2 cite.

## 4. Step 4: the clean copy (measured, laptop)

The export of 4ddd977 was copied to a new folder. A new environment was built there from `requirements.lock.txt`
(10:58-11:05) and the two DEEP files were copied in (SHA-256 4ce43bd3… and 2a3b1c38…, those of the kit). Then
`verify.py --label laptop-clean --tier all` ran, 11:05-11:16 CET, report `replication/laptop-clean_2026-12-05T100534Z`.
- **Tier 0:** PASS, 297 cells and 12 of 12.
- **Tier 1:** PASS, 259.7 s.
- **Tier 2:** PASS. The three training errors are 0.404735, 0.415531 and 0.402075, as in all eleven earlier reports that
  ran tier 2, on four machines. C1-C4 hold.
- **Tier 3:** PASS, with every number within its tolerance of the laptop's stored runs (Lloyd's training error
  −0.0000 %). C1-C4 hold.
- **NC without revival** (seed 1) ended at train 0.371396724, test rows 0.396512906, 4,636 starved. This is the second
  of the laptop's two outcomes, the same as `laptop-clean_2026-11-29T160107Z`, `…T205915Z` and
  `laptop-clean_2026-12-03T125257Z` (folder names, UTC). The other two runs gave 0.371397414, 0.396793581 and 4,630.
- **For the authors.** `replication/` now holds six executions of this seed on the laptop, all in one of the two
  outcomes. Section 6 of the text says "five executions", and the row of `SOURCES.md` lists five. The sentence stays
  true, but the count no longer equals the repository's.

**The Jetson and the A100 were not rerun.** Their last round is that of 3 Dec, 12:49-12:53 UTC, from the export of
6285a66 (`replication/jetson-agx-orin_2026-12-03T124911Z`, `replication/nvidia-a100_2026-12-03T125152Z`). Since then:
- no file that tiers 1 to 3 run has changed (`git diff 6285a66` over code, `verify/` and `tests/`);
- the snapshot `verify/paper_tables.json` and tier 0's check of the quoted phrase (`verify/recompute.py`) have
  changed. Tier 0 recomputes from stored files and gives the same result on any machine;
- the rest is documents, the export script and the records of today.

## 5. Afternoon of 5 Dec: "repeated executions" (14:45-14:47; read, measured on the laptop)

*Added at 14:47 CET, after the work order's last change of the day (section 10 of the note).* Record:
`results/2026-12-05_paper_text_b1e3f9de/`.

- **The text.** paper_git d6934bc, `main.tex` b1e3f9de. The only change is in Section 6: "On the laptop, repeated
  executions of seed 1 …" in place of "five executions".
  - Tier 0 passes on the new snapshot: 297 cells, 12 of 12, 1,915 characters. The tables and the abstract are
    unchanged.
  - **The sentence holds over the six laptop executions in `replication/`** (`check_repeatability.txt`): two outcomes,
    two runs at 0.371397414, 0.396793581, 4,630 and four at 0.371396724, 0.396512906, 4,636, the run of 5 Dec among the
    four. They are 0.00019 %, 0.0708 % and 6 clusters apart (0.0282 % on the auxiliary rows).
- **`SOURCES.md` of paper_git**, its header note (g) and two rows:
  - The row of the sentence matches.
  - The row on release 1.16.1 matches section 3 of these findings. One clause is narrower than the record: "the functions
    that changed gained hooks for the balanced variant only". Three other changes lie on the revival path, and none
    changes what it computes: the distributed coordinator's rank, fp16 widening in two Triton kernels of the hand-over,
    and the new CUDA-graph wrapper of the torch removal check.
- **The public copy** of `SOURCES.md` has no unresolved citation. The export of d45b94f is clean: 41 of 41 passages
  reworded, none of the strings left.
- **Tier 0 from a clean copy of that export.** The copy had no `.git`. Tier 0 ran with the system's Python 3.12.3,
  without NumPy, SciPy, PyTorch or Faiss: PASS, 297 cells, 12 of 12 (14:47 CET; report in
  `results/2026-12-05_paper_text_b1e3f9de/clean_copy_tier0/`, not in `replication/`, which keeps the reruns).
  - Tiers 1 to 3 were not run again: no file they run has changed, and a tier 3 run would add a seventh execution.
- **The repository.**
  - On GitHub, `main` is a7cc384, equal to the local `main`: pushed by Davide at 13:38. There are no tags.
  - The repository is not visible without credentials (the API answers 404).
  - The commit of this round goes on top of a7cc384, so its push needs no `--force`.

## 6. Evening of 5 Dec: the second author's runs (21:17-21:22; read; measured by the second author)

*Added at 21:20 CET, after item 3 of the list in section 10 of the note.* Record: `results/2026-12-05_coauthor_windows/`.

- **What came back.** The second author sent three report folders with the label `pc-mari`, one per tier, in one zip
  that Davide put in the shared folder at 21:14. They were unpacked unchanged into `replication/`:
  - `pc-mari_2026-12-05T140259Z`: tier 0;
  - `…T140311Z`: tier 1;
  - `…T201000Z`: tier 2.
- **The machine**, as the reports give it: native Windows 11, Intel64 Family 6 Model 140, 8 logical CPUs, no GPU;
  Python 3.13.0, NumPy 2.5.5, SciPy 1.18.1, without PyTorch. Her runs of 2 Dec report the same processor model, with
  Python 3.12.3 and PyTorch for the CPU.
- **The three tiers pass.**
  - Tier 0: 297 of 297 cells; the abstract "12 of 12 fine" (11 recomputed, plus the quoted phrase, which is not
    checked by design). It ran on the snapshot of b1e3f9de, which is in the repository from cd1a3c6 on, so the
    clone was of cd1a3c6. **[derived]**
  - Tier 1: the same 17 tests as the laptop's clean copy of 5 Dec. The three that need PyTorch are skipped, and the
    others pass. The probe's five residuals equal the stored ones.
  - Tier 2: lloyd25 0.404735 with 10 starved, L_norev 0.415531 with 1,126, H_norev 0.402075 with none. The three
    training errors are equal to the last bit to every x86-64 tier 2 run in `replication/`. The Orin's runs differ by
    one rounding unit in two of them, as stored on 3 Dec, and agree to six decimals.
- **No private string** is in the seven files. The label is hers.
- **Two of my checks printed NO**, and both criteria were too strict. They are kept as run, with a follow-up written
  after it (`check_reports_followup.txt`):
  - one required twelve MATCH in the abstract, which counts the quoted phrase;
  - one required equality to the last bit with the Orin.
- **The paper's sentence on the four machines still holds** (Section 6: a Windows computer of the second author, tiers
  0 to 2; "the same three training errors to six decimals on all four"). The row of `SOURCES.md` that cites her runs
  names those of 2 Dec. **For the authors:** whether it should also name these.
- **The repository.** At 21:20 GitHub's `main` is cd1a3c6, the local commit of the afternoon (pushed by Davide). There
  are no tags. The commit of these runs goes on top of it: a plain push.
