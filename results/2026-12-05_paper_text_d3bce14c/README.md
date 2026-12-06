# The text of 5 Dec, second round (main.tex d3bce14c), against the kit and its sources

5 Dec 2026, 09:38-09:42 CET, Claude Code, laptop (WSL 2). This is step 1 of the prompt in section 6 of the note of
5 Dec, redone on the new text as Davide asked after section 8 of that note.

The text is paper_git 50e483f (09:37 CET), `main.tex` SHA-256
d3bce14c4b0a9594d8095ec2d43466670f47efbffa897e97dd2afd533284bbed: 143,751 bytes and 2,065 lines with Unix line ends, as
committed. The synced checkout has Windows line ends. Nothing was written in paper_git: it was read with
`git --no-optional-locks`.

| file | what it is |
|---|---|
| `tier0_stdout.txt`, `tier0_result.json` | tier 0 (in-process, no report folder) on the snapshot of d3bce14c (`verify/paper_tables.json`). Result: PASS, 297 cells, abstract "12 of 12". The nine tables and the abstract are identical to the snapshot of c7a26f20, and no phrase check needed changing |
| `check_places.py`, `check_places.txt` | written before it was run. It checks the four places that changed against c7a26f20 (section 8 of the note), each against its source, and counts the abstract in the checklist's form |

The four places against c7a26f20, with the reading of each:

1. **Section 1, lines 119-120:** "For the standard algorithm, both versions describe the event, a cluster that stops
   receiving points, without proposing a cause." **Matches.**
   - The script prints every passage of either version on a cluster that dies, stops receiving points, collapses or
     is absorbed.
   - For e-means itself, both versions state only the event:
     - Section 3 of both: "a cluster can stop receiving points and remain unused";
     - Appendix H (first version) and J (second): "it sometimes happens";
     - Appendix H.2 of the first: "A cluster that stops receiving points keeps its centroid and is never assigned
       again".
   - Every mechanism in the second version belongs to the balanced variant (B.2, B.6).
   - The two other "collapses" are SGD's divergence at a high learning rate, not a cluster's death.
   - The first version contains no passage on a cap or on absorption.

2. **Section 2.2, lines 351-353:** "For this variant run without its cap on cluster size, the authors note that an
   early batch can send many points to one cluster, which then absorbs its neighbours." **Matches** Appendix B.6 of the
   second version, page 30 (the extracted page ends with its number, 30):
   - B.6 reads: "Capacity cap. Without the cap, an early batch can send many points to the same cluster, which then
     absorbs its neighbors. On the Zipf mixture, the MSE increases by 3.9% and 55 clusters die."
   - A remark on precision, not a mismatch. B.2 (page 24) defines the cap per batch: "a 'capacity cap' keeps at most
     ⌈2c̄/σ⌉ points per cluster in each batch and moves the others to their next choice". Algorithm 2 (page 25), line 7,
     reads "a ← Cap(a, ⌈2c̄/σ⌉)", with c̄ = B/k.
     - The text's "cap on cluster size" is therefore the size of a cluster within a batch, not its running count.
     - A reader could take it for the latter, which the variant's bias controls (the next sentence: "enforces a size
       constraint").
     - "its cap on the points a cluster takes from each batch" would remove the ambiguity. This is for the authors.
   - The script's key "a capacity cap keeps" missed B.2 because the PDF prints "capacity cap" in quotation marks
     (bytes 0x93 and 0x94 in the extracted text). The passage is in the output under (1), stream 47.

3. **Section 6, lines 1896-1897:** "A third, in the 30 W power mode with 8 cores online, ended 0.05 % higher in
   training error and with 81 more starved clusters." **Matches** the three tier 3 runs on the Jetson in
   `replication/`.
   - With 8 CPUs (054332Z): 0.371638160 and 4,754 starved.
   - With 12 CPUs (095821Z and 124911Z): 0.371439356 and 4,673, equal to nine significant digits.
   - The 8-CPU run is higher by 0.05352 % of the 12-CPU value (0.05349 % of its own), and has 81 more starved.
   - The power mode is unchanged from c7a26f20 and was checked on 3 Dec.

4. **Data and code, line 2044:** Lloyd's training error "lower than the laptop's by more than the 0.002 % allowed, at
   most by 0.0045 %". **Matches.**
   - In each of the five tier 3 runs on the Jetson and the A100, it is the only number outside its tolerance: −0.00202,
     −0.00224, −0.00224, −0.00260 and −0.00447 %.
   - In the laptop's runs nothing is outside.

The abstract is 1,915 characters in the checklist's form (limit 1,920), all ASCII.

Outcome: everything matches, so steps 2 and 3 of the prompt followed without a stop, as Davide asked. Step 3
stopped: Faiss release 1.16.1 (4 Dec) contains both cost-based rules (`results/2026-12-05_library_state/`).
