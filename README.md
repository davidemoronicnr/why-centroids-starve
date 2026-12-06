# Why centroids starve: code, stored outputs and a verification kit

This repository, <https://github.com/davidemoronicnr/why-centroids-starve>, accompanies the preprint *Why centroids
starve: the averaging bias behind dead-cluster revival in moving-average k-means* (arXiv identifier to be added). It
holds the scripts of every experiment, the predictions registered before each run, the stored outputs behind every
number of the paper, and a kit that checks those numbers on another machine.

## What the paper claims

In its abstract's words:
- Mini-batch k-means with exponential averaging can leave centroids with few assigned points even on fixed data:
  under independent sampling, a centroid averaged from m points inflates expected squared distances by tr(Σ)/m, and
  with forgetting the effective sample size scales approximately with occupancy, so poorly averaged centroids can lose
  further assignments when memory is short relative to effective dimension.
- Without revival, 13.6, 28.7 and 36.5 % of 16,384 centroids end starved on SIFT1M, DEEP1M and SPACEV-1M; Hartigan's
  factor m/(m+1), using the effective sample size, leaves none starved and ends 0.3-0.4 % lower in training and
  0.1-0.2 % lower on held-out data than e-means with its published mass-based revival.
- A delete-insert certificate bounds the loss barriers between codebooks: on DEEP1M the final codebooks of seven
  methods connect to codebooks 0.06-3.2 % lower along paths rising at most 1.6 × 10⁻⁴ of their loss.

## How to verify

`python verify.py --label NAME` runs, as far as the machine allows, four tiers: the numbers of every table and of the
abstract recomputed from the stored outputs (any OS, no third-party package), the tests of the formulas and lemmas, the
central claims recomputed on a CPU by an independent implementation, and a GPU rerun. Instructions, times and what a
PASS means: `VERIFY.md`. Where each part of the code is and what protects it: `REVIEW_GUIDE.md`. Reports of reruns are
in `replication/`: the laptop (Linux under WSL 2, and native Windows), a co-author's laptop (native Windows 11),
an NVIDIA Jetson AGX Orin (ARM64) and an NVIDIA A100.

## Where each number comes from

- `SOURCES.md`: each number of the paper, with the stored output it comes from. It is the version of the draft of
  29 Nov 2026; section and table numbers are those of that draft.
- `PREDICTIONS.md`: every registered prediction with its outcome, failed ones included, and the findings section
  that reports it.
- `FINDINGS_*.md`: the findings of each step, written as the work went, with the status of each statement (derived,
  measured, conjecture). `EXPLAINING_EMEANS.md` is the account they built; `AT_SCALE_PLAN.md` the plan with its
  predictions and kill criteria.
- `results/<date>_<name>/`: the stored outputs (`runs.jsonl`, `analysis.txt`, `meta.json`). Each script in
  `at_scale/` holds its settings and registered predictions in its docstring; `probes/` holds toy-scale probes (not
  evidence about real embeddings).

## Data

Not included; each is downloaded by the commands in the scripts, which check SHA-256 values or the fingerprints
published with e-means:
- DEEP1M: the first 10⁶ rows of Deep1B (Babenko and Lempitsky), from the mirror the e-means authors name
  (`huggingface.co/datasets/suchun/deep1b-mirror`); `at_scale/deep_data.py`.
- SPACEV-1M: the first 1.11 × 10⁶ rows of Microsoft SPACEV1B (`huggingface.co/datasets/jkhe/spacev1b`);
  `at_scale/second_data.py`.
- SIFT1M: the texmex corpus of INRIA (`ftp.irisa.fr/local/texmex/corpus/sift.tar.gz`); `at_scale/second_data.py`.
- Covertype, KDD Cup 99 (10 %) and Shuttle: the UCI Machine Learning Repository; `at_scale/uci_data.py`.

Their terms are those of their providers; check them before reuse.

## Environment

Python 3.12, PyTorch 2.15 (CUDA 13.2), faiss-cpu 1.16.0: `requirements.txt` (direct) and `requirements.lock.txt`
(complete). Tiers 0-2 of the kit need only `requirements-verify.txt`. Both files pin versions for Python 3.12 on
x86-64; `VERIFY.md` gives the line for other machines. `reproduce_central.sh` (tier 3) downloads the data with
`curl`. The GPU runs used an NVIDIA RTX 3050 Ti Laptop
GPU (4 GB) and an A100; which machine ran which step is in each `meta.json`.

`third_party/faiss_e_means_6074b69e/` and `third_party/faiss_e_means_b14b3d69/` are `faiss/contrib/e_means` at two
commits of Faiss's main branch, copied unchanged with Faiss's MIT licence: the cost-based revival runs use the first,
and `at_scale/cost_revival_head.py` reruns them with the second (the rule of pull request 5975).

## Use of generative AI

From the paper: "Generative AI tools were used under the authors' direction. Claude Code (Anthropic) assisted with
scripting, execution and analysis of the experiments, and Claude (Anthropic) with drafting the manuscript from
stored outputs. Codex (OpenAI) assisted with checking sources and revising the manuscript, including its LaTeX source.
The authors retain full responsibility for the scientific content and the final manuscript."

## Notes

- The commit hashes in `meta.json` files and in the findings belong to the private history in which the work was
  done, as do those of this repository before its public release (such as 9557b3d); they cannot be resolved here.
- Host names and local paths in the stored metadata were replaced by `laptop`, `dgx` and `.` when this repository was
  exported (`RELEASE_MANIFEST` of the private repository, section 3); nothing else in the stored outputs was changed.
- The notes and work orders written for the AI assistant are not part of this repository; the passages that named
  them in documents, comments and docstrings were reworded when it was exported. No code, number or output changed.

## How to cite

The preprint: arXiv identifier to be added. This repository:
<https://github.com/davidemoronicnr/why-centroids-starve>. Citation metadata: `CITATION.cff`.

## Licence

Code: MIT (`LICENSE`). Documents and stored outputs: CC BY 4.0 (`LICENSE-docs`). Third-party code keeps its own
licence (`third_party/*/LICENSE`).
