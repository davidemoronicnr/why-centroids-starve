# faiss/contrib/e_means at a pinned commit (copied 29 Nov 2026)

- Source: https://github.com/facebookresearch/faiss, branch `main`, commit
  `b14b3d693161c7b1cbc5f2e398c8234b42b04c8b` (2026-11-25T11:59:21-08:00, "Avoid copying strided input during E-means
  closing (#5987)"), the head of `main` when it was fetched on 29 Nov 2026.
- What: every file of `contrib/e_means/` at that commit (Python, README, figures), byte for byte from
  `git show <commit>:<path>`, and the repository's `LICENSE` (MIT). No file is edited. SHA-256 of each file in
  `MANIFEST.sha256` (written right after the copy).
- Against the copy at 6074b69e (`../faiss_e_means_6074b69e/`), three commits touch `contrib/e_means`: #5958
  (assignment precision under ambient autocast), #5975 (a revival candidate moves only if its donor's split gain
  exceeds its removal cost) and #5987 (closing with input of non-unit inner stride). Six files differ: `README.md`,
  `base.py`, `e_means_torch.py`, `sharded_centroids.py`, `torch_backend.py` and `triton_assignment.py`.
- Why: step 3 of the brief of 29 Nov 2026, afternoon (Davide: "head rule yes"): the rule of pull request 5975 on the
  starts of the earlier runs of cost-based revival (`at_scale/cost_revival_head.py`).
- Use: loaded beside the 6074b69e copy as a package of its own name (`at_scale/cost_revival_head.py`, function
  `load_copy`). It imports the installed `faiss` for its native functions.
