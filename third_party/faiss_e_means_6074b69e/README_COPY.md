# faiss/contrib/e_means at a pinned commit (copied 24 Nov 2026)

- Source: https://github.com/facebookresearch/faiss, branch `main`, commit
  `6074b69e98a736f5be370c69043b346370a1b3be` (2026-11-24T07:11:43-08:00, "Complete encoded and
  centroid-sharded cost-based revival (#5954)"), the head of `main` when it was fetched on 24 Nov 2026.
- What: every file of `contrib/e_means/` at that commit (Python, README, figures), byte for byte from
  `git show <commit>:<path>`, and the repository's `LICENSE` (MIT). No file is edited. SHA-256 of each file in
  `MANIFEST.sha256` (written right after the copy).
- Why: block 2 of the session of 24 Nov 2026 (cost-based revival, Faiss pull request 5915), approved by Davide on
  24 Nov ("Copying the Python files of faiss/contrib/e_means at a pinned commit of the main branch into
  third_party/ (no rebuild of Faiss)").
- Use: add this folder to `sys.path` and `import e_means` (a package of its own name, distinct from the
  installed `faiss.contrib.e_means` of release 1.16.0). It imports the installed `faiss` for its native functions.
  `NumpyEmeans` at this commit needs three native functions that faiss 1.16.0 lacks
  (`results/2026-11-24_library_state/`).
- Not for a public repository without its licence; see `RELEASE_MANIFEST.md`.
