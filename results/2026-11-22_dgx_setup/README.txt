Set-up of the DGX for the draft of section 4d of AT_SCALE_PLAN.md, 22 Nov 2026, 23:17-23:26, from the laptop over ssh.
No GPU was used. Davide's go-ahead of that night: data downloaded directly on the DGX.

- Code: a git bundle of the branch at-scale cloned into ~/emeans_fm_tda on the DGX (commit 96ef6ff, then a32722b with the
  draft scripts).
- Environment: python3 -m venv .venv, pip 26.3, pip install -r requirements.lock.txt (23:18-23:21, env.log).
  pip_freeze.txt is identical to the laptop's lock (checks_cpu.txt).
- Data (data.log): the first 16,100,784 rows of base.1B.fbin from huggingface.co/datasets/suchun/deep1b-mirror,
  curl --range 0-6182701063 (6,182,701,064 bytes, 23:18-23:20), SHA-256
  32e9626a8b74a8acb06734b22a17a69099813881d4d3b74b7778fcf94c4e5f5f. The auxiliary test rows were cut from it (bytes
  387,840,008-426,240,007); their SHA-256 equals the laptop's.
- Checks, CPU only:
  - checks_cpu.txt: the paper's fingerprints match; the imports work (torch 2.15.0+cu132, triton 3.9.0, faiss 1.16.0);
    eight GPUs seen through NVML, without creating a CUDA context.
  - checks_load_large.txt: deep_data.load_large for n = 3,997,696 and 15,990,784 gives the planned rows.
- recipes.txt: the law's B and alpha0 for the four sizes, computed on the laptop's CPU with the library's
  _resolve_recipe. B = 4 k at every size; alpha0 falls from 0.3609 to 0.3500; the window per centroid rises from
  18.2 to 18.9 rows.

The DGX copies of these files were deleted after a SHA-256 check of the copies here (at_scale/dgx_pull.sh).
Not yet checked: anything on a GPU, including the CUDA 13.2 runtime of these wheels on the CUDA 13.0 driver. That is
step D0.
