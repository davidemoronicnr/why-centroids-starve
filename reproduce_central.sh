#!/bin/bash
# Independent check of the central comparison of "Why centroids starve": seed 1 of Lloyd (25 iterations), e-means'
# update without revival (L_norev) and the weighted rule without revival (H_norev), on DEEP1M with k = 16,384, T = 3,
# compared with the stored runs. Written on 24 Nov 2026. Details, references and tolerances: the docstring of
# at_scale/reproduce_central.py. Where each piece of code is: REVIEW_GUIDE.md.
#
# Needs: Linux, an NVIDIA GPU with at least 4 GB (the laptop used here has 4 GB), Python 3.12, about 1 GB of disk for
# the data, and network access and curl for the first run. About 5 minutes of GPU time. On other machines (another
# Python, ARM64) build the environment by hand and pass it with PYTHON=: see VERIFY.md.
#
#   ./reproduce_central.sh               # sets up .venv and data/ if missing, then runs
#   PYTHON=/path/to/python ./reproduce_central.sh    # use an existing environment instead of .venv
#
# Exit status 0 when the four central claims hold (C1-C4), 1 otherwise; 3 when curl is needed and missing, and another
# code when a step before the runs fails. The report says separately whether every number is within the tolerance of
# the stored laptop run.
set -euo pipefail
cd "$(dirname "$0")"

# curl downloads the data (checked since 3 Dec 2026: without it the script stopped with exit 127 and no message)
if { [ ! -f data/deep1b/base.1B.fbin ] || [ ! -f data/deep1b/base.1B.rows_1010000_1109999.f32 ]; } \
   && ! command -v curl >/dev/null 2>&1; then
  echo "reproduce_central.sh: curl is needed to download the data into data/deep1b/; install it (see VERIFY.md)" >&2
  exit 3
fi

PY=${PYTHON:-.venv/bin/python}
if [ ! -x "$PY" ]; then
  echo "== creating .venv from requirements.lock.txt"
  python3 -m venv .venv 2>/dev/null || { python3 -m venv --without-pip .venv && python3 -m pip --python .venv/bin/python install pip; }
  .venv/bin/python -m pip install -r requirements.lock.txt
  PY=.venv/bin/python
fi

echo "== environment"
"$PY" - <<'EOF'
import sys, faiss, torch, numpy
print("python", sys.version.split()[0], "| faiss", faiss.__version__, "| torch", torch.__version__, "| numpy", numpy.__version__)
assert faiss.__version__ == "1.16.0", "the runs used faiss 1.16.0 (PyPI wheel faiss-cpu); later releases change e-means' defaults"
assert torch.cuda.is_available(), "a CUDA GPU is needed"
print("GPU", torch.cuda.get_device_name(0))
EOF

echo "== data"
mkdir -p data/deep1b
if [ ! -f data/deep1b/base.1B.fbin ]; then
  # the first 1,010,000 rows of Deep1B (training rows and the paper's evaluation rows), 388 MB
  curl --fail --location --range 0-387840007 --output data/deep1b/base.1B.fbin \
    https://huggingface.co/datasets/suchun/deep1b-mirror/resolve/main/base.1B.fbin
fi
if [ ! -f data/deep1b/base.1B.rows_1010000_1109999.f32 ]; then
  # the 100,000 auxiliary held-out rows 1,010,000-1,109,999, stored without header, 38 MB
  curl --fail --location --range 387840008-426240007 --output data/deep1b/base.1B.rows_1010000_1109999.f32 \
    https://huggingface.co/datasets/suchun/deep1b-mirror/resolve/main/base.1B.fbin
fi
"$PY" at_scale/deep_data.py

echo "== runs (about 5 minutes)"
"$PY" at_scale/reproduce_central.py "$@"
