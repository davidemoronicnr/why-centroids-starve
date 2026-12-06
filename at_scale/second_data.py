"""The two further data sets of block 3 of the session of 24 Nov 2026: SPACEV-1M and SIFT1M.

Fixed on 24 Nov 2026, about 17:00, right after the downloads and before any run on them.

SPACEV-1M, a data set of the e-means paper (arXiv:2611.09501, Table 3, 1M row; "spacev-1M" in
benchs/e_means/paper_data.py of faiss at release 1.16.0). Microsoft SPACEV1B: web-search embeddings, 100 int8 values
per row. The authors read it from the parts of huggingface.co/datasets/jkhe/spacev1b (vectors.bin/vectors_<i>.bin,
i from 1, concatenated: an 8-byte header (rows, dimension), then the rows). Only the first part's first
8 + 1,110,000 x 100 bytes were fetched:

  curl --fail --location --range 0-111000007 --output data/spacev/base.1.4B.prefix.i8bin \
       https://huggingface.co/datasets/jkhe/spacev1b/resolve/main/vectors.bin/vectors_1.bin

  file SHA-256 b610aea56230dac9fcce1379d6f090e7ca75471cab61caa7fe95ef0c6e74a6aa (111,000,008 bytes)
  train     rows 0-999,999: the paper's training rows. The authors' fingerprint of 1,000 evenly spaced rows
            (paper_splits/fingerprints.json, "spacev-1M", train_rows_sha256) matches.
  held-out  rows 1,010,000-1,109,999 (100,000 rows), disjoint from the training rows. They are not the paper's
            held-out rows, which sit near the end of the 1.4B file; this choice mirrors DEEP's auxiliary rows.
  scaling   none: the int8 values as float32, as the paper uses spacev-1M.
  measured on the file (24 Nov): values -47 to 43; 999,754 distinct training rows; 83 held-out rows equal a
            training row.

SIFT1M, the optional second set (approved by Davide in the brief of 24 Nov). The texmex corpus of INRIA:

  curl --fail -o data/sift1m/sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
  tar xzf data/sift1m/sift.tar.gz sift/sift_base.fvecs sift/sift_learn.fvecs   (in data/sift1m/)

  archive SHA-256 92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a (168,280,445 bytes)
  train     sift_base.fvecs, 1,000,000 rows of 128 (SHA-256 21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816)
  held-out  sift_learn.fvecs, 100,000 rows (SHA-256 331bc82b6a0e89465776a3ba0c2113e0bd0cceaa014ec3ed639bc8b981af72ea)
  scaling   none: integer values 0-218 as float32.
  measured on the files (24 Nov): 985,462 distinct base rows; no learn row equals a base row.

This SIFT1M is not the e-means paper's SIFT, which is the BigANN base file at 10M rows and more.

Run:  python at_scale/second_data.py      # checks both sets and prints their shapes
"""
import hashlib
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data')

SETS = {
    'spacev': dict(
        file=os.path.join(DATA, 'spacev', 'base.1.4B.prefix.i8bin'),
        sha256='b610aea56230dac9fcce1379d6f090e7ca75471cab61caa7fe95ef0c6e74a6aa',
        train_rows_sha256='07c827691fb18f648271d20258f7e65df5bd09ffbfb5956523e7c543ab2cbd8a',
        d=100, n_train=1_000_000, held=(1_010_000, 1_110_000)),
    'sift1m': dict(
        base=os.path.join(DATA, 'sift1m', 'sift', 'sift_base.fvecs'),
        learn=os.path.join(DATA, 'sift1m', 'sift', 'sift_learn.fvecs'),
        base_sha256='21f66e2975057b5728ba56de1c825bac4f4d89d596609ae985741c6242631816',
        learn_sha256='331bc82b6a0e89465776a3ba0c2113e0bd0cceaa014ec3ed639bc8b981af72ea',
        d=128, n_train=1_000_000, n_held=100_000),
}


def _file_sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def _fvecs(path):
    a = np.fromfile(path, dtype=np.int32)
    d = int(a[0])
    a = a.reshape(-1, d + 1)
    assert (a[:, 0] == d).all(), path
    return np.ascontiguousarray(a[:, 1:].view(np.float32))


def check(name):
    """Dictionary of the checks of one set (True = as recorded in the docstring)."""
    s = SETS[name]
    if name == 'spacev':
        out = dict(file=_file_sha256(s['file']) == s['sha256'])
        m = np.memmap(s['file'], dtype=np.int8, mode='r', offset=8, shape=(s['held'][1], s['d']))
        idx = np.linspace(0, s['n_train'] - 1, 1000).astype(np.int64)
        got = hashlib.sha256(np.ascontiguousarray(np.array(m[idx], dtype=np.float32)).tobytes()).hexdigest()
        out['paper_train_rows'] = got == s['train_rows_sha256']
        return out
    return dict(base=_file_sha256(s['base']) == s['base_sha256'], learn=_file_sha256(s['learn']) == s['learn_sha256'])


def load(name, n=None, verify=True):
    """(training rows, held-out rows) as float32 arrays; n < n_train takes a prefix of the training rows."""
    s = SETS[name]
    if verify:
        c = check(name)
        assert all(c.values()), (name, c)
    n = s['n_train'] if n is None else n
    assert 0 < n <= s['n_train']
    if name == 'spacev':
        m = np.memmap(s['file'], dtype=np.int8, mode='r', offset=8, shape=(s['held'][1], s['d']))
        x = np.array(m[:n], dtype=np.float32)
        h = np.array(m[s['held'][0]:s['held'][1]], dtype=np.float32)
    else:
        x = _fvecs(s['base'])[:n].copy()
        h = _fvecs(s['learn'])
        assert h.shape == (s['n_held'], s['d'])
    assert x.shape == (n, s['d']) and np.isfinite(x).all() and np.isfinite(h).all()
    return x, h


if __name__ == '__main__':
    for nm in SETS:
        c = check(nm)
        x, h = load(nm, verify=False)
        print(nm, c, x.shape, h.shape, float(x.min()), float(x.max()))
