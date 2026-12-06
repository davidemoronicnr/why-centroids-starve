"""DEEP* as the e-means paper uses it (arXiv:2611.09501), checked against the paper's own arrays.

Source of the protocol: benchs/e_means/paper_data.py and README.md of the faiss repository (main,
commit c11a75cb6c75 of 20 Nov 2026), data set "deep1b-1M":

  train   the first 1,000,000 rows of the Deep1B base file (96 float32 per row, unit norm)
  eval    the 10,000 rows that follow them in the same file, cut in two by the permutation
          RandomState(1234): first half validation (the paper fits its laws on it), second half test
  test    5,000 rows; every test error of the paper on DEEP* 1M is measured on these

The file: data/deep1b/base.1B.fbin holds an 8-byte header and the first 1,010,000 rows only
(387,840,008 bytes), fetched from the mirror the authors name, with

  curl --fail --location --range 0-387840007 --output data/deep1b/base.1B.fbin \
       https://huggingface.co/datasets/suchun/deep1b-mirror/resolve/main/base.1B.fbin

A reduced configuration trains on a prefix of the training rows (n < 10^6) and keeps the same test
rows. check() compares the file with the SHA-256 fingerprints the authors publish
(benchs/e_means/paper_splits/fingerprints.json): both evaluation halves byte for byte, and 1,000
evenly spaced training rows.

Run:  python at_scale/deep_data.py     # prints the check
"""
import hashlib
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, '..', 'data', 'deep1b', 'base.1B.fbin')
N_TRAIN, N_EVAL, D = 1_000_000, 10_000, 96

# benchs/e_means/paper_splits/fingerprints.json, entry "deep1b-1M"
FINGERPRINTS = dict(
    val='ca94deceddb13e16d6cfb81365e2e18c319bf704b1d0ea9a28e5067bba03c458',
    test='05d685ccf5e413a0559348b3586ec82a72da637d50b7d2b9a521e70c6cd29b6f',
    train_rows='7b74aeede93a64c6a2e598f021fbaa42061a7e09e9f3f75f1c1254fbb4419368',
)


def _sha256(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def _matrix(path=PATH):
    n_file, d = (int(v) for v in np.fromfile(path, dtype=np.int32, count=2))
    rows = min(n_file, (os.path.getsize(path) - 8) // (d * 4))
    assert d == D and rows >= N_TRAIN + N_EVAL, f"{path}: {rows} rows of dimension {d}"
    return np.memmap(path, dtype=np.float32, mode='r', offset=8, shape=(rows, d))


def halves(mat):
    """The paper's validation and test halves of the 10,000 evaluation rows."""
    ev = np.array(mat[N_TRAIN:N_TRAIN + N_EVAL], dtype=np.float32)
    perm = np.random.RandomState(1234).permutation(N_EVAL)
    return ev[perm[:N_EVAL // 2]], ev[perm[N_EVAL // 2:]]


def check(path=PATH):
    """Dictionary of the three comparisons with the paper's fingerprints (True = identical)."""
    mat = _matrix(path)
    val, test = halves(mat)
    sample = np.linspace(0, N_TRAIN - 1, 1000).astype(np.int64)
    got = dict(val=_sha256(val), test=_sha256(test), train_rows=_sha256(np.array(mat[sample], dtype=np.float32)))
    return {name: got[name] == FINGERPRINTS[name] for name in FINGERPRINTS}


def load(n=N_TRAIN, path=PATH, verify=True):
    """(train, test): the first n training rows (n <= 10^6) as a float32 array in memory, and the
    paper's 5,000 test rows. With verify, stops if the file is not the paper's."""
    assert 1 <= n <= N_TRAIN
    if verify:
        res = check(path)
        assert all(res.values()), f"{path} differs from the paper's arrays: {res}"
    mat = _matrix(path)
    return np.ascontiguousarray(mat[:n], dtype=np.float32), halves(mat)[1]


# Auxiliary test set (22 Nov 2026, Davide's decision): rows 1,010,000-1,109,999 of the same Deep1B file, disjoint from
# the training rows and from the paper's evaluation rows; fetched with
#   curl --range 387840008-426240007 .../suchun/deep1b-mirror/resolve/main/base.1B.fbin
# and stored without header as 100,000 x 96 float32 (38,400,000 bytes).
AUX_PATH = os.path.join(HERE, '..', 'data', 'deep1b', 'base.1B.rows_1010000_1109999.f32')
AUX_SHA256 = '2a3b1c38a9cfb9c2beede4eef8df3be8a9a81c3044a72a48bcfcfa4075e08b73'


def load_aux(path=AUX_PATH, verify=True):
    """The auxiliary test set of 100,000 rows (float32 array), checked against its SHA-256."""
    raw = open(path, 'rb').read()
    if verify:
        assert hashlib.sha256(raw).hexdigest() == AUX_SHA256, f"{path} is not the auxiliary file recorded on 22 Nov"
    return np.frombuffer(raw, dtype=np.float32).reshape(100_000, D).copy()


# Training rows beyond the paper's 10^6 (added 22 Nov 2026, night, for the DGX draft, AT_SCALE_PLAN.md section 4d):
# rows EXTRA_START onwards of the same file, after the paper's evaluation rows and the auxiliary test rows, so that
# no test row is ever trained on. They need a longer prefix of base.1B.fbin than the laptop's (the DGX holds the first
# 16,100,784 rows, enough for n = 15,990,784). load() and every earlier caller are unchanged.
EXTRA_START = N_TRAIN + N_EVAL + 100_000      # 1,110,000


def load_large(n, path=PATH, verify=True):
    """(train, test) for any n: the paper's first min(n, 10^6) training rows, then rows EXTRA_START onwards up to n
    rows in all, as one float32 array; and the paper's 5,000 test rows. With verify, stops if the file is not the
    paper's."""
    if n <= N_TRAIN:
        return load(n, path, verify)
    mat = _matrix(path)
    need = EXTRA_START + (n - N_TRAIN)
    assert mat.shape[0] >= need, f"{path} holds {mat.shape[0]:,} rows; {need:,} are needed for n = {n:,}"
    if verify:
        res = check(path)
        assert all(res.values()), f"{path} differs from the paper's arrays: {res}"
    train = np.empty((n, D), dtype=np.float32)
    train[:N_TRAIN] = mat[:N_TRAIN]
    train[N_TRAIN:] = mat[EXTRA_START:need]
    return train, halves(mat)[1]


if __name__ == '__main__':
    print('DEEP* 1M against the fingerprints of the paper (True = identical):', check())
    x, te = load(250_000)
    print(f'train prefix {x.shape}, test {te.shape}; mean squared norm of the first 250,000 rows: '
          f'{float((x.astype(np.float64) ** 2).sum(1).mean()):.6f}')
    aux = load_aux()
    print(f'auxiliary test set {aux.shape}, SHA-256 checked; mean squared norm {float((aux.astype(np.float64) ** 2).sum(1).mean()):.6f}')
