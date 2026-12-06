"""The three UCI data sets of S-N (AT_SCALE_PLAN.md, section 4b), prepared as Weiss (2026a, Section 5) describes.

Files, downloaded on 22 Nov 2026 after Davide's decision of the same day; they are in data/uci/, not in git:
  covertype  data/uci/covertype/covertype.zip, from https://archive.ics.uci.edu/static/public/31/covertype.zip
             (covtype.data.gz inside: 581,012 rows, 54 features and the cover type)
  kddcup99   data/uci/kddcup99/kddcup.data_10_percent.gz, the 10 % file (494,021 rows, 41 features and the label).
             UCI's archive (static/public/130) holds only dangling links in its place, and the original host refuses
             it (403), both checked on 22 Nov at 16:22. The file was therefore taken from scikit-learn's mirror
             https://ndownloader.figshare.com/files/5976042. Its SHA-256 equals the one that
             sklearn/datasets/_kddcup99.py (main, read on 22 Nov) publishes for it.
  shuttle    data/uci/shuttle/statlog+shuttle.zip, from https://archive.ics.uci.edu/static/public/148/statlog+shuttle.zip
             (training and test files of Statlog Shuttle: 58,000 rows, 9 features and the class)
The SHA-256 of each file is checked at loading (ARCHIVES).

Preparation, following Weiss (2026a), Section 5, as far as read:
- the label is dropped and exact duplicate rows of the features are removed (first occurrences kept, in file order);
- KDD's three symbolic features protocol_type, service and flag are one-hot encoded, with categories in sorted order;
  its binary features land, logged_in, is_host_login and is_guest_login stay numerical;
- every feature is standardised to zero mean and unit variance over the deduplicated rows, and constant features
  are dropped.
20,000 rows are held out by the permutation RandomState(1234) of the deduplicated rows. The second half of them
(10,000) is the test set, as the e-means paper splits its evaluation rows. The rest is the training set, in file
order.

Run:  python at_scale/uci_data.py      # prints the shapes and fingerprints of the three prepared sets
"""
import gzip
import hashlib
import io
import os
import subprocess
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'data', 'uci')
ARCHIVES = dict(
    covertype=('covertype/covertype.zip', '89a975c2457cd48e824238ae43c5a3cb762e42c4b4078d9b44a4514055105f6d'),
    kddcup99=('kddcup99/kddcup.data_10_percent.gz', '8045aca0d84e70e622d1148d7df782496f6333bf6eb979a1b0837c42a9fd9561'),
    shuttle=('shuttle/statlog+shuttle.zip', 'a03e1f23755093eff5b8d9656f944ae3240a376065cf4360d090f5fe0aff9bef'),
)
HOLD, N_TEST, SPLIT_SEED = 20_000, 10_000, 1234
KDD_SYMBOLIC = (1, 2, 3)                      # protocol_type, service, flag (0-based columns of the 41 features)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def _archive(name):
    rel, expected = ARCHIVES[name]
    path = os.path.join(DATA, rel)
    got = sha256_file(path)
    assert expected is None or got == expected, f"{path}: SHA-256 {got} is not the recorded {expected}"
    return path, got


def _dedup(rows):
    """Indices of the first occurrence of every distinct row, in file order."""
    _, first = np.unique(rows, axis=0, return_index=True)
    return np.sort(first)


def _raw_covertype(path):
    z = zipfile.ZipFile(path)
    name = next(n for n in z.namelist() if n.endswith('covtype.data.gz'))
    a = np.loadtxt(io.StringIO(gzip.decompress(z.read(name)).decode('ascii')), delimiter=',', dtype=np.float64)
    assert a.shape == (581_012, 55), a.shape
    return a[:, :54]


def _read_member(z, name):
    raw = z.read(name)
    if name.endswith('.Z'):                     # Unix compress: gzip decodes it
        raw = subprocess.run(['gzip', '-dc'], input=raw, capture_output=True, check=True).stdout
    return raw.decode('ascii')


def _raw_shuttle(path):
    z = zipfile.ZipFile(path)
    names = sorted(n for n in z.namelist() if os.path.basename(n).startswith('shuttle.') and
                   os.path.basename(n).split('.')[1] in ('trn', 'tst'))
    parts = [np.loadtxt(io.StringIO(_read_member(z, n)), dtype=np.float64) for n in names]
    a = np.concatenate(parts)
    assert a.shape == (58_000, 10), (names, a.shape)
    return a[:, :9]


def _raw_kdd(path):
    """The deduplicated rows with the symbolic features one-hot encoded, and the number of rows of the file."""
    lines = [l for l in gzip.decompress(open(path, 'rb').read()).decode('ascii').splitlines() if l]
    assert len(lines) == 494_021, len(lines)
    seen, keep = set(), []
    for l in lines:                                  # the 41 features are the line without its label
        key = l.rsplit(',', 1)[0]
        if key not in seen:
            seen.add(key)
            keep.append(key)
    num, sym = [], [[] for _ in KDD_SYMBOLIC]
    for key in keep:
        f = key.split(',')
        assert len(f) == 41
        num.append([float(v) for j, v in enumerate(f) if j not in KDD_SYMBOLIC])
        for s, j in enumerate(KDD_SYMBOLIC):
            sym[s].append(f[j])
    cols = [np.array(num, dtype=np.float64)]
    for vals in sym:
        v = np.array(vals)
        cols.append((v[:, None] == np.array(sorted(set(vals)))[None, :]).astype(np.float64))
    return np.concatenate(cols, axis=1), len(lines)


def load(name):
    """dict(train, test, info) for one data set: float32 arrays and how they were made."""
    path, sha = _archive(name)
    if name == 'kddcup99':
        a, n_raw = _raw_kdd(path)                   # deduplicated on the 41 raw features
    else:
        raw = _raw_covertype(path) if name == 'covertype' else _raw_shuttle(path)
        n_raw = len(raw)
        a = raw[_dedup(raw)]
    mu, sd = a.mean(0), a.std(0)
    live = sd > 0
    z = ((a[:, live] - mu[live]) / sd[live]).astype(np.float32)
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(z))
    test = z[perm[HOLD - N_TEST:HOLD]]
    train = z[np.sort(perm[HOLD:])]
    info = dict(archive=os.path.relpath(path, os.path.join(HERE, '..')), archive_sha256=sha, n_raw=int(n_raw),
                n_unique=int(len(z)), d_before_drop=int(a.shape[1]), dropped_constant=int((~live).sum()), d=int(z.shape[1]),
                n_train=int(len(train)), n_test=int(len(test)), train_sha256=sha256_array(train),
                test_sha256=sha256_array(test))
    return dict(train=np.ascontiguousarray(train), test=np.ascontiguousarray(test), info=info)


if __name__ == '__main__':
    for nm in ARCHIVES:
        r = load(nm)
        print(nm, r['info'])
