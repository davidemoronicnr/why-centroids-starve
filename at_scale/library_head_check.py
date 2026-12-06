"""Which classes of faiss/contrib/e_means at the pinned head of main run against the installed faiss 1.16.0
(block 1 of the session of 24 Nov 2026; a feasibility check for block 2, not an experiment).

Written on 24 Nov 2026, afternoon, before its only run.

Code under test: third_party/faiss_e_means_6074b69e/e_means (commit 6074b69e98a736f5be370c69043b346370a1b3be of
facebookresearch/faiss, files checked against MANIFEST.sha256 at import), imported as the package `e_means`, next to
the installed faiss 1.16.0 (whose own `faiss.contrib.e_means` is the release).

Data: synthetic, no DEEP rows. 20,000 rows of a Gaussian mixture in d = 96 (64 centres), k = 256, nepochs 2,
batch_law "throughput", seed 7. Nothing measured here is a clustering result; only whether a call runs, the revival
rule the class resolves to (recipe["unused_threshold"]: None = cost-based, a number = mass-based) and how many
centroids it moved (n_splits).

Cases:
  np_default   NumpyEmeans, unused_threshold omitted (cost-based at this commit)
  np_mass      NumpyEmeans, unused_threshold 0.1
  np_off       NumpyEmeans, unused_threshold 0
  t_default    Emeans (torch) on a CUDA float32 tensor, unused_threshold omitted
  t_mass       Emeans (torch) on CUDA, 0.1
  q_default    QuantizedEmeans(quantizer=None) on CUDA float32, unused_threshold omitted (our gpu_driver's class)
  rel_np       the installed release: faiss.contrib.e_means.NumpyEmeans, unused_threshold omitted
  rel_q        the installed release: QuantizedEmeans(quantizer=None) on CUDA, unused_threshold omitted

Predictions (from reading the code at the commit, before the run):
  H1  np_default, np_mass and np_off fail with AttributeError on a faiss function added after 1.16.0
      (accumulate_removal_stats, accumulate_cluster_sums or update_removal_axes).
  H2  t_default runs, resolves to cost-based revival (None) and moves at least one centroid; t_mass runs at 0.1.
  H3  q_default resolves to cost-based revival (None): since pull request 5954 the FP32 input dtype is admitted.
  H4  rel_np and rel_q resolve to 0.1 (release 1.16.0 has no cost-based rule).

Run:  python at_scale/library_head_check.py OUT_JSON      (refuses to overwrite OUT_JSON)
"""
import hashlib
import json
import os
import sys
import time
import traceback

os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import numpy as np                                                            # noqa: E402
import faiss                                                                  # noqa: E402
import torch                                                                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIN = '6074b69e98a736f5be370c69043b346370a1b3be'
COPY = os.path.join(ROOT, 'third_party', 'faiss_e_means_' + PIN[:8])


def check_copy():
    bad = []
    for line in open(os.path.join(COPY, 'MANIFEST.sha256')):
        h, rel = line.split(None, 1)
        rel = rel.strip()
        if hashlib.sha256(open(os.path.join(COPY, rel), 'rb').read()).hexdigest() != h:
            bad.append(rel)
    assert not bad, f"files of the pinned copy changed: {bad}"


def data(seed=7, n=20_000, d=96, c=64):
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((c, d)).astype('float32') * 3
    lab = rng.integers(0, c, n)
    return (centres[lab] + rng.standard_normal((n, d)).astype('float32')).astype('float32')


def run(name, make, x):
    t0 = time.time()
    out = dict(case=name)
    try:
        m = make()
        m.train(x)
        out.update(ok=True, unused_threshold=m.recipe.get('unused_threshold'), n_splits=int(m.n_splits),
                   backend=m.recipe.get('assignment_backend', m.recipe.get('backend')),
                   closing_handover=m.recipe.get('closing_handover'))
    except Exception as e:                                                    # noqa: BLE001
        out.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc(limit=3)[-1500:])
    out['seconds'] = round(time.time() - t0, 2)
    print(json.dumps({k: v for k, v in out.items() if k != 'trace'}), flush=True)
    return out


def main(path):
    assert not os.path.exists(path), f"{path} exists; rule 4"
    check_copy()
    sys.path.insert(0, COPY)
    import e_means as head                                                    # noqa: E402
    assert os.path.dirname(head.__file__) == os.path.join(COPY, 'e_means')
    from faiss.contrib import e_means as rel                                  # noqa: E402
    from faiss.contrib.e_means import QuantizedEmeans as RelQ                 # noqa: E402
    x = data()
    xg = torch.from_numpy(x).cuda()
    d, k, kw = x.shape[1], 256, dict(nepochs=2, batch_law='throughput', seed=7)
    cases = [
        ('np_default', lambda: head.NumpyEmeans(d, k, **kw), x),
        ('np_mass', lambda: head.NumpyEmeans(d, k, unused_threshold=0.1, **kw), x),
        ('np_off', lambda: head.NumpyEmeans(d, k, unused_threshold=0, **kw), x),
        ('t_default', lambda: head.Emeans(d, k, **kw), xg),
        ('t_mass', lambda: head.Emeans(d, k, unused_threshold=0.1, **kw), xg),
        ('q_default', lambda: head.QuantizedEmeans(d, k, quantizer=None, **kw), xg),
        ('rel_np', lambda: rel.NumpyEmeans(d, k, **kw), x),
        ('rel_q', lambda: RelQ(d, k, quantizer=None, **kw), xg),
    ]
    res = [run(*c) for c in cases]
    meta = dict(pin=PIN, faiss=faiss.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                native=dict((f, hasattr(faiss, f)) for f in
                            ('accumulate_cluster_sums', 'accumulate_removal_stats', 'update_removal_axes')),
                date=time.strftime('%Y-%m-%d %H:%M:%S %z'))
    with open(path, 'x') as f:
        json.dump(dict(meta=meta, cases=res), f, indent=1, default=str)
    print(json.dumps(meta))


if __name__ == '__main__':
    main(sys.argv[1])
