"""Write environment.txt into every folder of results/ that has none (22 Nov 2026; AT_SCALE_PLAN.md, S0, entry of 22 Nov).

It records faiss.__version__ and how faiss was installed (and the commit, had it been built from source), with the
versions of the other packages. The environment in .venv/ was installed on 21 Nov 2026 between 15:40 and 16:45; on
22 Nov at 16:06 numba 0.68.1 and llvmlite 0.50.0 were added for PISCES, and nothing else has changed
(requirements.lock.txt); every run that used faiss used the version printed here. Runs
made before faiss and PyTorch were installed (the first checks of results/2026-11-21_setup_checks/) did not use them.
Existing environment.txt files are never overwritten.

Run:  python at_scale/write_environment.py
"""
import datetime
import glob
import json
import os
import platform
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def faiss_install():
    import faiss
    site = os.path.dirname(os.path.dirname(faiss.__file__))
    dist = sorted(glob.glob(os.path.join(site, 'faiss_cpu-*.dist-info')))
    if not dist:
        return faiss.__version__, 'dist-info not found'
    durl = os.path.join(dist[-1], 'direct_url.json')
    if os.path.exists(durl):
        info = json.load(open(durl))
        commit = info.get('vcs_info', {}).get('commit_id')
        return faiss.__version__, f"installed from {info.get('url')}" + (f", commit {commit}" if commit else '')
    installer = open(os.path.join(dist[-1], 'INSTALLER')).read().strip() if os.path.exists(os.path.join(dist[-1], 'INSTALLER')) else '?'
    return faiss.__version__, f"wheel from the package index (PyPI), installed by {installer}; not built from source"


def main():
    import numpy
    fv, how = faiss_install()
    try:
        import torch
        tv = f"torch {torch.__version__} (CUDA {torch.version.cuda})"
        import triton
        tv += f", triton {triton.__version__}"
    except Exception as e:                                                    # noqa: BLE001
        tv = f"torch not importable ({type(e).__name__})"
    text = (f"faiss.__version__ = {fv}; {how}\n"
            f"python {platform.python_version()}, numpy {numpy.__version__}, {tv}\n"
            f"Environment of .venv/ installed on 21 Nov 2026; numba 0.68.1 and llvmlite 0.50.0 added on 22 Nov at 16:06, "
            f"nothing else changed (requirements.lock.txt). Runs in this "
            f"folder that used faiss used this version; see meta.json, where present, for what each run used.\n"
            f"Written by at_scale/write_environment.py on {datetime.datetime.now().isoformat(timespec='seconds')}.\n")
    for folder in sorted(glob.glob(os.path.join(ROOT, 'results', '*'))):
        if not os.path.isdir(folder):
            continue
        path = os.path.join(folder, 'environment.txt')
        if os.path.exists(path):
            print(f"kept   {os.path.relpath(path, ROOT)}")
            continue
        with open(path, 'x') as f:
            f.write(text)
        print(f"wrote  {os.path.relpath(path, ROOT)}")


if __name__ == '__main__':
    sys.exit(main())
