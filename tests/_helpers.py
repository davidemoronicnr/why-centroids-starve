"""Helpers shared by the tests (29 Nov 2026). Paths are relative to this file; nothing is written anywhere."""
import ast
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
for sub in ('at_scale', 'probes'):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)


class Skip(Exception):
    """Raised by a test that cannot run on this machine; the message says why."""


def load_functions(path, names, namespace):
    """Execute only the top-level functions `names` of the file `path` in `namespace` and return them.

    Used to test the exact code of at_scale/gpu_driver.py without importing the module, whose imports need the
    library's GPU stack."""
    tree = ast.parse(pathlib.Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names), f"missing functions in {path}"
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return [namespace[n] for n in names]


def need(module):
    try:
        return __import__(module)
    except ImportError as e:
        raise Skip(f"needs the Python package {module!r} ({e})")
