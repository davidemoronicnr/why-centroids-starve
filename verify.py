#!/usr/bin/env python3
"""verify.py: check that the numbers of "Why centroids starve" come out again on this machine (29 Nov 2026).

    python verify.py --label NAME [--tier 0|1|2|3|all] [--download] [--tier3-all-seeds] [--tier3-sets]

It detects what the machine can do, runs the tiers that are possible, says which it skipped and why, and writes
replication/<NAME>_<UTC date>/report.txt and report.json. The report holds no user name, host name or absolute path:
the label replaces them. See VERIFY.md.

  tier 0  the numbers: every table of the paper, and the numbers of the abstract, recomputed from the stored outputs
          in results/ and compared with a snapshot of the paper's LaTeX source; the two companion scripts rerun.
          Any OS, Python >= 3.10, no third-party package, no data, no GPU; under 2 minutes.
  tier 1  the tests in tests/ and probes/test_theory.py (NumPy, SciPy; PyTorch for the Kish test; the GPU test is
          skipped without an NVIDIA GPU); about 5 minutes. The probe's output is compared with the stored one by
          content (verify/probe_compare.py): every character except the time and five rounding-level residuals, which
          are checked against bounds. The output is kept in the report folder, and a difference is listed in the report.
  tier 2  the central claims C1-C4 on the CPU with the independent NumPy implementation at_scale/emeans_np.py, at the
          reduced configuration (250,000 rows, k = 4,096); needs the DEEP1M file (388 MB; --download fetches it);
          about 5 minutes on 4 cores.
  tier 3  the GPU rerun: reproduce_central.sh as it is (seed 1, three arms, about 5 minutes). Linux or WSL 2 with an
          NVIDIA GPU of 4 GB and the environment of requirements.lock.txt (curl downloads the data). Options, off by
          default: --tier3-all-seeds (seeds 1-5 on DEEP1M), --tier3-sets (the three arms on SPACEV-1M and SIFT1M; 280 MB
          more data). PASS means that the script exits with 0, that is, that the four central claims C1-C4 hold. The
          report also copies the numbers and says whether each is within the laptop's tolerance. That tolerance was
          measured between two x86-64 machines; a number outside it is reported, and is not a failure of the claims.

Revised on 3 Dec 2026 after the run on a Jetson AGX Orin:
- tier 1 compares the probe's output by content;
- tier 1 keeps the output and lists the differences;
- a failing tier 3 shows the end of its error output;
- the report carries tier 3's numbers.
Revised on 3 Dec 2026, 13:20 CET: report.json is scrubbed before it is
serialised and again after, with the forms a Windows path takes there (_secrets; tested by tests/test_report_scrub.py).
"""
import argparse
import contextlib
import datetime
import getpass
import hashlib
import importlib
import io
import json
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS = ROOT / 'results'


# ------------------------------------------------------------------------------------------------ privacy of the report
def _secrets(root=None, home=None, user=None, host=None, windows=None):
    """The strings the report must not hold, each as a pattern with its replacement; the longest first.

    3 Dec 2026, 13:20 CET (FINDINGS_jetson_2026-12-03.md, section 7): each string is also searched in the forms it takes
    in report.json, as json.dumps writes it (backslashes doubled, non-ASCII characters escaped), and with forward
    slashes (a Windows path printed by as_posix). On Windows the search ignores case, as Windows paths do."""
    root = str(ROOT) if root is None else root
    home = str(pathlib.Path.home()) if home is None else home
    user = getpass.getuser() if user is None else user
    host = platform.node() if host is None else host
    windows = os.name == 'nt' if windows is None else windows
    s = []
    for v in (root, home):
        if v and v not in ('/', '.'):
            s.append((v, '.' if v == root else '~'))
    for v, r in ((user, 'user'), (host, 'host')):
        if v and len(v) >= 3:
            s.append((v, r))
    out = []
    for v, r in s:
        forms = {v, v.replace('\\', '/')}
        forms |= {json.dumps(f)[1:-1] for f in forms}
        out.extend((f, r) for f in forms)
    out.sort(key=lambda fr: -len(fr[0]))                     # the root before the home folder that holds it
    return [(re.compile(re.escape(f), re.IGNORECASE if windows else 0), r) for f, r in out]


SECRETS = _secrets()


def scrub(text):
    for pat, r in SECRETS:
        text = pat.sub(lambda m, r=r: r, text)
    return text


def _scrub_obj(o):
    """Every string of a report scrubbed, before it is serialised; other objects as json.dumps(default=str) shows them."""
    if isinstance(o, dict):
        return {scrub(str(k)): _scrub_obj(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_scrub_obj(v) for v in o]
    if o is None or isinstance(o, (bool, int, float)):
        return o
    return scrub(str(o))


def report_json(report):
    """The text of report.json: scrubbed before serialising, and the serialised text scrubbed again."""
    return scrub(json.dumps(_scrub_obj(report), indent=1))


# ------------------------------------------------------------------------------------------------ the machine
def _version(mod):
    try:
        return getattr(importlib.import_module(mod), '__version__', 'installed')
    except Exception:                                                         # noqa: BLE001
        return None


def environment():
    env = dict(os=f"{platform.system()} {platform.release()}", machine=platform.machine(),
               wsl='microsoft' in platform.release().lower(), python=platform.python_version())
    cpu = platform.processor()
    try:
        if platform.system() == 'Linux':
            for line in pathlib.Path('/proc/cpuinfo').read_text().splitlines():
                if line.startswith('model name'):
                    cpu = line.split(':', 1)[1].strip()
                    break
    except OSError:
        pass
    env['cpu'] = cpu
    env['cpu_count'] = os.cpu_count()
    env['packages'] = {m: _version(m) for m in ('numpy', 'scipy', 'torch', 'faiss', 'triton', 'pytest')}
    env['gpu'] = None
    try:
        import torch
        if torch.cuda.is_available():
            env['gpu'] = torch.cuda.get_device_name(0)
            env['cuda_runtime_of_torch'] = torch.version.cuda
    except Exception:                                                         # noqa: BLE001
        pass
    if shutil.which('nvidia-smi'):
        try:
            env['nvidia_driver'] = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
                                                  capture_output=True, text=True, timeout=30).stdout.strip() or None
        except Exception:                                                     # noqa: BLE001
            pass
    return env


def has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:                                                         # noqa: BLE001
        return False


# ------------------------------------------------------------------------------------------------ downloads
DEEP_URL = 'https://huggingface.co/datasets/suchun/deep1b-mirror/resolve/main/base.1B.fbin'
SPACEV_URL = 'https://huggingface.co/datasets/jkhe/spacev1b/resolve/main/vectors.bin/vectors_1.bin'
SIFT_URL = 'ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz'


def fetch(url, dest, first=None, last=None, log=print):
    """Download url (bytes first..last if given) to dest, through a temporary file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'verify.py'})
    if first is not None:
        req.add_header('Range', f'bytes={first}-{last}')
    log(f"  downloading {dest.relative_to(ROOT)} ...")
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, 'wb') as f:
        shutil.copyfileobj(r, f, 1 << 22)
    if first is not None and tmp.stat().st_size != last - first + 1:
        raise IOError(f"{url}: {tmp.stat().st_size} bytes received, {last - first + 1} expected")
    tmp.replace(dest)


def ensure_deep(aux, download, log):
    base = ROOT / 'data' / 'deep1b' / 'base.1B.fbin'
    auxf = ROOT / 'data' / 'deep1b' / 'base.1B.rows_1010000_1109999.f32'
    need = [(base, 0, 387840007)] + ([(auxf, 387840008, 426240007)] if aux else [])
    missing = [x for x in need if not x[0].exists()]
    if missing and not download:
        return f"needs {', '.join(str(m[0].relative_to(ROOT)) for m in missing)}: run with --download " \
               f"({sum(m[2] - m[1] + 1 for m in missing) // 10 ** 6} MB) or see VERIFY.md"
    for p, a, b in missing:
        fetch(DEEP_URL, p, a, b, log)
    return None


def ensure_sets(download, log):
    sp = ROOT / 'data' / 'spacev' / 'base.1.4B.prefix.i8bin'
    tgz = ROOT / 'data' / 'sift1m' / 'sift.tar.gz'
    base = ROOT / 'data' / 'sift1m' / 'sift' / 'sift_base.fvecs'
    if (not sp.exists() or not base.exists()) and not download:
        return "needs the SPACEV-1M and SIFT1M files: run with --download (280 MB) or see VERIFY.md"
    if not sp.exists():
        fetch(SPACEV_URL, sp, 0, 111000007, log)
    if not base.exists():
        fetch(SIFT_URL, tgz, log=log)
        with tarfile.open(tgz) as t:
            members = [t.getmember(m) for m in ('sift/sift_base.fvecs', 'sift/sift_learn.fvecs')]
            kw = {'filter': 'data'} if sys.version_info >= (3, 12) else {}
            t.extractall(tgz.parent, members=members, **kw)
    return None


# ------------------------------------------------------------------------------------------------ tier 0
def tier0(log):
    sys.path.insert(0, str(ROOT / 'verify'))
    import recompute
    snap = json.loads((ROOT / 'verify' / 'paper_tables.json').read_text())
    info = dict(snapshot_of=snap['source'], snapshot_sha256=snap['source_sha256'])
    src = ROOT / 'paper_git' / 'main.tex'
    if src.exists():
        info['paper_source_on_disk_sha256'] = hashlib.sha256(src.read_bytes()).hexdigest()
        info['snapshot_matches_source_on_disk'] = info['paper_source_on_disk_sha256'] == snap['source_sha256']
    cells = recompute.run(RESULTS, snap)
    abstract = recompute.abstract_checks(RESULTS, snap)
    covered = {(c['table'], c['row'], c['col']) for c in cells}
    uncovered = [dict(table=t['label'], row=i, col=j, tex=c['tex']) for t in snap['tables']
                 for i, r in enumerate(t['rows']) for j, c in enumerate(r)
                 if c['numbers'] and (t['label'], i, j) not in covered]
    derived = []
    for script, argv in (('derived_numbers.py', []), ('derived_pairs.py', [str(pathlib.Path('..') / '..' / 'results')])):
        d = ROOT / 'verify' / 'derived'
        p = subprocess.run([sys.executable, '-I', script] + argv, cwd=d, capture_output=True, text=True)
        stored = (d / script.replace('.py', '.txt')).read_text()
        derived.append(dict(script=f"verify/derived/{script}", identical=p.returncode == 0 and p.stdout == stored,
                            returncode=p.returncode, stderr=scrub(p.stderr[-500:])))
    mism = [c for c in cells if c['status'] != 'MATCH']
    amis = [c for c in abstract if c['status'] not in ('MATCH', 'NOT CHECKED')]
    near = [c for c in cells if c.get('near_boundary')]
    for c in mism:
        log(f"  MISMATCH {c['table']} row {c['row']} col {c['col']}: printed {c.get('tex')} recomputed "
            f"{[round(v, 5) for v in c.get('recomputed', [])]} {c.get('note', '')}")
    for c in amis:
        log(f"  MISMATCH abstract '{c['printed']}': {c['source']}")
    for d in derived:
        log(f"  {d['script']}: {'identical to its stored output' if d['identical'] else 'DIFFERS from its stored output'}")
    ok = not mism and not amis and all(d['identical'] for d in derived)
    log(f"  {len(cells)} table cells compared ({sum(len(c.get('printed', [])) for c in cells)} numbers): "
        f"{len(cells) - len(mism)} match, {len(mism)} do not; abstract: {len(abstract) - len(amis)} of {len(abstract)} "
        f"fine; {len(near)} cells within min(1e-3, a tenth of the last digit) of a rounding boundary; "
        f"{len(uncovered)} numeric cells not recomputed (labels)")
    return dict(status='PASS' if ok else 'FAIL', reason=None if ok else
                f"{len(mism)} table cells and {len(amis)} abstract numbers differ from the paper (listed)",
                info=info, mismatches=mism, abstract=abstract, near_boundary=near, not_recomputed=uncovered,
                quoted_cells_not_checked=recompute.QUOTED, derived=derived, cells=cells)


# ------------------------------------------------------------------------------------------------ tier 1
TEST_MODULES = ['test_kish', 'test_identities', 'test_section5', 'test_two_implementations', 'test_probe_compare',
                'test_report_scrub']


def tier1(out, log):
    sys.path.insert(0, str(ROOT / 'tests'))
    from _helpers import Skip
    tests = []
    for mod in TEST_MODULES:
        try:
            m = importlib.import_module(mod)
        except Exception as e:                                                # noqa: BLE001
            tests.append(dict(test=mod, status='FAIL', message=f"import: {type(e).__name__}: {e}"))
            continue
        for name in sorted(n for n in dir(m) if n.startswith('test_')):
            buf, t0 = io.StringIO(), time.time()
            try:
                with contextlib.redirect_stdout(buf):
                    getattr(m, name)()
                st, msg = 'PASS', None
            except Skip as e:
                st, msg = 'SKIPPED', str(e)
            except Exception as e:                                            # noqa: BLE001
                st, msg = 'FAIL', f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}"
            tests.append(dict(test=f"{mod}.{name}", status=st, message=scrub(msg) if msg else None,
                              output=scrub(buf.getvalue().strip()), seconds=round(time.time() - t0, 1)))
            log(f"  {st:<7} {mod}.{name} ({tests[-1]['seconds']} s)" + (f": {msg.splitlines()[0]}" if msg else ''))
    t0 = time.time()
    p = subprocess.run([sys.executable, str(ROOT / 'probes' / 'test_theory.py')], capture_output=True, text=True,
                       cwd=ROOT)
    # Compared by content (verify/probe_compare.py, 3 Dec 2026): every character, except the wall-clock time (masked;
    # it read 0.1s on native Windows on 29 Nov) and five residuals at rounding level, which are checked against bounds
    # (on the Jetson AGX Orin two of them came out with another second digit, and the character-by-character
    # comparison of 29 Nov failed). The output is kept in the report folder.
    sys.path.insert(0, str(ROOT / 'verify'))
    import probe_compare
    (out / 'tier1_test_theory_output.txt').write_text(scrub(p.stdout))
    if p.stderr:
        (out / 'tier1_test_theory_stderr.txt').write_text(scrub(p.stderr))
    if p.returncode == 0:
        same, diffs, residuals = probe_compare.compare((ROOT / 'probes' / 'test_theory.txt').read_text(), p.stdout)
    else:
        same, diffs, residuals = False, [dict(line=None, what=f'exit status {p.returncode}', stored=0,
                                              new=p.returncode)], []
    tests.append(dict(test='probes/test_theory.py (output against probes/test_theory.txt, by content)',
                      status='PASS' if same else 'FAIL', message=None if same else scrub(p.stderr[-800:]),
                      differences=diffs, residuals=residuals, bounds=probe_compare.BOUNDS,
                      output_file='tier1_test_theory_output.txt', seconds=round(time.time() - t0, 1)))
    log(f"  {tests[-1]['status']:<7} probes/test_theory.py against the stored output, by content: "
        f"{'same' if same else f'{len(diffs)} difference(s)'}; residuals "
        f"{', '.join(r['new'] for r in residuals) or 'not compared'} (bounds "
        f"{', '.join(f'{k} {v:.0e}' for k, v in probe_compare.BOUNDS.items())}) ({tests[-1]['seconds']} s)")
    for line in probe_compare.describe(diffs):
        log(f"          {line}")
    if p.returncode != 0:
        for line in p.stderr.rstrip().splitlines()[-12:]:
            log(f"          | {line}")
    fails = [t for t in tests if t['status'] == 'FAIL']
    skips = [t for t in tests if t['status'] == 'SKIPPED']
    return dict(status='FAIL' if fails else 'PASS',
                reason=(f"{len(fails)} test(s) failed" if fails else None) or
                (f"{len(skips)} skipped: " + '; '.join(f"{t['test']} ({t['message']})" for t in skips) if skips else None),
                tests=tests)


# ------------------------------------------------------------------------------------------------ tier 2
def tier2(args, log):
    why = ensure_deep(aux=False, download=args.download, log=log)
    if why:
        return dict(status='SKIPPED', reason=why)
    sys.path.insert(0, str(ROOT / 'verify'))
    import tier2 as t2
    r = t2.run(log=log)
    ref = json.loads((RESULTS / '2026-11-29_tier2_reference' / 'result.json').read_text())
    diffs = {}
    for arm, v in r['results'].items():
        rv = ref['results'][arm]
        diffs[arm] = dict(train_pct=100 * (v['train_mse'] / rv['train_mse'] - 1), starved=v['starved'] - rv['starved'])
        log(f"  {arm:<8} against the laptop's reference: train {diffs[arm]['train_pct']:+.5f} %, starved "
            f"{diffs[arm]['starved']:+d}")
    for k, v in r['claims'].items():
        log(f"  {k}: {'HOLDS' if v else 'FAILS'}")
    ok = all(r['claims'].values())
    return dict(status='PASS' if ok else 'FAIL', reason=None if ok else 'a central claim fails (see claims)',
                configuration='reduced (250,000 rows, k = 4,096): the paper\'s setting takes about 45 minutes per '
                              'Lloyd 25 on 4 cores', result=r, against_laptop_reference=diffs)


# ------------------------------------------------------------------------------------------------ tier 3
def tier3(args, out, log):
    if platform.system() != 'Linux':
        return dict(status='SKIPPED', reason=f"needs Linux or WSL 2 (this is {platform.system()})")
    if not shutil.which('bash'):
        return dict(status='SKIPPED', reason='needs bash')
    if not has_cuda():
        return dict(status='SKIPPED', reason='needs an NVIDIA GPU visible to PyTorch (CUDA)')
    runs = []
    env = dict(os.environ, PYTHON=sys.executable)

    def show(name, q, report):
        # the report's numbers, claims and tolerance line, as tier 2 shows its own; on a non-zero exit, the end of
        # the error output too (3 Dec 2026: "exit 127", for want of curl, was all the screen said)
        log(f"  {name}: exit {q.returncode}")
        if report is not None:
            for line in report.rstrip().splitlines():
                log(f"    {line}")
        if q.returncode != 0:
            for line in (q.stderr.rstrip().splitlines()[-12:] or ['(no error output)']):
                log(f"    | {line}")

    p = subprocess.run(['bash', str(ROOT / 'reproduce_central.sh'), '--out', str(out / 'tier3_reproduce_central')],
                       cwd=ROOT, env=env, capture_output=True, text=True)
    rep = out / 'tier3_reproduce_central' / 'report.txt'
    res = out / 'tier3_reproduce_central' / 'result.json'
    r = json.loads(res.read_text()) if res.exists() else {}
    runs.append(dict(run='reproduce_central.sh (seed 1, DEEP1M)', exit=p.returncode,
                     report=scrub(rep.read_text()) if rep.exists() else None, stderr_tail=scrub(p.stderr[-1500:]),
                     claims=r.get('claims'), within_laptop_tolerance=r.get('within_tolerance'),
                     results=r.get('results')))
    show('reproduce_central.sh', p, runs[-1]['report'])
    extra = []
    if args.tier3_all_seeds:
        extra.append(('deep', [1, 2, 3, 4, 5]))
    if args.tier3_sets:
        why = ensure_sets(args.download, log)
        if why:
            runs.append(dict(run='SPACEV-1M and SIFT1M', exit=None, skipped=why))
        else:
            extra.append(('spacev sift1m', [1, 2, 3, 4, 5]))
    for data, seeds in extra:
        d = out / f"tier3_more_{data.replace(' ', '_')}"
        q = subprocess.run([sys.executable, str(ROOT / 'at_scale' / 'reproduce_more.py'), '--data', *data.split(),
                            '--seeds', *map(str, seeds), '--out', str(d)], cwd=ROOT, capture_output=True, text=True)
        rp = d / 'report.txt'
        runs.append(dict(run=f"reproduce_more.py --data {data} --seeds {seeds}", exit=q.returncode,
                         report=scrub(rp.read_text()) if rp.exists() else None, stderr_tail=scrub(q.stderr[-1500:])))
        show(f"reproduce_more.py {data}", q, runs[-1]['report'])
    ok = all(r.get('exit') == 0 for r in runs if r.get('exit') is not None)
    tol = runs[0].get('within_laptop_tolerance')
    if tol is not None:
        log(f"  PASS means the central claims C1-C4 hold. Every number within the laptop's tolerance: "
            f"{'yes' if tol else 'no'}. That tolerance was measured between two x86-64 machines; a number outside it is "
            f"reported, and is not a failure of the claims.")
    return dict(status='PASS' if ok else 'FAIL', reason=None if ok else 'a run ended with a non-zero exit (see runs)',
                pass_rule='the scripts exit with 0, i.e. the central claims C1-C4 hold; the tolerance is reported '
                          'separately', runs=runs)


# ------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--label', required=True, help='a name for this machine, e.g. laptop-clean or pc-maria')
    ap.add_argument('--tier', default='all', choices=['0', '1', '2', '3', 'all'])
    ap.add_argument('--download', action='store_true', help='allow the data downloads of tiers 2 and 3')
    ap.add_argument('--tier3-all-seeds', action='store_true')
    ap.add_argument('--tier3-sets', action='store_true')
    args = ap.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,40}', args.label):
        sys.exit('--label: letters, digits, dot, dash and underscore only (it replaces the machine name)')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H%M%SZ')
    out = ROOT / 'replication' / f"{args.label}_{stamp}"
    n = 2
    while out.exists():                       # two runs in the same second (found on 29 Nov: minutes collided)
        out = ROOT / 'replication' / f"{args.label}_{stamp}-{n}"
        n += 1
    out.mkdir(parents=True)
    lines = []

    def log(s):
        s = scrub(s)
        print(s, flush=True)
        lines.append(s)

    env = environment()
    log(f"verify.py, label {args.label}, {stamp} UTC")
    log(f"machine: {env['os']} ({'WSL 2' if env['wsl'] else 'native'}), {env['cpu']}, {env['cpu_count']} logical CPUs; "
        f"GPU: {env['gpu'] or 'none visible'}; Python {env['python']}; packages {env['packages']}")
    tiers = ['0', '1', '2', '3'] if args.tier == 'all' else [args.tier]
    report = dict(label=args.label, utc=stamp, environment=env, tiers={})
    for t in tiers:
        log(f"\n== tier {t}")
        t0 = time.time()
        try:
            res = {'0': lambda: tier0(log), '1': lambda: tier1(out, log), '2': lambda: tier2(args, log),
                   '3': lambda: tier3(args, out, log)}[t]()
        except Exception as e:                                                # noqa: BLE001
            res = dict(status='FAIL', reason=f"the tier stopped: {type(e).__name__}: {e}",
                       traceback=scrub(traceback.format_exc()))
            log(res['traceback'])
        res['seconds'] = round(time.time() - t0, 1)
        report['tiers'][t] = res
        log(f"tier {t}: {res['status']}" + (f" ({res['reason']})" if res.get('reason') else '') + f" [{res['seconds']} s]")
    log('\nsummary: ' + ', '.join(f"tier {t} {r['status']}" for t, r in report['tiers'].items()))
    (out / 'report.txt').write_text(scrub('\n'.join(lines) + '\n'))
    (out / 'report.json').write_text(report_json(report))
    print(f"\nreport: {out.relative_to(ROOT)}/report.txt and report.json")


if __name__ == '__main__':
    main()
