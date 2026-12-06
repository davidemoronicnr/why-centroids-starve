"""The privacy scrub of verify.py's report (3 Dec 2026, 13:20 CET).

Before this fix, report.json was scrubbed once, after json.dumps, where a Windows path has its backslashes doubled, so
a path that reached the report unscrubbed would have passed (FINDINGS_jetson_2026-12-03.md, section 7). Here the
strings of a made-up Windows machine and of a made-up macOS machine replace the real ones (the made-up paths avoid the
strings that the export refuses), and a report holding them in every form a report can carry them (raw, with forward
slashes, in a nested list, as a dictionary key, as a path object, in another case on Windows, with a non-ASCII user
name) is written by verify.report_json.

Pass: none of the strings, in any of these forms, is left in the text; the text is valid JSON; numbers, booleans and
None are kept; the old way (one scrub after json.dumps) is shown to leave the Windows path, so that this test would
have caught the weakness. Nothing is written to disk.
"""
import importlib.util
import json
import pathlib
import re

from _helpers import ROOT


def _verify():
    spec = importlib.util.spec_from_file_location('verify_main_for_test', ROOT / 'verify.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V = _verify()

WIN = dict(root='C:\\Users\\Zoë Rossi\\Desktop\\why-centroids-starve-main', home='C:\\Users\\Zoë Rossi',
           user='Zoë Rossi', host='LAPTOP-ZR2026', windows=True)
MAC = dict(root='/Users/zrossi/kit/why-centroids-starve-main', home='/Users/zrossi', user='zrossi', host='zr-workstation',
           windows=False)


def _report(m):
    root, home, user, host = m['root'], m['home'], m['user'], m['host']
    return dict(
        label='pc-test', environment=dict(python='3.12.3', gpu=None, cpu_count=8),
        tiers={'1': dict(status='PASS', seconds=1.5, ok=True, message=f"File \"{root}\\tests\\x.py\", line 3",
                         output=[f"{root.replace(chr(92), '/')}/probes/test_theory.py", f"{home.upper()}\\AppData"],
                         nested={f"{home}\\key": [f"user {user} on {host}", host.lower()]},
                         path=pathlib.PureWindowsPath(root) / 'data' if m['windows'] else pathlib.PurePosixPath(root) / 'data')})


def _leaks(text, m):
    """The forms of the made-up strings that are still in text."""
    found = []
    for k in ('root', 'home', 'user', 'host'):
        v = m[k]
        for f in {v, v.replace('\\', '/'), json.dumps(v)[1:-1], json.dumps(v.replace('\\', '/'))[1:-1]}:
            hit = re.search(re.escape(f), text, re.IGNORECASE) if m['windows'] else (f in text)
            if hit:
                found.append((k, f))
    return found


def _with(m, fn):
    saved = V.SECRETS
    V.SECRETS = V._secrets(**m)
    try:
        return fn()
    finally:
        V.SECRETS = saved


def test_windows_report_holds_no_private_string():
    text = _with(WIN, lambda: V.report_json(_report(WIN)))
    assert not _leaks(text, WIN), _leaks(text, WIN)
    back = json.loads(text)
    t1 = back['tiers']['1']
    assert t1['seconds'] == 1.5 and t1['ok'] is True and back['environment']['gpu'] is None
    assert back['environment']['cpu_count'] == 8
    assert t1['path'].startswith('.') and t1['output'][0].startswith('./probes')


def test_macos_report_holds_no_private_string():
    text = _with(MAC, lambda: V.report_json(_report(MAC)))
    assert not _leaks(text, MAC), _leaks(text, MAC)
    assert json.loads(text)['tiers']['1']['output'][0] == './probes/test_theory.py'


def test_old_scrub_missed_the_windows_path():
    """The way of 29 Nov-3 Dec: json.dumps first, one scrub after, raw strings only, case kept."""
    def old():
        text = json.dumps(_report(WIN), indent=1, default=str)
        for v, r in ((WIN['root'], '.'), (WIN['home'], '~'), (WIN['user'], 'user'), (WIN['host'], 'host')):
            text = text.replace(v, r)
        return text
    leaks = _leaks(old(), WIN)
    assert ('root', json.dumps(WIN['root'])[1:-1]) in leaks or ('home', json.dumps(WIN['home'])[1:-1]) in leaks, leaks


def test_scrub_of_plain_text_keeps_other_words():
    text = _with(MAC, lambda: V.scrub("tier 1: PASS; /Users/zrossi/kit/why-centroids-starve-main/verify.py; zrossi"))
    assert text == "tier 1: PASS; ./verify.py; user", text
