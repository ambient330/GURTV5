# SPDX-License-Identifier: GPL-2.0-only
"""Look-ahead prefetch logic of the GUI (no window needed). Run from GURTv4/:  python tests/test_prefetch.py"""
import os, sys, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui")]
try:
    import gurt_gui as gg
except Exception as e:                                   # no tkinter / vispy here
    print("SKIP (gurt_gui cannot be imported: %s)" % e); sys.exit(0)

G = gg.GURTVispy
os.environ["GURT_PREFETCH_AHEAD"] = "1"            # the first tests are about one file ahead


class Fake:
    _PREFETCH_MAX_BYTES = G._PREFETCH_MAX_BYTES
    _PREFETCH_THREADS = G._PREFETCH_THREADS
    _env_int = staticmethod(G._env_int)
    _prefetch = None
    _prefetch_lock = threading.Lock()
    _file_sig = staticmethod(G._file_sig)
    _start_prefetch = G._start_prefetch
    _take_prefetch = G._take_prefetch

    def __init__(self, files, fn):
        self.file_list = files; self._load_fn = fn; self._nav_dir = 1


def make(d, n=3, size=10):
    out = []
    for i in range(n):
        p = os.path.join(d, "f%d.dat" % i); open(p, "wb").write(b"x" * size); out.append(p)
    return out


fails = 0
def check(name, ok):
    global fails
    fails += 0 if ok else 1
    print(("PASS " if ok else "FAIL ") + name)


with tempfile.TemporaryDirectory() as d:
    files = make(d)
    calls = []
    def fn(p):
        calls.append(p); time.sleep(0.05); return {"path": p}

    f = Fake(files, fn)
    f._start_prefetch(0)
    v = f._take_prefetch(files[1])                              # waits for the read in flight
    check("next file is prefetched and handed over", v == {"path": files[1]} and calls == [files[1]])
    check("handed over only once", f._take_prefetch(files[1]) is None)

    f._nav_dir = -1; f._start_prefetch(0)
    check("direction of travel picks the neighbor (wraps)", f._take_prefetch(files[2]) == {"path": files[2]})

    f._nav_dir = 1; f._start_prefetch(0)
    check("a different file than the prefetched one is not handed over", f._take_prefetch(files[2]) is None)

    f._start_prefetch(0); time.sleep(0.2)
    open(files[1], "ab").write(b"changed")                      # the file changes after it was prefetched
    check("a file changed after prefetching is read again", f._take_prefetch(files[1]) is None)

    def bad(p): raise RuntimeError("boom")
    g = Fake(files, bad); g._start_prefetch(0)
    check("a failing prefetch just returns None", g._take_prefetch(files[1]) is None)

    big = Fake(files, fn); big._PREFETCH_MAX_BYTES = 5; calls.clear(); big._start_prefetch(0)
    check("files over the size cap are not prefetched", not big._prefetch and not calls)

    one = Fake(files[:1], fn); one._start_prefetch(0)
    check("nothing to prefetch with a single file", not one._prefetch)

    os.environ["GURT_PREFETCH"] = "0"
    off = Fake(files, fn); off._start_prefetch(0)
    check("GURT_PREFETCH=0 turns it off", not off._prefetch)
    del os.environ["GURT_PREFETCH"]

with tempfile.TemporaryDirectory() as d:
    files = make(d, n=6)
    os.environ["GURT_PREFETCH_AHEAD"] = "3"
    calls = []
    def fn(p):
        calls.append(p); time.sleep(0.02); return {"path": p}
    f = Fake(files, fn); f._start_prefetch(0)
    got = [f._take_prefetch(files[k]) for k in (1, 2, 3, 4)]
    check("three files ahead are prefetched, the fourth is not", [g is not None for g in got] == [True, True, True, False])
    f._start_prefetch(0); time.sleep(0.2); f._start_prefetch(1)
    check("files left behind are dropped, new ones added", set(f._prefetch) == {files[2], files[3], files[4]})
    n_calls = len(calls); f._start_prefetch(1); time.sleep(0.1)
    check("files already prefetched are not read again", len(calls) == n_calls)
    f._nav_dir = -1; f._start_prefetch(1); time.sleep(0.3)
    check("look-ahead follows the direction of travel", set(f._prefetch) == {files[0], files[5], files[4]})
    os.environ["GURT_PREFETCH_MB"] = "1"
    big = []
    for i in range(4):
        q = os.path.join(d, "b%d.dat" % i)
        with open(q, "wb") as fh:
            fh.truncate(600 * 1024)
        big.append(q)
    h = Fake(big, fn); h._start_prefetch(0)
    check("the memory budget limits how many files are held", len(h._prefetch) == 1)
    del os.environ["GURT_PREFETCH_MB"]

print("ALL PASSED" if not fails else "%d FAILED" % fails); sys.exit(1 if fails else 0)
