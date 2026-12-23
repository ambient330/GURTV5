"""[n/total] counter and the stop flag (gurt_progress, gurt_cli run, tormodel folder scan)."""
import io, os, sys, tempfile, contextlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui"), os.path.join(HERE, "..", "edit")]
import gurt_progress as gp

class Tty(io.StringIO):
    supports_cr = True

def test_counter_tty_and_plain():
    gp.reset(); t = Tty()
    for i in range(1, 4): gp.counter(i, 3, t)
    gp.line("[3/3] FAILED x: boom", t); gp.counter(3, 3, t); gp.end(t)
    v = t.getvalue()
    assert v.startswith("\r[1/3]\r[2/3]\r[3/3]\r[3/3] FAILED x: boom\n\r[3/3]") and v.endswith("\n")
    assert "desktop" not in v
    p = io.StringIO(); gp.reset()                      # a file / pipe: one plain line per step, nothing to rewrite
    gp.counter(1, 2, p); gp.counter(2, 2, p); gp.end(p)
    assert p.getvalue() == "[1/2]\n[2/2]\n"

def test_cancel_flag():
    gp.reset(); gp.check()
    gp.request_cancel()
    try:
        gp.check(); assert False
    except KeyboardInterrupt as e:
        assert isinstance(e, gp.Canceled)
    gp.reset(); gp.check()

def test_recipe_run_counter_and_stop():
    import gurt_cli
    d = tempfile.mkdtemp(); inp = os.path.join(d, "in"); os.makedirs(inp)
    for i in range(5): open(os.path.join(inp, f"f{i}.dat"), "w").write("x")
    rec = os.path.join(d, "r.json")
    with contextlib.redirect_stdout(io.StringIO()): gurt_cli.main(["init", rec])
    out = io.StringIO(); out.supports_cr = True
    gp.reset()
    with contextlib.redirect_stdout(out):               # unreadable files: each one fails, counter keeps going
        rc = gurt_cli.main(["run", rec, inp, "-o", os.path.join(d, "o")])
    s = out.getvalue()
    assert rc == 1 and s.count("FAILED") == 5 and "f0.dat" in s and "Done: 0 written, 5 failed" in s

    calls = []
    orig = gurt_cli._worker
    def stub(job):
        calls.append(job)
        if len(calls) == 2: gp.request_cancel()         # like pressing stop while the 2nd file runs
        return {"input": "x", "steps": [], "seconds": 0, "output": "o"}
    gurt_cli._worker = stub
    try:
        out = io.StringIO(); out.supports_cr = True; gp.reset()
        with contextlib.redirect_stdout(out):
            rc = gurt_cli.main(["run", rec, inp, "-o", os.path.join(d, "o")])
    finally:
        gurt_cli._worker = orig
    s = out.getvalue()
    assert rc == 130 and len(calls) == 2 and "Stopped after 2 of 5" in s, s
    assert "[1/5]" in s and "[2/5]" in s and "x ->" not in s        # counter only, no per-file lines
    out = io.StringIO(); out.supports_cr = True; gp.reset()
    gurt_cli._worker = lambda job: {"input": "x", "steps": [{"gates": 3}], "seconds": 0.1, "output": "o"}
    try:
        with contextlib.redirect_stdout(out):
            gurt_cli.main(["run", rec, inp, "-o", os.path.join(d, "o"), "-v"])
    finally:
        gurt_cli._worker = orig
    assert out.getvalue().count("3 gates changed") == 5               # --verbose keeps the per-file lines

def test_tormodel_scan_stop():
    import tormodel
    d = tempfile.mkdtemp()
    for i in range(4): open(os.path.join(d, f"s{i}.x"), "w").write("x")
    seen = []
    def prog(i, n, p):
        seen.append(i)
        if i == 2: gp.request_cancel()
    gp.reset()
    try:
        tormodel.scan_folder(d, "*", loader=lambda p: (_ for _ in ()).throw(ValueError("no")), progress=prog)
        assert False
    except KeyboardInterrupt:
        pass
    assert seen == [1, 2]
    gp.reset()
if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f()
    print("ALL PASSED")
