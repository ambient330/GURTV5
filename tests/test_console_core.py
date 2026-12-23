"""In-app command prompt logic (no Tk)."""
import os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui"), os.path.join(HERE, "..", "edit")]
import numpy as np
import console_core as cc

def run(line):
    out = []
    rc = cc.run_cli_line(line, out.append)
    return rc, "".join(out)

def test_parse():
    assert cc.parse_command('run "a b.json" C:\\data -o out') in (["run", "a b.json", "C:\\data", "-o", "out"],
                                                                   ["run", "a b.json", "C:data", "-o", "out"])
    assert cc.parse_command("ops") == ["ops"]

def test_builtins():
    rc, o = run("help"); assert rc == 0 and "tormodel" in o
    rc, o = run("pwd"); assert rc == 0 and os.getcwd() in o
    old = os.getcwd(); d = tempfile.mkdtemp()
    try:
        rc, o = run(f'cd "{d}"'); assert rc == 0 and os.path.realpath(os.getcwd()) == os.path.realpath(d)
        open(os.path.join(d, "x.txt"), "w").write("1")
        rc, o = run("ls"); assert "x.txt" in o
        rc, o = run("cd /no/such/dir"); assert rc == 1 and "cd:" in o
    finally:
        os.chdir(old)

def test_cli_commands():
    rc, o = run("gurt_cli.py ops"); assert rc == 0 and "despeckle" in o.lower()      # prefix is ignored
    d = tempfile.mkdtemp(); p = os.path.join(d, "r.json")
    rc, o = run(f'init "{p}"'); assert rc == 0 and os.path.exists(p)
    rc, o = run(f'validate "{p}"'); assert rc == 0
    rc, o = run(f'init "{p}"'); assert rc == 1 and "exists" in o                     # sys.exit("message") is captured
    rc, o = run("nosuchcommand"); assert rc != 0 and o                               # argparse error is captured
    rc, o = run("tormodel --example"); assert rc == 0 and "radar" in o.lower()
    rc, o = run("run -h"); assert rc == 0 and "--jobs" in o
    rc, o = run('ops "unclosed'); assert rc == 1 and "error" in o

def test_python():
    ns = {"np": np}; out = []
    w = out.append
    assert cc.run_python_line("1 + 2", ns, w) == 0 and out[-1] == "3\n"
    cc.run_python_line("x = np.arange(4).sum()", ns, w); assert ns["x"] == 6
    cc.run_python_line("print('hi')", ns, w); assert "hi\n" in "".join(out)
    out.clear(); assert cc.run_python_line("1/0", ns, w) == 1 and "ZeroDivisionError" in "".join(out)
    out.clear(); assert cc.run_python_line("exit()", ns, w) == 1 and "disabled" in "".join(out)
    out.clear(); assert cc.run_python_line("def (", ns, w) == 1 and "SyntaxError" in "".join(out)
def test_examples():
    for line in ("examples", "help examples"):
        rc, txt = run(line)
        assert rc == 0
        assert "--maxgrid --swath" in txt and "-j 4 --log run.json" in txt
    assert "examples" in cc.CLI_HELP


def test_wsl_and_python_prefix():
    assert cc.wsl_to_windows("/mnt/c/users/micha/a b.json") == "C:\\users\\micha\\a b.json"
    assert cc.wsl_to_windows("/mnt/d") == "D:\\" and cc.wsl_to_windows("/home/x") == "/home/x" and cc.wsl_to_windows("run") == "run"
    rc, o = run("python gurt_cli.py ops"); assert rc == 0 and "despeckle" in o.lower()
    rc, o = run("python3 gurt_cli.py validate /no/such/recipe.json"); assert rc == 1 and "error:" in o and "Traceback" not in o

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"): f()
    print("ALL PASSED")
