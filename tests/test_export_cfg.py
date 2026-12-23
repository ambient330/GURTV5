"""Export-settings persistence (load/save helpers pulled out of gurt_gui by AST; no Tk needed)."""
import ast, json, os, tempfile
def _ns(path):
    src = open(os.path.join(os.path.dirname(__file__), "..", "gui", "gurt_gui.py")).read()
    body = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in ("load_export_cfg", "save_export_cfg"))
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("_EXPORT_DEFAULTS",))]
    ns = {"os": os, "_EXPORT_CFG_PATH": path}
    exec(compile(ast.Module(body, []), "x", "exec"), ns)
    return ns
def test_roundtrip_and_bad_file():
    p = os.path.join(tempfile.mkdtemp(), "c.json")
    ns = _ns(p)
    assert ns["load_export_cfg"]() == ns["_EXPORT_DEFAULTS"]            # missing file -> defaults
    cfg = dict(ar2v=True, cfradial=False, dorade=True, dir="/x", scope="all")
    ns["save_export_cfg"](cfg)
    assert ns["load_export_cfg"]() == cfg
    open(p, "w").write("{not json")
    assert ns["load_export_cfg"]() == ns["_EXPORT_DEFAULTS"]            # corrupt file -> defaults
    json.dump(dict(ar2v="yes", scope="bogus", dir=3), open(p, "w"))
    assert ns["load_export_cfg"]() == ns["_EXPORT_DEFAULTS"]            # wrong types ignored
if __name__ == "__main__":
    test_roundtrip_and_bad_file(); print("ALL PASSED")
