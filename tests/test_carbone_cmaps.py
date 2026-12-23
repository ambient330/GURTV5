"""Carbone42 (renamed gurt_ref / gurt_vel), Carbone17 (SOLO II table) and the figure variant.
Run with python3.12 under xvfb (needs tkinter + vispy):  python tests/test_carbone_cmaps.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "gui"), os.path.join(HERE, "..", "edit")]
os.environ.setdefault("GURT_NO_NATIVE", "1")
import numpy as np
try:
    import tkinter  # noqa
except ImportError:
    print('SKIP (needs tkinter; run with python3.12 under xvfb)'); sys.exit(0)
import gurt_gui as g


def test_rename_and_aliases():
    assert "Carbone42" in g.GURT_CMAPS and "gurt_ref" not in g.GURT_CMAPS and "gurt_vel" not in g.GURT_CMAPS
    assert g.resolve_cmap("gurt_ref") is g.GURT_CMAPS["Carbone42"]
    assert g.resolve_cmap("gurt_vel") is g.GURT_CMAPS["Carbone42"]
    assert g.resolve_cmap("Carbone42").name == "Carbone42"
    for fld, d in g.FIELD_DEFAULTS.items():
        assert d[3] not in ("gurt_ref", "gurt_vel"), fld


def test_carbone17_matches_solo_table():
    cm = g.GURT_CMAPS["Carbone17"]
    assert cm.N == 17
    first, last = np.array(cm(0.0))[:3], np.array(cm(1.0))[:3]
    assert np.allclose(first, (0.539, 0.066, 0.559)) and np.allclose(last, (0.809, 0.156, 0.254))
    # discrete bands: 17 distinct colors across the range
    cols = {tuple(np.round(cm(x), 4)) for x in np.linspace(0, 1, 2000)}
    assert len(cols) == 17


def test_figure_variant():
    cm = g.GURT_CMAPS["Carbone17 (figure)"]
    assert cm.N == 17
    cols = {tuple(np.round(cm(x), 4)) for x in np.linspace(0, 1, 2000)}
    assert len(cols) == 17
    # same family as the SOLO table: each band within 0.3 of it per channel (print colors are duller)
    solo = g.GURT_CMAPS["Carbone17"]
    d = np.abs(np.array([cm(i / 16)[:3] for i in range(17)]) - np.array([solo(i / 16)[:3] for i in range(17)]))
    assert d.max() < 0.3, d.max()


def test_menu_lists():
    names = g.ALL_CMAP_NAMES
    assert "Carbone42" in names and "Carbone17" in names and "Carbone17 (figure)" in names


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_") and callable(v):
            v(); n += 1; print("PASS", k)
    print(f"{n} tests passed")
