# SPDX-License-Identifier: GPL-2.0-only
"""Azimuth clock: geometry helpers (no display needed) and the widget (skipped without Tk and a display)."""
import os, sys
import pytest
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [H, os.path.join(H, "gui")]
import azimuth_dial as ad


@pytest.mark.parametrize("dx,dy,deg", [(0, -1, 0), (1, 0, 90), (0, 1, 180), (-1, 0, 270), (1, -1, 45), (-1, -1, 315)])
def test_angle_from_xy_compass(dx, dy, deg):
    assert ad.angle_from_xy(dx, dy) == pytest.approx(deg)


def test_xy_roundtrip_wrap_signed_snap():
    for d in (0, 1, 33.3, 90, 179.9, 200, 359):
        x, y = ad.xy_from_angle(d, 50.0)
        assert ad.angle_from_xy(x, y) == pytest.approx(d % 360, abs=1e-9)
    assert ad.wrap360(-1) == 359 and ad.wrap360(360) == 0 and ad.wrap360(725) == 5
    assert ad.signed(359) == -1 and ad.signed(180) == 180 and ad.signed(181) == -179 and ad.signed(10) == 10
    assert ad.snap(12.4, 1) == 12 and ad.snap(12.46, 0.1) == pytest.approx(12.5) and ad.snap(359.6, 1) == 0
    assert ad.snap(7.3, 0) == pytest.approx(7.3)


def test_widget_drag_keys_and_wheel():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    got = []
    d = ad.AzimuthDial(root, size=200, command=got.append)
    d.pack(); root.update()
    c = 100
    d.event_generate("<Button-1>", x=c + 50, y=c, state=0); root.update()            # right of center = 90
    assert d.get() == 90 and got[-1] == 90
    d.event_generate("<B1-Motion>", x=c, y=c + 50, state=0x100); root.update()        # below = 180
    assert d.get() == 180
    d.event_generate("<ButtonRelease-1>", x=c, y=c + 50); root.update()
    d.event_generate("<B1-Motion>", x=c - 50, y=c, state=0x100); root.update()        # released: ignored
    assert d.get() == 180
    d.event_generate("<Left>", state=0); root.update(); assert d.get() == 179
    d.event_generate("<Right>", state=1); root.update(); assert d.get() == pytest.approx(179.1)
    d.set(0); d.event_generate("<Left>", state=0); root.update()
    assert d.get() == 359 and d.signed() == -1
    root.destroy()
