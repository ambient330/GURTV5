# SPDX-License-Identifier: GPL-2.0-only
"""VC and VM are recognized as velocity fields (QC, clutter, cross-sections, RHI styling)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "gui")]
from edit.qc import find_field
from gui.dreader_xsect import is_velocity_field
from edit import rhi


def main():
    for n in ("VC", "VM"):
        assert find_field(["DBZ", n], "vel") == n
        assert is_velocity_field(n) and is_velocity_field(n + "-edit")
        assert n in rhi._STYLE
    assert not is_velocity_field("VMAG_SMOOTH")
    print("ok")


if __name__ == "__main__":
    main()
