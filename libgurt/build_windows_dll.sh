#!/bin/sh
# Cross-build gurtii.dll (64-bit Windows) from Linux / WSL / macOS with Zig's bundled
# MinGW toolchain -- no Visual Studio needed.  Output: prebuilt/windows-x64/gurtii.dll
#   pip install ziglang
set -e
cd "$(dirname "$0")"
mkdir -p prebuilt/windows-x64
SRC="src/despeckle.c src/deglitch.c src/gapfill.c src/unfold.c src/dealias.c src/unwrap.c src/tormodel.c src/oban.c src/azjitter.c src/dorade.c src/raster.c src/iq.c src/iqfiles.c src/sigmet.c"
[ -f src/axisym.c ] && SRC="$SRC src/axisym.c"   # full GURT build only
python3 -m ziglang cc -target x86_64-windows-gnu -O2 -std=c99 -Wall -Iinclude -shared \
    $SRC -o prebuilt/windows-x64/gurtii.dll
rm -f prebuilt/windows-x64/*.lib prebuilt/windows-x64/*.pdb
echo "built prebuilt/windows-x64/gurtii.dll"
