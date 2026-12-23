#!/bin/sh
# Build OPAWS `oban` and `dualdop` with gfortran for use with `gurt_cli oban --retrieve opaws --opaws-dir OUTDIR`.
# usage: sh tools/build_opaws.sh OPAWS_SOURCE_DIR [OUTDIR]        (default OUTDIR: ./opaws_build)
# Needs: gfortran, gcc, the netCDF Fortran library (libnetcdff-dev) and, at run time, `ncgen` (netcdf-bin).
# GURT does not include OPAWS (it carries no license). Get the source from its authors; it is copied to a work folder, never changed in place, and two small compatibility edits are made on the copy
#   - fileio.f: the Intel-only `use iflport` line is commented out
#   - read_dorade.c / .h: `long` becomes `int` (the reader assumes 4-byte longs; 64-bit Linux has 8)
set -e
SRC=${1:?usage: sh tools/build_opaws.sh OPAWS_SOURCE_DIR [OUTDIR]}
SRC=$(cd "$SRC" && pwd)
OUT=${2:-"$PWD/opaws_build"}
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
command -v gfortran >/dev/null || { echo "gfortran not found"; exit 1; }
command -v nf-config >/dev/null || { echo "nf-config not found (install libnetcdff-dev / netcdf-fortran)"; exit 1; }
cp "$SRC"/*.f "$SRC"/*.c "$SRC"/*.h "$SRC"/*.inc "$WORK"/
cd "$WORK"
rm -f netcdf.inc                                   # use the installed one
sed -i 's/^      use iflport/c      use iflport/' fileio.f
sed -i 's/\blong\b/int/g' read_dorade.c read_dorade.h
FF="-ffixed-line-length-none -std=legacy -fallow-argument-mismatch -fcray-pointer -fdec-format-defaults -O1 -I$(nf-config --includedir)"
for f in util fileio fileioncl oban dualdop; do gfortran $FF -c $f.f; done
for f in read_dorade binio v5d; do gcc -c -O1 -DLONG32 -DUNDERSCORE -DLITTLE -fcommon -w $f.c; done
L="$(nf-config --flibs)"
gfortran -o oban    oban.o util.o fileio.o fileioncl.o read_dorade.o binio.o v5d.o $L
gfortran -o dualdop dualdop.o fileio.o util.o read_dorade.o binio.o v5d.o $L
mkdir -p "$OUT"
cp oban dualdop "$OUT"/
echo "built: $OUT/oban $OUT/dualdop"
command -v ncgen >/dev/null || echo "note: install ncgen (netcdf-bin); OPAWS runs it to write netCDF"
