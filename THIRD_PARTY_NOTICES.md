# Third-party notices

## exporters/nexrad_writer.py and exporters/dorade_lrose.py - LROSE (NCAR/UCAR)

These files are modified from NCAR LROSE code (dorade_lrose.py follows Radx's DoradeRadxFile) and have been modified for GURT (they are NOT the
versions available from UCAR). It is used under the LROSE BSD license:

```
LROSE BSD LICENSE
=================

Copyright (c) 1990 - 2023, University Corporation for Atmospheric
Research (UCAR), Boulder, Colorado, USA.  All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

1) If the software is modified to produce derivative works, such
modified software should be clearly marked, so as not to confuse it
with the version available from UCAR.

2) Redistributions of source code must retain the above copyright
notice, this list of conditions and the following disclaimer.

3) Redistributions in binary form must reproduce the above copyright
notice, this list of conditions and the following disclaimer in the
documentation and/or other materials provided with the distribution.

4) Neither the name of UCAR nor the names of its contributors, if any,
may be used to endorse or promote products derived from this software
without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## readers/nexrad_level2.py - Py-ART

Derived from Py-ART (Copyright (c) 2013, UChicago Argonne, LLC; BSD-3-Clause). The full
notice is kept at the top of that file.

## Objective analysis and ring overlay - written from published methods

`libgurt/src/oban.c` and `edit/oban.py` implement the Cressman (1959) and Barnes (1964) successive-correction schemes
(Koch et al. 1983) as used by Snyder & Bluestein (2014). The Fortran OBAN package was read to understand the method
and its parameters; no code was copied. `gui/ringgeom.py` re-implements ideas from the way SOLO3 (LROSE-solo3,
Copyright (c) 1990-2016 UCAR, BSD license) draws range rings and azimuth lines: arcs cut to the view, spokes from
the first ring, labels on one bearing. No SOLO3 source is included; GURT's own code is GPL-2.0-only.

## Azimuth-jiggle correction - written from a described idea

`libgurt/src/azjitter.c`, `edit/azjitter.py` and `azjitter_cli.py` implement a known idea: try azimuth shifts (clockwise sweeps
+d, counter-clockwise -d), sample adjacent sweeps on a common polar grid and minimize the area-weighted RMS difference. It was
written from a plain-language description (a manual page of TkRadar's `dorade_diff_magn`). No TkRadar source code (Open Software
License 2.1, not GPL-compatible) was read into or copied into GURT.

## Dual-Doppler synthesis (edit/dualdop.py)

Implemented from the standard two-radar geometry (the 2 x 2 solution for u and v from two radial velocities, and the
between-beam-angle limit). The OPAWS package by David Dowell, which a user supplied for reference, has no open-source license
text, so no code from it was copied or translated; only the general method, which is published, was used.

## OPAWS (not distributed)

OPAWS (D. Dowell et al.; `oban`, `dualdop`) has no license, so GURT does not include it. `edit/opaws_backend.py` (full build only) is GURT code
that writes the input files for the OPAWS programs, runs your own build of them as separate processes and reads their output; it contains
no OPAWS code. `tools/build_opaws.sh OPAWS_SOURCE_DIR` is GURT's build helper: it copies the source you supply to a temporary folder and
makes two compatibility edits there. The OPAWS and OBAN packages were read only to understand the method; nothing was copied or translated
from them (GURT's `edit/oban.py`, `libgurt/src/oban.c` and `edit/dualdop.py` are written from the published algorithms).

## solo3 / SOLO II command set (UCAR, LROSE BSD license)
The recipe op `header_value` follows the behavior of solo3's `header-value` command as described in its help text. It is
written independently in Python. No solo3 source code is included in GURT.

## Published methods implemented from the literature (no code copied)

These parts of GURT were written from the papers below; no source code from the authors or from other packages was
read into or copied into GURT. Citing them credits the ideas; it does not imply that the authors reviewed or endorse
GURT.

- **KDP** (`edit/kdp.py`): Wang, Y., and V. Chandrasekar, 2009: Algorithm for estimation of the specific differential
  phase. J. Atmos. Oceanic Technol., 26, 2565-2578.
- **Attenuation / differential-attenuation correction** (`edit/attenuation.py`): Bringi et al. 1990; Smyth and
  Illingworth 1998; Testud et al. 2000 (ZPHI); Bringi et al. 2001; Park et al. 2005; Gorgucci and Chandrasekar 2005;
  Snyder et al. 2010, as cited in that file.
- **Staggered-PRT velocity unfolding by unfolded-velocity matching and the 2-D false-dealias correction**
  (`libgurt/src/dealias.c`, `IQ_beta/uvm.py`): Cho, J. Y. N., 2005: Multi-PRI signal processing for the Terminal Doppler
  Weather Radar. Part II: Range-velocity ambiguity mitigation. J. Atmos. Oceanic Technol., 22; and Cho, J. Y. N., 2010:
  TDWR Build 2 signal processing, MIT Lincoln Laboratory Project Report ATC-363. The matching idea originates with Trunk
  and Brockett (1993), known to GURT only through Cho's description.
- **Global quality-guided velocity unwrapping** (`libgurt/src/unwrap.c`, `edit/unwrap.py`): the reliability-ordered region
  growing and the local roughness measure follow the general technique of two-dimensional phase unwrapping (Ghiglia, D. C.,
  and M. D. Pritt, 1998, Two-Dimensional Phase Unwrapping; Herraez, M. A., et al., 2002, Appl. Opt., 41, 7437-7444);
  Wuest, M., 2001, Dealiasing wind information from Doppler radar for operational use, ETH Zurich Diss. 14378, informed the
  decision to dealias globally and to treat disconnected regions separately. The variational method of that thesis is not
  implemented. scikit-image's `unwrap_phase` was used only as a comparison while testing and is not part of GURT.
- **Read but not implemented:** Zakia, I., and K. R. Suksmono, 2016, cross-spectrum Doppler unfolding for alternating H/V
  transmission (after Unal, 2004); Meymaris, G., 2009, spectral clutter filtering of split sequences (cited in ATC-363).
- **I/Q clutter filter** (`IQ_beta/clutter_filter.py`): follows Hubbert et al. (2025), as stated in that file.
- **Overlap handling** (`edit/overlap.py`, the `overlap` recipe step) is original to GURT; it is not based on a published method or another package.
- **Phase-coded (range-ambiguity) processing** (`IQ_beta/phasecode.py`), written from the descriptions, no code copied:
  Sachidananda, M., and D. S. Zrnic, 1999, "Systematic phase codes for resolving range overlaid signals in a Doppler
  weather radar," J. Atmos. Oceanic Technol., 16, 1351-1363 (SZ(n/M) code, notch filter, decoding algorithm and
  deconvolution); Cho, J. Y. N., 2003, "Evaluation of TDWR range-velocity ambiguity mitigation techniques," MIT Lincoln
  Laboratory Project Report ATC-310 (random-code processing); Doviak, R. J., and D. S. Zrnic, 1993, Doppler Radar and
  Weather Observations, 2nd ed. (pulse-pair moments); Hildebrand, P. H., and R. S. Sekhon, 1974, J. Appl. Meteor., 13,
  808-811 (spectral noise floor).
