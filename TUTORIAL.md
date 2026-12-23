# GURT tutorial

A walk through the things you'll do most: open data, look around, clean it up, change how it looks,
and get it back out. Nothing here needs the command line except the batch section at the end.

## Starting it

```
python main.py
```

or double-click `GURT.exe` if you built the Windows version (see [Building the .exe](#building-the-exe)).
If you set `GURT_NO_NATIVE=1` first, GURT skips the C library and uses the slower NumPy code, which is
handy when you're checking that a result doesn't depend on libgurt.

## Opening data

- **File > Open File…** (Ctrl+O) opens one volume.
- **File > Open Folder…** (Ctrl+D) opens every radar file in a folder, so you can step through them.

GURT reads CFRadial (.nc), DORADE sweepfiles, NEXRAD Level II (.ar2v and friends), ODIM HDF5,
UK Met Office files and GRIB2. It works out the format from the file itself, so the extension
doesn't matter.

Once something is loaded:

| keys | what they do |
|---|---|
| Left / Right | previous / next file in the folder |
| Up / Down | next / previous sweep (tilt) |
| Esc | cancel whatever tool is waiting for a click |
| Ctrl+Z / Ctrl+Y | undo / redo the last brush stroke |

## Looking around

- **Scroll wheel** zooms toward the mouse pointer.
- **Drag** pans (as long as the editor panel is on *Zoom / Pan*).
- **View > Reset zoom** (also in the right-click menu) puts the whole sweep back in view.
- **Hold Ctrl** while the pointer is over a radar panel to get a readout box next to it: the pointer's
  position (km east / north), range and azimuth, then the value of the field you are showing and of every other
  field at that gate. It disappears when you release Ctrl or leave the panel. (This replaces the old cursor line
  in the bottom status bar, which now only shows messages.)
- **Right-click** opens a menu with the colormap list, the editor panel, and the analysis tools that work
  on the point you clicked.
- **View > Set max range…** and **Set ring interval…** change how far out the display goes and how often
  the range rings are drawn. Range rings, azimuth lines and the + tick marks each have a checkbox in the
  same menu. The tick spacing follows your zoom unless you give it a fixed value.

### More than one panel

The **Layout** menu gives you 1, 2 or 4 panels, or any grid up to 4×4. Each panel has its own field and
colormap, so you can put reflectivity next to velocity. Zoom and pan stay locked together between panels.

## Colors

### Colormap and value range

Pick a colormap from the **Colormap** menu or the right-click menu. To change the field, the min/max
of the color scale, or the colormap for one panel, use **Open Param & Colors…** in the right-click menu.

### The Carbone colormaps

| name | what it is |
|---|---|
| **Carbone42** | GURT's default for reflectivity and velocity (it was called `gurt_ref` and `gurt_vel`, which were the same colors). Old names in saved layouts, recipes and scripts still work. |
| **Carbone17** | The 17-color banded table of SOLO II / SOLO3 (`carbone17`), exactly as in their `color_tables.h`. Each of the 17 bands is one solid color. |
| **Carbone17 (figure)** | The same 17 bands with the print colors of the El Reno photogrammetry / X-band figure, read off that figure's color bars. Duller than SOLO's table; the values are approximate. |

### Auxiliary tools, previews and the edit log

**Edit > Quality control > Auxiliary tools** (modeled on the LROSE solo3 editor) applies one of these to a field, to the current sweep or all sweeps,
optionally only inside the boundary drawn with the boundary tool:

| edit | what it does |
|---|---|
| Remove ring | deletes gates between a start and end range (blank end = to the end of the ray) |
| Remove surface | for airborne radars: deletes gates from where the beam reaches the ground outward. Needs the platform height above ground; does nothing for a ground radar |
| Remove storm motion | subtracts the radial part of a uniform motion (direction it moves FROM, speed) from velocity |
| Remove aircraft motion | adds the aircraft velocity (mod 2 x Nyquist) to velocity and refolds |
| GateFilter mask | deletes gates of the edited field where another field meets a condition |

**Preview** marks the gates the edit would delete in red before anything changes (the same marker Despeckle's preview uses);
tick **Live preview** to redo it as you change values. Edits that change values rather than delete them (storm and aircraft
motion) report the number of gates and the mean shift instead. Unfold has the same Preview button, marking the gates it would change.

**Clutter mask** (Edit > Quality control > Clutter mask (multi-condition)) is solo3's bad-flag approach with a preview. Add as many tests as you like
(`VEL between -1 and 1`, `WIDTH < 2`, `DBZ >= 35`, on any fields), choose AND (all must hold) or OR (any), pick the field(s) to
delete from, and press Preview to see the gates marked red. A gate where a tested field has no data never matches, so a missing
reflectivity does not delete a velocity gate. **Ground-clutter preset** fills in solo3's documented recipe (velocity within +/-1 m/s
AND reflectivity >= 35 dBZ, deleted from both). Applied to all sweeps without a boundary it is recorded as one `clutter_mask`
recipe step: `{"op": "clutter_mask", "field": "VEL", "also": ["DBZ"], "combine": "and", "conditions": [{"by": "VEL",
"condition": "between", "value": -1, "value2": 1}, {"by": "DBZ", "condition": ">=", "value": 35}]}`. Every field in `field`/`also`
is cleaned from the same mask, which is worked out before any of them changes.

**Unfold** now also takes a maximum number of + and - folds per gate (0 = unlimited) and a uniform reference wind
(direction it blows FROM, speed), which replaces the previous-sweep reference. Fold limits use the Python unfolder, not libgurt.

**Recipe steps.** An all-sweeps edit (not inside a boundary) is recorded as a recipe step, so it also runs from `gurt_cli.py run`:
`remove_ring` (start_km, end_km), `remove_surface` (altitude_m, beamwidth, gate_shift), `remove_storm_motion` (from_deg, speed),
`remove_aircraft_motion` (velocity, nyquist), and `unfold` with `max_pos_folds`, `max_neg_folds`, `reference: "wind"`, `wind_dir`,
`wind_speed`. `gurt_cli.py ops` lists them.

**Edit log.** Recipe > Show / Save / Clear edit log records every edit made in the session: whole-sweep tools with their
settings, and each brush stroke and boundary edit (mode, gate count, brush radius or boundary polygon). Brush and boundary edits depend on
where the gates are, so the log is a record of them, not something that can be replayed on another file.

### Per-field colors (Parameter and Colors window)

The Parameter and Colors window (after solo3's palette window) sets these for the displayed field:

| entry | what it does |
|---|---|
| Min / Max | ends of the color scale |
| Center / Increment | the same scale another way: Min = Center - Increment x colors / 2, Max = Min + Increment x colors. Editing either pair (press Enter or click away) recomputes the other. Colors is the Display-colors step count (solid blocks are the default), or 10 when smooth colors are chosen |
| Exceeded Color | gates below Min or above Max. Default is the Display-colors mask (`#DC3AFF`); type `none` to switch the mask off |
| Missing Data Color | gates with no data. `none` (default) leaves them clear so the background shows |
| Annotation Color | the colorbar's tick marks and numbers (not the data) |
| Emphasis Color, Min, Max | every gate whose value is between Emphasis Min and Max is painted the emphasis color, over the normal palette. Min >= Max (both 0) turns it off |
| Background Color | the same canvas color as Display colors |

Colors are `#RRGGBB`, a CSS name such as `hotpink`, or solo-style `gray70`. Exceeded, missing, emphasis and
annotation are kept per field and saved in `~/.gurt_fields.json`, loaded at startup; background is saved with the
Display colors.

### Background, rings, azimuth lines and ticks

**View > Display colors & lines…** opens a small window with four swatches:

| swatch | what it changes |
|---|---|
| Background | the canvas behind the radar data (and what shows through missing gates) |
| Range rings | the rings and their km labels |
| Azimuth lines | the spokes |
| Tick marks and labels | the + marks and the numbers along the edges |

Click a swatch, pick a color, and every panel updates straight away. The rings and azimuth lines are
drawn faint on purpose (about a fifth of full strength), so a bright color in the swatch looks softer on
screen. **Dark (default)** puts things back the way they were; **Light (for print)** gives a white
background with black lines. Your choices are saved in `.gurt_appearance.json` in your home folder and
come back next time.

Under the swatches, a **Lines** box sets the weight (0.5 to 8) and style (solid, dashed or dotted) for the
range rings and the azimuth lines separately. The dashes are sized from the maximum range, so they look
the same at any radar scale. Heavy weights depend on your graphics driver, and some only draw 1 px lines.

A **Color scale** box sets how data are colored. **Solid color blocks** is on by default: the palette is quantized into flat
steps (40 by default; 2 to 256), like the blocks on a colorbar in solo3 or DOW displays. Untick it for the smooth gradient. **Beyond-the-range mask** paints
gates outside the Min-Max range in one color (`#DC3AFF` by default) instead of the end color of the scale. A settings file saved before
solid blocks became the default is read as "no choice made", so it picks up the new default once; after that your choice is kept.

**File > Save Image…** (Ctrl+S) saves what you see, background color included.

## Cleaning data

Open the editor panel (**Edit > Open Editor Panel…**, or right-click). It has a *Mode* list:

| mode | use it for |
|---|---|
| Zoom / Pan | normal navigation, nothing is edited |
| Unfold Brush | fix aliased velocity by hand |
| Deglitch Brush | remove isolated bad gates |
| Gap Fill Brush | fill small holes from the surroundings |
| Delete Gates | remove gates outright |
| GateFilter Brush | remove gates by a field-based rule (needs PyQt5, see below) |

Pick a mode, set the brush radius in km, and drag over the data. Ctrl+Z undoes a stroke.

Rather than a round brush you can tick **Use boundary**, click points to draw a polygon, and press
**Enter** to apply the edit inside it. **Apply to Folder…** runs the same polygon and edit on every
file in the folder, and **Edit > Batch Boundary Edit (Folder)…** does the same thing from the menu.

Whole-sweep versions are under **Edit**: *Despeckle*, *Unfold / dealias*, *Deglitch*. There are also
*Azimuth correction (clock)* (drag the handle round a compass dial, or use the wheel/arrow keys, Shift = 0.1°; the radar updates live as the dial moves, *Keep* accepts it and *Cancel* restores the original; current or all sweeps; all-sweeps rotations are recorded as a `header_value corr-azimuth` recipe step), *Offset and Scale Product*, *Offset Elevations* and *Set Radar Location* for fixing metadata.

> GateFilter is the one tool that needs Qt. The packaged .exe leaves Qt out, so in the .exe that
> single tool won't open. Everything else works.

## Saving your work

### One-off exports

**Edit > Quality control** holds Despeckle, Unfold / dealias, Deglitch, GateFilter, Auxiliary tools and Clutter mask.

**Edit > Export CfRadial… / Export DORADE sweepfiles… / Export NEXRAD (Msg31)…** each ask for a folder
and a scope: the current sweep, the whole current volume, or every loaded file.

### Export settings and Ctrl+E

If you export the same way over and over, set it once:

1. **Edit > Export Settings…**
2. Tick the formats you want (NEXRAD .ar2v, CfRadial .nc, DORADE sweepfiles). Any mix works.
3. Choose the output folder and the scope.
4. **Save**, or **Save & export now**.

After that, **Ctrl+E** writes every ticked format in one go and shows a single summary. If nothing is
set up yet, Ctrl+E just opens the settings window. The settings are remembered in
`.gurt_export_settings.json` in your home folder.

Files with the same name are overwritten, so use a fresh folder if you want to keep an earlier export.

## The command prompt

**File > Command prompt…** opens a small console inside GURT, styled like the Windows Command Prompt:
you type right after the prompt, which shows the current folder. It has two modes.

- **Command mode** (the default) runs the same commands as `gurt_cli.py` without leaving the program, and it
  works in the packaged .exe too:
  ```
  ops
  validate my_recipe.json
  run my_recipe.json C:\data\in -o C:\data\out -j 4
  tormodel params.txt --maxgrid --swath -o 25mtornado.txt
  ```
  `cd`, `dir` (or `ls`), `pwd`, `cls` (or `clear`), `help` and `exit` are built in. Quote paths with spaces.
  Up and Down recall earlier commands. A long `run` keeps going in the background and shows a `[12/90]` counter;
  press **Ctrl+C** (with no text selected) to stop it.
- **Python mode:** type `python` and the prompt becomes `>>>`. Lines run one at a time with `app` (the
  GURT window), `volume` (what's loaded), `sweep` (the sweep on screen) and `np` available, for example
  `sweep.fields.keys()` or `volume.latitude`. It runs on the GUI thread, so a slow line freezes the window
  until it finishes. `exit()` takes you back to command mode.

`cd` changes the folder for the whole program, which is also where relative paths in recipes are read from.

## Batch processing (recipes)

Everything you do in the editor can be recorded and replayed over a folder:

1. **Recipe > Record applied steps** (tick it), then do your edits as usual.
2. **Recipe > Show recipe…** to check what was recorded, **Save recipe…** to write the JSON file.
3. Run it from a terminal, or from File > Command prompt…:
   ```
   python gurt_cli.py run my_recipe.json IN_DIR -o OUT_DIR
   ```

`examples/` has a few recipes to start from, and [RECIPES.md](RECIPES.md) lists every step you can use.
Add `-j 4` to the run command to use four worker processes on a big folder.

## Range rings, azimuth lines and radius rings

The PPI overlay follows the SOLO3 way of drawing range rings and azimuth lines. Rings are drawn only where they are
in the view, with facets sized in screen pixels, so they stay round at any zoom. Azimuth lines start at the first
range ring (View > "Azimuth lines start at first ring", on by default; turn it off for lines from the radar).
Ring labels sit on one bearing and, by default, follow the far corner of the view so they stay on screen; View >
"Range ring labels" chooses automatic, a fixed azimuth, or none. Labels are thinned to stay readable at any zoom
and have a decimal only when the ring interval is under 3 km. "Set azimuth label radius" puts the azimuth number on each
line at that radius (0 = none). The circles of the axisymmetric analysis use the same code: dashes are sized in
pixels, they are cut to the view, and the radius labels follow the view.

## Objective analysis

Edit > "Objective analysis (Barnes / Cressman)…" analyzes one field of the current sweep onto a fine grid and
adds the result as `<field>_OBAN` (the Snyder & Bluestein 2014 method; kappa 0.0097 km², gamma 0.3, 15 m are the
paper's values). Tick "only the part of the sweep in the current view": a fine grid over the whole sweep is too
large. Averaging scans and filling in times between scans is done from the command line (see RECIPES.md).
Edit > "Plot objective analysis output…" plots the result files that command writes (peaks and couplet against time, panels, a map). With `--radar2` (two radars, dual-Doppler: see RECIPES.md), `--retrieve tangential` or `--retrieve variational` (streamfunction and velocity potential fitted to the radial velocity, after Xu, Wei and Nai 2014; it fills the strip along the beam that the tangential retrieval leaves empty) the run also writes U and V wind stacks; `--plots` draws them as arrows (or barbs with `--vectors barb`) on the maps, and Analysis > "Wind vectors on PPI: load U / V…" draws them on the PPI canvas itself.

From the command line, `--retrieve tangential` also gives a wind speed estimate from the one radar (translation plus a tangential
vortex about the track), only the vortex region is carried with the motion (`--follow-km`, so animations do not drift), and a
`_maxwind.csv` lists the highest instantaneous and 1/2/3/5-second mean wind. See RECIPES.md.

From the command line, `azjitter` estimates the azimuth error that alternates between clockwise and counter-clockwise sweeps
of a volume and can write corrected sweep files (see RECIPES.md, "Azimuth jiggle between sweeps").

## Analysis tools (full release)

These live in the **Analysis** menu. Each one works on the sweep you're looking at.

- **Axisymmetric patch:** choose *pick center on PPI…* and click a vortex. A results window shows a
  table of velocities, circulation and pressure deficit, with the F and EF equivalents colored the usual
  way (EF0 teal through EF5 purple). Those ratings are an *equivalent intensity from the Doppler wind*, not
  a damage rating. Tabs underneath list the ring-by-ring profile; *Save ring profile CSV…* exports it.
- **Ring-fit quality, outliers and spacing:** the ring table now shows, for every ring, the ring width, how many gates were
  used and rejected, the fit's RMS residual (m/s), the standard error of Vt (*+/-Vt*) and the coverage (share of the circle,
  in 10-degree sectors, that holds data). A ring with low coverage or a large RMS should not be trusted. In *Axisymmetric
  patch settings…* (section *Ring fit*): *Outlier handling* is **none** (plain DREADER least squares), **trim** (drop gates
  more than 3 robust sigmas from the fit and refit) or **huber** (down-weight them). *Ring spacing* is **native** (width
  from the beam geometry, as DREADER), **resolution** (at least the beam width at the vortex's range) or **adaptive** (a ring
  widens, up to 4x, until it holds about 40 gates over 60% of the circle). *Drop rings covering less* removes thin rings.
  The defaults (none, native, 0) reproduce DREADER exactly; the CSV carries the same quality columns.
- **VAD analysis (from DREADER's `-vad`):** *Analysis > VAD analysis…* fits harmonics of the velocity around range rings
  centered on the radar, on the field of the active panel. Per ring it reports the mean wind (speed, direction it blows
  from, u, v), divergence and deformation with its axis of dilatation, the fit RMS, and the amplitude of each harmonic (CSV).
  Use it on a full-circle PPI of a clear-air or stratiform region; vertical vorticity cannot be had from one ring. A ring
  with a hole in the azimuth coverage wider than *Largest gap* (default 120 deg) is skipped; on a sector scan raise the gap
  and use 1-2 harmonics. No fall-speed correction is applied.
  The window opens on a **Plots** tab that redraws after every run (and when you resize it): wind speed and direction, u and v,
  divergence, deformation with its axis, the amplitude of each harmonic, and fit RMS with the largest azimuth gap. *Plot a VAD
  CSV…* draws a CSV saved earlier, and *Save plot…* writes a PNG. The *Table* tab holds the numbers.
- **Cross-sections:** radial (click a ray) or angular (click an arc center) slices through a feature.
- **Vortex tracking:** draw a search box around a vortex, and GURT follows it through the folder.
- **Which field is tracked:** detection and tracking run on the viewed field if it is a velocity field (names starting VEL, VE, VU, VR, V, VG, VADJ, VG_ADJ, VG-edit and so on), otherwise on the first velocity field in the sweep. To force one, type its name in *Field to track on* in the settings. The results window title and the CSV `Field` column show which field was used.
- **Manual vortex tracking:** *Analysis > Vortex tracking: manual mode (click each frame)…* opens a small
  window with **Start**, **Stop + analyze**, **Skip frame** and **Undo last**. After Start, left-click the center of the
  vortex on each frame. GURT fits it with the same rule as the axisymmetric patch (extreme gates inside the fit
  circle, radius set under *Vortex detection / tracking settings…*, default 1 km), records the detection, and moves
  to the next sweep (then the next file). Clicking the same frame again replaces its detection. Skip frame moves on
  without one, Undo removes the last click and steps back. Stop sorts the clicks by time, tracks them, builds the
  wind swath (half-width around each click: "Swath half-width", default 1.5 km) and opens the usual results window. It also gets the Vgmax columns and the RMW / Vp plot.
  **Two-click mode:** in the settings, set *How each frame is picked* to *Two clicks (inbound + outbound gate)*. Then each frame takes two clicks, on the inbound and the outbound gate you want the fit around (either order; the first click shows a cyan marker, right-click, Esc or Undo drops it). The vortex center is the midpoint of the two gates and the RMW is half their separation, so the fit is exactly the gates you chose (the VADJ / VG_ADJ aspect correction uses them too). The two gates must be one negative and one positive velocity.
  Click at least 4 frames so the track translation speed can be computed. Turn off "Advance to the next frame after
  each click" in the settings to step through the frames yourself.
  *Vortex detection + tracking: all vortices, folder…* does it for every couplet it finds.
- **Tornado wind model (tormodel):** builds a wind field and damage swath from tracked detections.
  See [TORMODEL.md](TORMODEL.md).

### Tornado loads, ASCE 7-22 Chapter 32 (full release)

*Analysis > Tornado loads (ASCE 7-22 Chapter 32)…* (or `asce7` in the command prompt) turns a tornado speed V_T into design
pressures: the velocity pressure q = 0.613·K_zTor·K_e·V_T², then p_T = q·G_T·K_dT·K_vT·C_p − q_i·(GC_piT) for the main
wind force resisting system (Eq. 32.15-1), the components-and-cladding forms (32.17-1, 32.17-2), forces on other
structures (32.16-1, 32.16-2) and the "is tornado design required" test of Figure 32.1-2. The factor tables 32.6-1, 32.10-1,
32.13-1 and 32.14-1 are built in; both internal-pressure cases are evaluated and the governing one is reported.

Give the building length L (along the wind), width B and roof angle and it works out every surface at once with the Chapter 27
external pressure coefficients of Figure 27.3-1 (windward / leeward / side walls, windward and leeward roofs, low-slope roof zones),
both internal-pressure cases each. The module also holds the arched-roof, parapet, overhang and open-building (C_N, Figures
27.3-4 to 27.3-7) coefficients and the Chapter 31 wind-tunnel lower limits (80% / 50% of the Chapter 27 values) as functions
(`asce7_ch27.py`); they were transcribed from page images, so check any value you rely on against the standard.

You supply what the standard takes from elsewhere: for a single element the coefficient itself (C_p, GC_p, C_f; C&C and
other-structure coefficients are from Chapters 28-30, not included), V_T, and optionally the ground elevation, G_T, the roof zone and the basic wind speed. *Use peak Vgmax from vortex run* fills
V_T from a tracking run, but V_T in the standard is a 3-s gust at 10 m, while a radar Vgmax is a shorter average that is not
corrected for height, so treat that as "the load if this wind were the design speed", not a code design load. Example:
`asce7 --vt-mph 134 --cp -0.9 --surface roof --gcp -1.8 --cc-surface roof --zone 1 --slope 5`.
Not included: the hazard maps / return-period speeds, domes, the Figure 27.3-8 load cases, Chapters 28-30, and the draft ASCE 27-83 wind-speed
estimation standard (its text is not public yet).

### Vgmax, fitted RMW and the time-series plot (full release)

- **Wurman 2021 column.** The axisymmetric table has a fifth column, *Wurman 2021*: the velocity extrema are
  multiplied by 1/(1 - 0.48 B/Xd), capped at 1.086 (B = beam width at the vortex, Xd = couplet diameter), and
  Vgmax = Vda + Vp(1 - cos θ), where Vda is the larger adjusted extremum, Vp the storm motion (Axisymmetric
  settings) and θ the angle between the motion and the beam toward the vortex. θ is folded to 0-90° by default;
  *Vortex settings > Vgmax: fold theta* switches to the formula literally as printed (it can then add up to 2 Vp).
- **Fitted RMW.** Every detection carries an RMW fitted the same way the axisymmetric patch fits it: inside a circle
  around the detection center (*Vortex settings > RMW fit patch radius*, default 1 km, the same as the axisymmetric
  patch's radius), the inbound extreme is the most negative gate and the outbound extreme the most positive one, and the
  circle through those two gates (center at their midpoint) gives diameter and RMW = half of it. A detection's fit and an
  axisymmetric patch run with the same center and radius therefore agree exactly. Like the patch, it follows single
  extreme gates, so strong noise can move them. Keep this radius equal to the one in the Axisymmetric settings to compare the two.
  CSV columns: FitRMW, FitDiameter, AspectCorrW21, AdjDeltaV, Vda, Vp, Theta, Vgmax.
- **RMW / Vp / Vgmax plot.** In the Vortex detection window choose *Plot > RMW / Vp / Vgmax*: Vgmax and dV on
  top; RMW, Vp and AR underneath, against UTC time. AR is the resolution aspect ratio 2·RMW / beam width (Wurman et al.'s "Tier 1" means AR ≥ 4); stretches
  where AR < 4 are shaded *Poorly Resolved*. The lines are rolling medians (window in *Vortex settings*, default 60 s) over faint dots for each scan, and a menu picks the longest track or all tracks. Vp needs a track (box tracking, or all-vortices tracking), otherwise it is 0.
- **Swath.** The box-track wind swath now maps Vgmax by default (smoothed |V| times the sweep's aspect factor, plus
  Vp(1 - |cos θ|) weighted by how close the cell is to the peak); pick *Swath product > Velocity magnitude* in the
  settings for the old plain product. The swath field is called `VGMAX_SWATH`, exports are labeled `pr vgmax`.
- **tormodel export.** *Export tormodel params* has a box, on by default, that uses the fitted RMW as radius and half
  the aspect-adjusted dV as maximum wind, so the model's maxgrid swath is a Vgmax estimate.
  The model adds the track's own motion to the tangential wind, so its peak is `maxtan` + the speed of the smoothed track.
  With *Make the model's peak wind equal the (smoothed) Vgmax* (on by default) `maxtan` = smoothed Vgmax - that track speed
  (kept within 0.5-1.6 x dV/2), so the swath peak follows the Vgmax of the track graph; the graph's Vp panel also shows the
  track speed tormodel uses (dotted black) next to the DREADER Vp.


**VADJ and VG_ADJ fields.** After a box track or a manual track, every tracked sweep also gets two plottable fields
(pick them in the field dropdown). Run them on the dealiased, despeckled velocity you want to use. Inside that sweep's
box (or manual click window):
- **VADJ** = V x the aspect-ratio factor (signed; Wurman 2021 by default, or DREADER's, chosen in the settings). It is
  the axisymmetric table's "Corrected" value gate by gate, at beam height.
- **VG_ADJ** = the ground-relative version, built one of two ways ("VG_ADJ is built as" in the settings):
  - *Alexander / DREADER (signed, the default).* VG_ADJ = VADJ + Vp sin(beta - az), the part of the vortex motion that
    is across the beam (beta = direction the vortex moves toward, az = the gate's beam azimuth; Alexander 2010, eq.
    3.11, the same convention as the axisymmetric patch's "Ground" columns). The term is scaled by how close the gate's
    |VADJ| is to the vortex peak, so weak gates are barely touched. The result keeps the sign of the velocity, so it plots
    on the normal velocity palette next to VEL: the side that rotates with the motion strengthens, the other weakens.
  - *Wurman 2021 (magnitude).* |VADJ| + Vp (1 - cos theta) with the same peak weighting, with no sign.
- **Optional height scale.** Alexander found the peak-wind profile below roughly 100 m nearly flat, so by default
  nothing is done ("Height scale: wind-speed profile exponent" = 0). Set the exponent above 0 to scale VG_ADJ's
  vortex winds from each gate's beam height z down to the floor height with (floor / z) ^ exponent (floor = "gates at or
  below this beam height are left alone", default 100 m). The exponent is your assumption: there is no universal value,
  and tornado profiles can peak above the surface. VADJ is never height-scaled, and the translation term is not either.
  Beam height is above the radar, not above the ground.
Gates outside the window or with no data are masked, so you can despeckle, threshold or export them like any other
field. To cover the whole sweep instead, set "VADJ / VG_ADJ cover" to *Whole sweep (tapered)*: every gate with data is
kept, the correction is full inside the window and fades out linearly over "fade the correction out over (km)" (default
3 km), so the far field is the plain velocity. They are at beam height unless you set the exponent, and Vp needs at
least 4 tracked frames (one elevation counts as a single layer). Turn the fields off with "Also add VADJ / VG_ADJ fields
to each tracked sweep". (VG_ADJ was called VGMAX in an earlier build and was the Wurman 2021 magnitude.)
The same calculation is available to batch runs as the `vortex_adjust` recipe step, fed by the CSV you save from the
results window (see RECIPES.md).
## Time-height plots of the couplet (dV and vorticity)

**Tracking one tilt, getting every tilt.** Vortex tracking (box or manual) now moves to the next file at the *same sweep* instead of stepping
up through every tilt of every volume (Settings > BOX TRACKING: "Next file at the same sweep"). It then fills in the other tilts of each
volume by itself ("Then fill the other tilts of each volume automatically"): for each tilt it searches a box placed where the tracked vortex
should be at that tilt's time, shifted by how far the vortex leaned on the tilt before it, going up and down from the tracked tilt. A chain
stops after *Max consecutive missed sweeps* tilts with no detection, so the column ends at the top of the vortex. A volume that has no tilt at the tracked elevation (for example a volume that starts at 2.5 degrees) is searched from its lowest tilt upward, starting where the track says the vortex should be. Filled detections are
marked `column_fill`. Manual mode fills in the same way when you press Stop + analyze. Both settings are on by default; turn the first
off to get the old behavior (every tilt walked in turn).

After tracking a vortex through a folder (**Analysis > Vortex tracking: draw search box...**, which detects the couplet in every
elevation of every volume), open **Analysis > Vortex time-height plots**, or choose **Time-height** or **Height profiles** in the
vortex window's *Plot* menu. They follow Alexander and Wurman (2005, MWR 133, 72-96), Figs. 17 and 18:

* **dV** is the peak outbound minus inbound velocity across the couplet; **vorticity** is 2 dV divided by the distance between those peaks
  (the paper's axisymmetric vertical vorticity). Every detection is one point at its time and its beam-center height.
* **Time-height** draws contours of both in time (minutes after a reference time) and height AGL with a dot at every observation. Contours
  are not drawn across a hole in the data (default: more than 5 minutes or 1500 m between neighbors).
* **Height profiles** plots each quantity against height, one symbol per time period (15 minutes by default), with a least-squares line per
  period for dV.
* **Time-height options...** sets the reference time (UTC HHMM; blank picks the 5-minute mark before the first detection), the radar height above
  ground (height AGL = beam height + this), the smallest couplet diameter to plot (default 100 m: peaks only a gate or two apart are noise and make 2 dV / d meaningless), Lines or Filled contours, the gap limits, the contour levels, and the period length.
  **Save time-height CSV...** writes one row per detection (time, height, range, elevation, dV, diameter, vorticity).

The beam height uses the standard 4/3-earth model, so it is the center of the beam, not the true height of the vortex. A point is only as good
as the detection: check the tracks on the radar view first, and use *Longest track* so a stray detection does not enter the plot.

## Building the .exe

On Windows, from a Miniforge Prompt in the GURTv4 folder:

```
build_windows.bat
```

The first run sets up a clean `gurtbuild` environment and installs what GURT needs, then builds
`dist\GURT\GURT.exe`. Copy the whole `dist\GURT` folder to share it, not just the exe. To give it your
own icon, put a `gurt.ico` next to the .bat first. If it prints a missing-module error when you launch it,
install that package into `gurtbuild` and run the .bat again.

## When something goes wrong

- **"netCDF4 is required…" or another import error in the .exe:** the box now includes the reason Python
  gave. Usually it's a package missing from the build environment.
- **A file won't open:** check the console for a line starting `Could not read`. Send that, plus the
  file format, if you're asking for help.
- **Things are slow:** libgurt (the C library) may not have loaded. On Windows it's
  `libgurt/prebuilt/windows-x64/gurtii.dll`; on Linux or macOS build it once (see `libgurt/`). Without it GURT falls
  back to NumPy, and tormodel swaths in particular take much longer.


## View presets

**View → View presets** saves the look of the display under a name and recalls it later: the panel layout, each
panel's field, color limits and colormap, the range-ring and azimuth settings (max range, intervals, labels,
ticks), and the zoom. Use *Save current view as…*, then pick the name from the same menu to restore it. If a saved
field is not in the volume you have open, that panel keeps its current field and you are told which were skipped.
*Delete*, *Export* (one preset to a `.json` file) and *Import from file…* let you share presets. They are stored in
`~/.gurt_view_presets.json`.

## Taste Test Widget

**Analysis → Taste Test Widget…** opens a read-only probe. While it is open, **Ctrl+click** a spot on the radar:

- the window lists the value of each field on screen at that gate (tick *All fields in the file* for every field);
- set a **Region radius** (km) to also get n, mean, median, min, max, standard deviation and the 10th / 90th
  percentiles over a disc around the click (0 = the gate only; gates with no data are ignored);
- two plots show the chosen field **along the ray** and **across azimuth** (set the half-width in degrees), with
  the clicked gate marked.

*Re-taste* repeats the sample after you change a setting, the sweep, or the field shown. *Copy* puts the table on
the clipboard and *Save CSV…* writes it. The readout itself never edits anything.

**Select a bin on the radar.** **Double-click** any panel to select the bin (gate) under the cursor: it gets a **black box**
(with a thin white halo so it shows on dark colors) on every panel, and the status line gives its ray, gate, azimuth and
range. The selection never edits anything. With the Taste Test Widget open it also probes that bin, and its
**Force-unfold selected bin** button applies the force-unfold below to it. **Esc** clears the box (after canceling any
boundary in progress); it is hidden on other sweeps and a double-click outside the data clears it.

**Force-unfold a bin.** The two profile plots are clickable: **double-click a point** (a gate in the along-ray plot, a
ray in the across-azimuth plot) to force-unfold that gate in the profile field. In *Direction* **auto** the gate moves by
whole multiples of 2 x Nyquist (up to *Max steps*) to match the median of the gates around it, leaving the gate itself
out; if it already agrees, nothing changes and the status line says so. **+2N** or **-2N** forces exactly one step up or
down whatever the surroundings say. *Nyquist* is taken from this box, else the Editor panel, else the file; type one for
data whose file value is wrong (dual-PRF V1, for instance). Forced bins get an orange square in the plots. Every
double-click is one undo step (Ctrl+Z, or *Undo last*) and, when recording is on, one Cookbook step (`region_edit`,
unfold toward the new value, around that gate), so it can be replayed on other sweeps by position.


## Cookbook and Suggest fixes

**Recipe → Cookbook…** lists the steps from your session in order: the recipe steps the tools record, hand-drawn
boundary edits (delete and unfold boundaries are recorded by position as `region_edit` steps) and any fixes you accept
from *Suggest fixes*. Double-click a step to switch it off or on, move it, remove it, undo / redo, **Save Cookbook…**
(an ordinary GURT recipe, so `gurt_cli.py run` replays it over a folder), **Load Cookbook…**, or **Cook on this
volume** to run the switched-on steps on the open volume (you can undo it). Brush strokes and deglitch / gap-fill
boundary edits are not replayable by position and stay in the edit log only. Undo does not remove a step from the
Cookbook; use *Remove* for that.

**Recipe → Suggest fixes…** scans the current sweep and field and lists small regions where a filter would change
the data, with a confidence score. Select a line and press *Show* to zoom to it and circle it, double-click to tick or
untick, and *Accept ticked* applies the ticked ones (one undo step) and records them in the Cookbook. Nothing changes
until you accept. For a velocity field you choose the unfold method: **Neighbor regions (2-D)** (decides from
touching gates, no chain down the ray) or **Along the ray (Bargen-Brown)**. Isolated speckle is always suggested too.
Confidence is, for unfolds, how much smaller the average jump between touching gates around the region becomes, and,
for speckle, how isolated the gates were.

## Palette-file colormaps (PPIscope reflectivity, PPIScope Velocity, carbone-z, oucarbone)

Four colormaps built from `.pal` palette files ship in `gui/palettes/` and appear in the color menu and the field dialog's *Color Palette* list as **PPIscope reflectivity** (0-75), **PPIScope Velocity** (0-64), **carbone-z** (a Carbone velocity-style palette, -50 to 50) and **oucarbone** (Carbone reflectivity, -30 to 80 dBZ). The palette reader also accepts `Color4` rows (the alpha is ignored) and rows with two colors, which blend from the first color at that value to the second color at the next entry. They keep their own color blocks, so the *solid steps* setting leaves them alone. Their colors belong to a fixed value range, so choosing one sets the panel's Min and Max to that range. To add another, put a SolidColor / Color style `.pal` file in `gui/palettes/` and list it in `PAL_FILES` in `gui/pal_cmaps.py`.

## Dual-Doppler winds (U, V) from two sweeps

`edit/dualdoppler.py` (not in the menus yet) synthesizes the horizontal wind from one PPI sweep of each of two radars
whose volumes carry latitude and longitude:

```python
from gurt_core import load_radar_file
from edit import dualdoppler as dd
a, b = load_radar_file("radarA_sweep"), load_radar_file("radarB_sweep")
r = dd.dual_doppler(a, b, "VE-edit", "VE-edit", dx_km=0.1, min_cross_deg=30.0)   # r["u"], r["v"], r["speed"], ...
dd.dd_to_netcdf(r, "dualdoppler.nc")
```

Radial velocities are averaged into a common Cartesian grid (origin = the first radar), then the two radial equations are
solved in each cell. Cells where the beams cross at less than `min_cross_deg` (this includes the strip between the radars)
are masked; `r["amplification"]` is the factor from radial-velocity error to wind error. The vertical motion and fall
speed are taken as zero and the sweeps are treated as simultaneous and at the same height, so use low, near-simultaneous
sweeps and check `r["elev_a"]` against `r["elev_b"]`. Use unfolded velocities.

### Moving radars: Remove platform motion
A radar on a truck, ship or aircraft measures velocity relative to itself, so every stationary target (ground, trees,
buildings) appears to move toward it at the platform velocity's component along the beam. The edit **Remove platform
motion (moving radar)** (Solo-style edits menu, and the `remove_platform_motion` recipe op) adds that component back
to every gate, **ray by ray**, and refolds into the Nyquist interval. It assumes azimuth and elevation are already
earth-relative (ground-oriented), as in DORADE files written for a moving radar.

Where the velocity comes from:
- **file**: the navigation (ASIB) block of the DORADE file (east / north / vertical velocity, read per ray). GURT keeps it
  when it loads the file and writes it back out when the DORADE writer includes platform blocks.
- **constant**: a speed and a course (direction of travel, degrees clockwise from north).
- **csv**: a navigation file with a time column in Unix seconds and either `ve`/`vn` (east/north m/s), `speed` +
  `course`, or `lat` + `lon` (velocity from position differences). It is interpolated to each ray's time; the
  *time offset* entry shifts it if the GPS clock and the radar clock disagree. A file that does not cover the sweep is refused.
- **clutter**: no navigation at all. GURT finds the (ve, vn) that makes the near-range echo (0.3-3 km) read zero, using
  a fold-aware fit, and reports the speed, course and how much of the near range agrees. This assumes the nearest gates
  are mostly stationary ground clutter, and it gives one velocity for the whole sweep.

The preview line shows a **clutter check**: the median near-range velocity after the correction, the share of rays within
2 m/s of zero, and the *leftover* ve / vn error. If the leftover is not about zero, add it to your navigation (or shift the
time offset) and look again. Ground clutter on zero is the proof the correction is right. Correct first, then unfold.

Recipe example: `{"op": "remove_platform_motion", "field": "VEL", "out": "VEL_G", "source": "csv", "nav": "truck_gps.csv", "time_offset_s": 0.0}`
(other parameters: `speed`, `course_deg`, `nyquist`, `scale`, `vertical`, `refold`, `clutter_rmax_km`).

**Stationary check.** With the *clutter* source GURT first asks whether the radar is moving at all. Ground clutter reads
0 m/s in every direction when the radar is still, so a still radar shows a sharp spike at 0 m/s in the near-range echo, and a
moving radar's real motion, once removed, creates one. A fitted motion that creates no such spike is not accepted. The
thresholds were set on fifteen sweeps (DOW3 and DOW7high), so on echo that is mostly weather the call is a judgment: read the
reported figures. `"check_motion": false` forces the correction from the raw fit.

**Borrowing between sweeps (load several sweeps of one volume).** With the *clutter* source GURT judges every sweep of
the volume by its own echo and sorts it into one of three groups:
- **moving**: a fitted motion that, once removed, makes stationary clutter pile up in a new sharp spike at 0 m/s. The sweep
  uses its own velocity.
- **stationary**: a sharp spike of near-range echo already at 0 m/s (about ten or more times the surrounding bins) and no motion
  improves on it. The sweep is left unchanged.
- **unverified**: neither, for example a sweep with only noise or only weather near the radar. Weather echo can fit a motion
  just as well as clutter does, so GURT does not trust a fit that makes no spike.

An unverified sweep **borrows** the velocity of the nearest verified sweeps within `borrow_max_gap_s` seconds (default 30). With a
verified sweep on each side the velocity is interpolated in time, ray by ray; with one side, that sweep's velocity is used.
If the two neighbors disagree by more than 5 m/s, or none is within reach, nothing is removed. The preview line and the recipe
run say which, and from which sweep. Borrowing assumes the platform's motion changes little within the gap, so keep the gap small
if the radar stops and starts. `"borrow": false` turns it off.



## Faster display (polar texture)

PPI sweeps are drawn from a texture, beam by beam: the sweep's values go to the GPU once, each ray is one thin triangle
from the radar outward with its edges on the ray's azimuth edges, and a shader finds the gate from the range, so changing
field, color map or limits, and painting with the brush, no longer rebuild two triangles per gate. It looks the same as the old mesh (nearest gate, the same colors, exceeded and emphasis colors,
missing-data color, uneven ray spacing, sector scans).

- Sweeps it cannot draw use the old mesh automatically: RHI scans, azimuths in random order, ranges that do not
  increase, or more than 8192 rays or gates. If the graphics driver rejects float textures, GURT drops back to the mesh.
- `GURT_RENDER=mesh` forces the old mesh everywhere (for comparing, or on a driver with problems).
- `GURT_TEX_MODE=pixel` draws the texture the older way, as one quad whose shader works out the ray and the gate for every pixel. The two modes draw the same picture; beam by beam is the default because the shader no longer searches for the ray.
- It is separate from the C DORADE parser, which is on by default when libgurt is built (`GURT_NATIVE_DORADE=0` turns it off).
- The shader finds each pixel's gate (and, in pixel mode, its ray) from a small lookup table plus a few steps, and keeps the full binary search
  for the odd sweep whose rays are too clustered for the table (some dense DOW sweeps). The result is the same either
  way. `GURT_TEX_LUT=0` forces the binary search.
- **Raster mode (after SoloII).** `GURT_RENDER=raster` draws the same sweeps from an image the size of the view that is
  filled on the CPU, the way SoloII does: one pixel-to-gate map for the current view (libgurt builds it in a few
  milliseconds; numpy does it if libgurt is missing) and a palette pass that turns gate values into colors. Changing the
  field, color map or limits redoes only the palette pass; zooming, panning or resizing refills the image a moment after
  the view stops moving. It needs no float textures or shaders from the graphics driver, so it is a fallback for odd
  OpenGL drivers. The picture matches the GPU shader pixel for pixel (apart from a handful of pixels on exact gate
  boundaries). On a machine with a real GPU the default shader is faster; this mode is not the default. **Help >
  Acceleration status** shows which renderer each panel uses.
- **Next-file prefetch.** After a file is on screen, GURT reads the next one in the direction you are stepping on a
  background thread, so the next step only has to draw. A prefetched file is used only if its size and modification time
  have not changed; files over 600 MB are not prefetched. `GURT_PREFETCH=0` turns it off. **Help > Acceleration status**
  shows how many files were used from the prefetch.

## More plots of the tracked vortex

The vortex window's **Plot** menu has nine more plots of the track, after the time-height ones. The first five use only the
stored detections; the next four read the radar files again (once, then cached) and need the files to still be where they were.

| Plot | What it shows |
|---|---|
| Lean with height | Offset of the couplet center on each tilt from the lowest tilt, east and north against height, and seen from above |
| Size (diameter, RMW) | Couplet diameter and RMW as time-height plots |
| Intensity by height band | dV, vorticity and Vgmax against time, one line per height band (Options: band edges, default 0,200,500,1000 m) |
| Track map | The lowest-tilt path colored by dV, Vgmax or vorticity, with translation speed and direction against time |
| Column summary | Per volume: column mean (ground to the "column mean up to" height) and maximum of dV and vorticity, the height of the dV maximum, and the depth where vorticity stays above half its maximum |
| Wind profiles | Azimuthally averaged tangential wind against radius, lowest tilt of each volume and every tilt of the strongest volume |
| Cross-sections | Vertical slices along the beam through the vortex, a gallery of volumes |
| Echo hole and dual-pol | Echo-hole depth and radius as time-height plots, and center reflectivity, ZDR and correlation coefficient against time |
| Vorticity methods | 2dV/d from the couplet against 2Vt/RMW from the wind profile, and the circulation at twice the profile RMW |

How the wind-profile numbers are made: around the couplet center each ring of gates is fitted with
Vr / cos(el) = Vt (t.b) + Vrad (r.b) + C, where b is the horizontal beam direction, t the counter-clockwise tangential and r the
outward direction. C absorbs a uniform wind and the vortex motion along the beam. A ring needs at least 8 gates covering at least
120 degrees. This is a wavenumber-0 fit in the spirit of GBVTD without its corrections; with a vortex only a few gates wide
treat it as an estimate. Vt is positive for a cyclone (an anticyclone is flipped). The peak is Vt max at radius RMW (profile),
vorticity 2Vt/RMW, and circulation 2 pi r Vt at twice that radius. The echo hole is the drop of the ring-mean reflectivity at the
center below the ring maximum between half and three RMW; its radius is where the profile reaches half the depth, and it is
reported only when the depth is at least 3 dB. ZDR and correlation coefficient are averaged inside the RMW. Fields are found by
name (DZ, DBZ, DBZH, REF...; ZDR; RHOHV, RHO, PHV...); when a file has none, that panel says so.

"Save derived CSV..." writes every detection with these values. The Time-height options dialog sets the bands, column height,
track-map color, the wind-profile radius limit, the cross-section field and width, and how many volumes the gallery shows.
