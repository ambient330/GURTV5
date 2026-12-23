@echo off
rem Builds dist\GURT\GURT.exe from this folder.
rem Run it from any prompt (PowerShell, cmd, Anaconda Prompt). If "conda" is not on PATH it looks for
rem Anaconda / Miniconda / Miniforge in the usual install folders, or set CONDA_ROOT to your install first.
rem It makes a clean environment called gurtbuild the first time, installs everything GURT needs, then runs PyInstaller.
rem Put a gurt.ico next to this file if you want a custom exe icon.

setlocal
cd /d "%~dp0"

rem ---- find conda ----
where conda >nul 2>nul
if not errorlevel 1 goto :have_conda
set "CONDA_BAT="
for %%D in ("%CONDA_ROOT%" "%USERPROFILE%\anaconda3" "%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" ^
            "%USERPROFILE%\mambaforge" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "%LOCALAPPDATA%\miniforge3" ^
            "%ProgramData%\anaconda3" "%ProgramData%\miniconda3" "%ProgramData%\miniforge3" "C:\anaconda3" "C:\miniconda3" "C:\miniforge3") do (
    if not defined CONDA_BAT if exist "%%~D\condabin\conda.bat" set "CONDA_BAT=%%~D\condabin\conda.bat"
)
if not defined CONDA_BAT (
    echo Could not find conda. Install Miniforge ^(https://conda-forge.org/download/^), or run
    echo this from an Anaconda Prompt, or set CONDA_ROOT to your conda folder, e.g.
    echo     set CONDA_ROOT=C:\path\to\anaconda3
    goto :fail
)
echo Using conda from %CONDA_BAT%
rem conda.bat puts condabin on PATH and defines "conda" for the rest of this script
call "%CONDA_BAT%" activate base
if errorlevel 1 goto :fail
:have_conda

call conda env list | findstr /b /c:"gurtbuild " >nul
if errorlevel 1 (
    echo Creating the gurtbuild environment...
    call conda create -y -n gurtbuild -c conda-forge python=3.12 ^
        numpy matplotlib pillow vispy netcdf4 h5py cftime certifi pyyaml pyinstaller ^
        "libblas=*=*openblas" "liblapack=*=*openblas" "libcblas=*=*openblas"
    if errorlevel 1 goto :fail
)

call conda activate gurtbuild
if errorlevel 1 goto :fail

rem numpy must use OpenBLAS, not Intel MKL: MKL adds ~550 MB of DLLs to dist\GURT
python -c "import numpy, sys; c = numpy.show_config(mode='dicts'); sys.exit('mkl' in str(c).lower())" >nul 2>nul
if errorlevel 1 (
    echo Switching numpy's BLAS from MKL to OpenBLAS...
    call conda install -y -n gurtbuild -c conda-forge "libblas=*=*openblas" "liblapack=*=*openblas" "libcblas=*=*openblas"
    call conda remove -y -n gurtbuild mkl tbb >nul 2>nul
)

rem not on conda-forge in a usable form: vispy's Tk backend needs these
rem Only touch PyPI when the packages are missing (--upgrade would contact pypi.org on every build).
python -c "import pyopengltk, OpenGL" >nul 2>nul
if errorlevel 1 python -m pip install --default-timeout=100 pyopengltk PyOpenGL
if errorlevel 1 goto :fail
rem NEXRAD Level III reader needs mda_xdrlib (xdrlib left the standard library in Python 3.13)
python -c "import mda_xdrlib" >nul 2>nul
if errorlevel 1 python -m pip install --default-timeout=100 mda-xdrlib
if errorlevel 1 goto :fail

set ICON=
if exist gurt.ico set ICON=--icon gurt.ico
rem set GURT_DIST=somefolder (and GURT_WORK=folder for the build dir) to build there instead of dist\ (e.g. while dist\GURT is running)
set DISTARG=
if defined GURT_DIST set DISTARG=--distpath "%GURT_DIST%"
if defined GURT_WORK set DISTARG=%DISTARG% --workpath "%GURT_WORK%"

python -m PyInstaller --noconfirm --name GURT %ICON% %DISTARG% ^
  --paths . --paths gui --paths edit --paths libgurt/python ^
  --add-data "libgurt/prebuilt/windows-x64/gurtii.dll;libgurt/prebuilt/windows-x64" ^
  --add-data "gui/palettes;palettes" ^
  --collect-all vispy --collect-all cftime --collect-all certifi ^
  --collect-all pyopengltk --collect-all OpenGL ^
  --hidden-import netCDF4 --hidden-import h5py --hidden-import mda_xdrlib --hidden-import IQ_beta --hidden-import IQ_beta.iq_formats --hidden-import IQ_beta.iq_files --hidden-import IQ_beta.iq_stream --hidden-import iq_cli --hidden-import IQ_beta.iq_moments --hidden-import IQ_beta.iq_engine --hidden-import IQ_beta.iq_dialog --hidden-import IQ_beta.iq_folder ^
  --hidden-import gurt_cli --hidden-import gurt_recipe --hidden-import tormodel ^
  --hidden-import console_core --hidden-import console_window --hidden-import gurt_progress ^
  --hidden-import azimuth_dial --hidden-import solo_edit --hidden-import edit.solo_ops --hidden-import edit.clutter ^
  --hidden-import asce7_tornado --hidden-import asce7_ch27 --hidden-import asce7_dialog ^
  --hidden-import oban_cli --hidden-import azjitter_cli --hidden-import edit.azjitter --hidden-import rhi_cli --hidden-import edit.rhi --hidden-import edit.qc --hidden-import edit.unwrap --hidden-import IQ_beta.uvm --hidden-import IQ_beta.phasecode --hidden-import edit.clutter_smart --hidden-import edit.overlap --hidden-import scan_tools --hidden-import ringgeom --hidden-import polar_texture --hidden-import polar_raster --hidden-import time_height --hidden-import vortex_derived --hidden-import accel_status --hidden-import readers.dorade_native --hidden-import gurt_native --hidden-import oban_plot_window --hidden-import palette_range ^
  --hidden-import edit.oban --hidden-import edit.oban_plots --hidden-import edit.vectors --hidden-import edit.vortexvar --hidden-import edit.dualdop --hidden-import edit.opaws_backend --hidden-import vector_overlay ^
  --hidden-import matplotlib.backends.backend_pdf --hidden-import matplotlib.backends.backend_svg ^
  --hidden-import matplotlib.backends.backend_agg ^
  --hidden-import tkinter --hidden-import PIL.ImageTk ^
  --exclude-module PyQt5 --exclude-module PyQt6 ^
  --exclude-module PySide2 --exclude-module PySide6 ^
  --exclude-module numba --exclude-module llvmlite --exclude-module h5rs ^
  main.py
if errorlevel 1 goto :fail

echo.
echo Done. Run dist\GURT\GURT.exe  (ship the whole dist\GURT folder, not just the exe).
echo Add --windowed to the PyInstaller line above once it runs cleanly, to hide the console window.
exit /b 0

:fail
echo.
echo Build failed - see the messages above.
exit /b 1
