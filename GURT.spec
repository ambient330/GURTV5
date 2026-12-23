# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

datas = [('libgurt/prebuilt/windows-x64/gurtii.dll', 'libgurt/prebuilt/windows-x64'), ('gui/palettes', 'palettes')]
binaries = []
hiddenimports = ['netCDF4', 'h5py', 'mda_xdrlib', 'IQ_beta', 'IQ_beta.iq_formats', 'IQ_beta.iq_files', 'IQ_beta.iq_stream', 'iq_cli', 'IQ_beta.iq_moments', 'IQ_beta.iq_engine', 'IQ_beta.iq_dialog', 'IQ_beta.iq_folder', 'gurt_cli', 'gurt_recipe', 'tormodel', 'console_core', 'console_window', 'gurt_progress', 'azimuth_dial', 'solo_edit', 'edit.solo_ops', 'edit.clutter', 'asce7_tornado', 'asce7_ch27', 'asce7_dialog', 'oban_cli', 'azjitter_cli', 'edit.azjitter', 'rhi_cli', 'edit.rhi', 'edit.qc', 'edit.unwrap', 'IQ_beta.uvm', 'IQ_beta.phasecode', 'edit.clutter_smart', 'edit.overlap', 'scan_tools', 'ringgeom', 'polar_texture', 'polar_raster', 'time_height', 'vortex_derived', 'accel_status', 'readers.dorade_native', 'gurt_native', 'oban_plot_window', 'palette_range', 'edit.oban', 'edit.oban_plots', 'edit.vectors', 'edit.vortexvar', 'edit.dualdop', 'edit.opaws_backend', 'vector_overlay', 'matplotlib.backends.backend_pdf', 'matplotlib.backends.backend_svg', 'matplotlib.backends.backend_agg', 'tkinter', 'PIL.ImageTk']
tmp_ret = collect_all('vispy')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('cftime')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('certifi')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pyopengltk')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('OpenGL')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['main.py'],
    pathex=['.', 'gui', 'edit', 'libgurt/python'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PyQt5', 'PyQt6', 'PySide2', 'PySide6', 'numba', 'llvmlite', 'h5rs'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='GURT',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['gurt.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='GURT',
)
