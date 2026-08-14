# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['D:\\Desktop\\等离子体三维重建\\重建评估程序开发\\三维重建评估\\src\\recon_eval\\ui\\app.py'],
    pathex=['D:\\Desktop\\等离子体三维重建\\重建评估程序开发\\三维重建评估\\src'],
    binaries=[],
    datas=[('D:\\Desktop\\等离子体三维重建\\重建评估程序开发\\三维重建评估\\src', 'src')],
    hiddenimports=['recon_eval', 'matplotlib.backends.backend_agg', 'matplotlib.backends.backend_pdf', 'PIL._tkinter_finder', 'scipy.ndimage', 'scipy.spatial', 'scipy.fft'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['tkinter', 'test', 'PIL.ImageShow', 'PIL.ImageQt', 'matplotlib.tests', 'matplotlib.testing'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='ReconEval',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
