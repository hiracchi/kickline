# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()
ROOT_DIR = SPEC_DIR.parent

# imageio-ffmpeg が同梱する ffmpeg 実行ファイル（imageio_ffmpeg/binaries/ 以下）を含める。
IMAGEIO_FFMPEG_DATAS = collect_data_files("imageio_ffmpeg", include_py_files=False)
IMAGEIO_FFMPEG_BINARIES = collect_dynamic_libs("imageio_ffmpeg")

# matplotlib は Agg バックエンドのみ使用するため、不要な GUI バックエンド等を除外してサイズを抑える。
# OpenCV (cv2) はキャリブレーションで cv2.imshow を使うため丸ごと含める。
EXCLUDES = [
    "tkinter",
    "_tkinter",
    "Tkinter",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "wx",
    "gi",
    "gtk",
    "cairo",
    "cairocffi",
    "matplotlib.backends.backend_tkagg",
    "matplotlib.backends.backend_qt5agg",
    "matplotlib.backends.backend_qtagg",
    "matplotlib.backends.backend_wxagg",
    "matplotlib.backends.backend_gtk3agg",
    "matplotlib.backends.backend_gtk4agg",
    "matplotlib.backends.backend_macosx",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
]

a = Analysis(
    [str(SPEC_DIR / "entry.py")],
    pathex=[str(ROOT_DIR / "src")],
    binaries=IMAGEIO_FFMPEG_BINARIES,
    datas=IMAGEIO_FFMPEG_DATAS,
    hiddenimports=[
        "matplotlib.backends.backend_agg",
        "imageio_ffmpeg",
    ],
    hookspath=[],
    hooksconfig={
        "matplotlib": {
            "backends": ["Agg"],
        },
    },
    runtime_hooks=[],
    excludes=EXCLUDES,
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
    name="kickline",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    codesign_identity=None,
    entitlements_file=None,
)
