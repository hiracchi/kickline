# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

SPEC_DIR = Path(SPECPATH).resolve()
ROOT_DIR = SPEC_DIR.parent

# imageio-ffmpeg が同梱する ffmpeg 実行ファイル（imageio_ffmpeg/binaries/ 以下）を含める。
IMAGEIO_FFMPEG_DATAS = collect_data_files("imageio_ffmpeg", include_py_files=False)
IMAGEIO_FFMPEG_BINARIES = collect_dynamic_libs("imageio_ffmpeg")

# tkinterdnd2 がインストールされている場合のみ、データファイルと動的ライブラリを同梱する。
try:
    TKINTERDND2_DATAS = collect_data_files("tkinterdnd2")
    TKINTERDND2_BINARIES = collect_dynamic_libs("tkinterdnd2")
except Exception:
    TKINTERDND2_DATAS = []
    TKINTERDND2_BINARIES = []

# uv が配布する Python（python-build-standalone）では、Tcl/Tk の共有ライブラリが
# Python 本体の lib/ に置かれ、_tkinter 側に検索パスが埋め込まれていない。
# PyInstaller が自動で見つけられないため、明示的に同梱する（見つからない OS では何もしない）。
import sys

TCLTK_BINARIES = []
for _pattern in ("libtcl*.so*", "libtk*.so*", "libtcl*tk*.so*", "libtcl*.dylib", "libtk*.dylib", "libtcl*tk*.dylib"):
    for _lib in sorted((Path(sys.base_prefix) / "lib").glob(_pattern)):
        if (_lib.name, ".") not in [(Path(s).name, d) for s, d in TCLTK_BINARIES]:
            TCLTK_BINARIES.append((str(_lib), "."))

# GUI で標準の Tkinter を使用するため tkinter 系は除外しない。
# matplotlib は Agg バックエンドのみ使用するため、不要な GUI バックエンド等を除外してサイズを抑える。
# OpenCV (cv2) はキャリブレーションで cv2.imshow を使うため丸ごと含める。
EXCLUDES = [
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
    binaries=IMAGEIO_FFMPEG_BINARIES + TKINTERDND2_BINARIES + TCLTK_BINARIES,
    datas=IMAGEIO_FFMPEG_DATAS + TKINTERDND2_DATAS,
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
