"""PyInstaller 用の kickline エントリポイント。"""

from __future__ import annotations

import multiprocessing

from kickline.__main__ import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
