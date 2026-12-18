"""設定ファイル（config.json）の読み込み・保存・デフォルト定義。"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from kickline.io_utils import resolve_path

DEFAULT_CONFIG: dict[str, Any] = {
    "calibration": {
        "image_size": [1280, 720],
        "px_per_cm": 24.6,
        "measure_row_y": 183,
        "ref_x": 590.0,
        "body_centerline": [[590.0, 719.0], [590.0, 183.0]],
    },
    "tire_width_cm": 10.0,
    "roi": {
        "half_height_px": 60,
        "y_min": 0,
        "y_max": 720,
        "row_step": 4,
        "mask_rects": [],
        "mask_polygons": [
            [[470, 145], [770, 145], [860, 460], [860, 720], [360, 720], [360, 480]]
        ],
    },
    "detection": {
        "min_confidence": 0.5,
        "smooth_window": 5,
        "line_width_px": [40, 260],
        "ransac_thresh_px": 10,
        "ransac_iters": 200,
        "min_rows": 8,
        "adaptive_block": 51,
        "adaptive_c": -15,
        "min_brightness": 120,
        "max_saturation": 90,
    },
    "postfilter": {
        "enabled": True,
        "half_window": 4,
        "max_dev_cm": 4.0,
        "max_rate_cm_per_frame": 3.0,
        "max_gap_frames": 15,
        "short_run_frames": 5,
        "min_run_frames": 3,
        "width_window": 30,
        "width_ratio_range": [0.6, 1.6],
    },
    "section": {
        "mode": "whole",
        "manual": [],
    },
    "bins_tire": [-2, -1, 0, 1, 2],
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """2つの辞書を再帰的に深いマージして新しい辞書を返す。"""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """設定 JSON を読み込み、DEFAULT_CONFIG に深いマージして返す。

    指定されたファイルが存在しない場合は DEFAULT_CONFIG のディープコピーを返す。
    NFD/NFC の違いによるファイル名解決にも対応する。

    Args:
        path: 設定ファイル（JSON）のパス。

    Returns:
        デフォルト値とマージされた設定辞書。

    Raises:
        ValueError: JSON のルートがオブジェクト（dict）でない場合。
    """
    try:
        resolved = resolve_path(path)
    except FileNotFoundError:
        return copy.deepcopy(DEFAULT_CONFIG)

    with resolved.open("r", encoding="utf-8") as f:
        loaded = json.load(f)

    if not isinstance(loaded, dict):
        raise ValueError(f"設定ファイルの形式が不正です（JSON オブジェクトが必要）: {resolved}")

    return _deep_merge(DEFAULT_CONFIG, loaded)


def save_config(path: str | os.PathLike[str], cfg: dict[str, Any]) -> None:
    """設定辞書を UTF-8 の JSON ファイルとして保存する。

    親ディレクトリが存在しない場合は自動的に作成する。

    Args:
        path: 保存先のファイルパス。
        cfg: 保存する設定辞書。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.write("\n")
