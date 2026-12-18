"""config モジュールの単体テスト。"""

from __future__ import annotations

import json
from pathlib import Path

from kickline.config import DEFAULT_CONFIG, load_config, save_config


def test_load_config_missing_file_returns_deepcopy(tmp_path: Path) -> None:
    """設定ファイルが存在しない場合 DEFAULT_CONFIG のディープコピーを返すことを確認する。"""
    cfg = load_config(tmp_path / "missing.json")
    assert cfg == DEFAULT_CONFIG
    assert cfg is not DEFAULT_CONFIG

    # 返された辞書を書き換えても DEFAULT_CONFIG が汚染されないこと
    cfg["calibration"]["px_per_cm"] = 999.0
    cfg["calibration"]["image_size"][0] = 640
    assert DEFAULT_CONFIG["calibration"]["px_per_cm"] == 24.6
    assert DEFAULT_CONFIG["calibration"]["image_size"] == [1280, 720]


def test_load_config_deep_merge(tmp_path: Path) -> None:
    """部分的な設定 JSON を読み込んだ際に深いマージが行われることを確認する。"""
    config_path = tmp_path / "config.json"
    partial = {
        "calibration": {
            "px_per_cm": 32.5,
            "ref_x": 640.0,
        },
        "tire_width_cm": 12.0,
        "detection": {
            "smooth_window": 9,
        },
        "section": {
            "mode": "manual",
            "manual": [[1.0, 5.0], [6.0, 10.0]],
        },
    }
    config_path.write_text(json.dumps(partial, ensure_ascii=False), encoding="utf-8")

    cfg = load_config(config_path)

    # 上書きされた値
    assert cfg["calibration"]["px_per_cm"] == 32.5
    assert cfg["calibration"]["ref_x"] == 640.0
    assert cfg["tire_width_cm"] == 12.0
    assert cfg["detection"]["smooth_window"] == 9
    assert cfg["section"]["mode"] == "manual"
    assert cfg["section"]["manual"] == [[1.0, 5.0], [6.0, 10.0]]

    # 同じネスト内で未指定のキーがデフォルト値のまま維持されること
    assert cfg["calibration"]["image_size"] == DEFAULT_CONFIG["calibration"]["image_size"]
    assert cfg["calibration"]["measure_row_y"] == DEFAULT_CONFIG["calibration"]["measure_row_y"]
    assert cfg["calibration"]["body_centerline"] == DEFAULT_CONFIG["calibration"]["body_centerline"]
    assert cfg["detection"]["min_confidence"] == DEFAULT_CONFIG["detection"]["min_confidence"]

    # 他セクションのデフォルト値が維持されること
    assert cfg["roi"] == DEFAULT_CONFIG["roi"]
    assert cfg["bins_tire"] == DEFAULT_CONFIG["bins_tire"]


def test_save_and_load_config_unicode(tmp_path: Path) -> None:
    """日本語を含むパスと内容で save_config / load_config の往復ができることを確認する。"""
    config_path = tmp_path / "設定ディレクトリ" / "設定ファイル.json"
    cfg = load_config(tmp_path / "not_exists.json")
    cfg["section"]["mode"] = "manual"
    cfg["section"]["manual"] = [{"name": "スタート〜地点1", "start": 0.0, "end": 5.0}]

    save_config(config_path, cfg)

    assert config_path.exists()
    raw_text = config_path.read_text(encoding="utf-8")
    assert "スタート〜地点1" in raw_text

    reloaded = load_config(config_path)
    assert reloaded == cfg
