"""gui モジュールおよび GUI 起動経路の単体テスト。"""

from __future__ import annotations

import copy
from pathlib import Path
import tkinter as tk

import pytest

from kickline.__main__ import main
from kickline.config import DEFAULT_CONFIG
from kickline.gui import (
    KicklineApp,
    apply_gui_settings_to_config,
    find_default_companion_files,
    format_sections_text,
    parse_sections_text,
)


def test_parse_sections_text_valid() -> None:
    """区間テキストの正常系（複数行・空行・前後空白・日本語・小数）をパースできること。"""
    text = """
    スタート〜POINT1, 3.0, 20.5

    POINT1〜POINT2,20.5,35
    ゴール区間 , 35.25 , 42.75
    """
    parsed = parse_sections_text(text)
    assert parsed == [
        {"name": "スタート〜POINT1", "start_s": 3.0, "end_s": 20.5},
        {"name": "POINT1〜POINT2", "start_s": 20.5, "end_s": 35.0},
        {"name": "ゴール区間", "start_s": 35.25, "end_s": 42.75},
    ]

    # format_sections_text との往復整合
    reformatted = format_sections_text(parsed)
    assert parse_sections_text(reformatted) == parsed


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "   \n\n  ",
        "スタート〜POINT1,3.0",
        "スタート〜POINT1,3.0,20.5,99.0",
        ",3.0,20.5",
        "区間1,abc,20.5",
        "区間1,3.0,xyz",
        "区間1,nan,20.5",
        "区間1,3.0,inf",
        "区間1,-1.0,10.0",
        "区間1,10.0,10.0",
        "区間1,20.0,10.0",
    ],
)
def test_parse_sections_text_invalid(bad_text: str) -> None:
    """不正な書式・数値・開始>=終了・空テキストで ValueError を送出すること。"""
    with pytest.raises(ValueError):
        parse_sections_text(bad_text)


def test_apply_gui_settings_to_config_preserves_other_keys() -> None:
    """config 書き戻し関数が元辞書を変更せず calibration 等の他キーを保持すること。"""
    original = copy.deepcopy(DEFAULT_CONFIG)
    original["calibration"]["px_per_cm"] = 31.25
    original["calibration"]["ref_x"] = 612.5
    original["custom_meta"] = {"note": "保持確認"}
    snapshot = copy.deepcopy(original)

    manual_sections = [
        {"name": "スタート〜POINT1", "start_s": 3.0, "end_s": 20.5},
        {"name": "POINT1〜POINT2", "start_s": 20.5, "end_s": 40.0},
    ]

    updated_manual = apply_gui_settings_to_config(
        original,
        tire_width_cm=12.5,
        section_mode="manual",
        manual_sections=manual_sections,
    )

    # 元辞書が破壊されていないこと
    assert original == snapshot
    assert updated_manual["tire_width_cm"] == 12.5
    assert updated_manual["section"] == {
        "mode": "manual",
        "manual": manual_sections,
    }
    assert updated_manual["calibration"] == original["calibration"]
    assert updated_manual["roi"] == original["roi"]
    assert updated_manual["detection"] == original["detection"]
    assert updated_manual["postfilter"] == original["postfilter"]
    assert updated_manual["bins_tire"] == original["bins_tire"]
    assert updated_manual["custom_meta"] == {"note": "保持確認"}

    # whole モードへ戻したとき既存の manual リストが保持されること
    updated_whole = apply_gui_settings_to_config(
        updated_manual,
        tire_width_cm=10.0,
        section_mode="whole",
    )
    assert updated_whole["tire_width_cm"] == 10.0
    assert updated_whole["section"]["mode"] == "whole"
    assert updated_whole["section"]["manual"] == manual_sections
    assert updated_whole["calibration"]["px_per_cm"] == 31.25


@pytest.mark.parametrize("bad_width", [0.0, -5.0, float("nan"), float("inf")])
def test_apply_gui_settings_to_config_invalid_tire_width(bad_width: float) -> None:
    """不正なタイヤ幅で ValueError を送出すること。"""
    with pytest.raises(ValueError):
        apply_gui_settings_to_config(
            DEFAULT_CONFIG,
            tire_width_cm=bad_width,
            section_mode="whole",
        )


def test_apply_gui_settings_to_config_invalid_mode() -> None:
    """未対応の区間モードで ValueError を送出すること。"""
    with pytest.raises(ValueError):
        apply_gui_settings_to_config(
            DEFAULT_CONFIG,
            tire_width_cm=10.0,
            section_mode="green",
        )


def test_find_default_companion_files(tmp_path: Path) -> None:
    """同フォルダ内の寸法基準候補と config.json を検出し、生成画像を除外すること。"""
    video = tmp_path / "走行動画.mp4"
    video.write_bytes(b"")
    (tmp_path / "calib_tape.png").write_bytes(b"")
    (tmp_path / "calib_body.png").write_bytes(b"")
    (tmp_path / "通常画像.png").write_bytes(b"")
    (tmp_path / "別動画.mp4").write_bytes(b"")
    ref_img = tmp_path / "【寸法基準用】スクショ.png"
    ref_img.write_bytes(b"")

    img_cand, cfg_cand = find_default_companion_files(video)
    assert img_cand == ref_img
    assert cfg_cand == tmp_path / "config.json"


def test_find_default_companion_files_priority_order(tmp_path: Path) -> None:
    """キーワード付き動画（走行動画自身は除く）→ キーワード付き画像 → その他の画像 の順で選ばれること。"""
    dir_with_video = tmp_path / "case_video_first"
    dir_with_video.mkdir()
    video = dir_with_video / "走行動画.mp4"
    video.write_bytes(b"")
    other_img = dir_with_video / "通常画像.png"
    other_img.write_bytes(b"")
    ref_img = dir_with_video / "【寸法基準用】スクショ.png"
    ref_img.write_bytes(b"")
    ref_video = dir_with_video / "【寸法基準用】動画.MP4"
    ref_video.write_bytes(b"")

    cand, cfg_cand = find_default_companion_files(video)
    assert cand == ref_video
    assert cfg_cand == dir_with_video / "config.json"

    # 走行動画自身がキーワード付きでも自分自身は除外され、キーワード付き画像が選ばれること
    dir_self_kw = tmp_path / "case_self_excluded"
    dir_self_kw.mkdir()
    kw_self_video = dir_self_kw / "【寸法基準用】走行動画.mp4"
    kw_self_video.write_bytes(b"")
    kw_img = dir_self_kw / "【寸法基準用】スクショ.png"
    kw_img.write_bytes(b"")
    fallback_img = dir_self_kw / "通常画像.png"
    fallback_img.write_bytes(b"")

    cand_self, _ = find_default_companion_files(kw_self_video)
    assert cand_self == kw_img

    # キーワード付き動画・画像がない場合は通常画像（非キーワード動画は除外）が選ばれること
    dir_other_img = tmp_path / "case_other_image"
    dir_other_img.mkdir()
    plain_video = dir_other_img / "走行動画.mp4"
    plain_video.write_bytes(b"")
    (dir_other_img / "別動画.mp4").write_bytes(b"")
    plain_img = dir_other_img / "通常画像.png"
    plain_img.write_bytes(b"")

    cand_other, _ = find_default_companion_files(plain_video)
    assert cand_other == plain_img


def test_cli_no_args_and_gui_subcommand_invoke_launch_gui(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """引数なし起動および gui サブコマンドが launch_gui を呼び出すこと。"""
    called = {"count": 0}

    def _fake_launch() -> None:
        called["count"] += 1

    monkeypatch.setattr("kickline.gui.launch_gui", _fake_launch)

    assert main([]) == 0
    assert called["count"] == 1

    assert main(["gui"]) == 0
    assert called["count"] == 2


def test_gui_main_window_widgets_and_section_toggle() -> None:
    """メインウィンドウを生成し、主要ウィジェットの存在と区間入力欄の有効切替を検証する。"""
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tkinter の表示環境がありません: {exc}")

    app: KicklineApp | None = None
    try:
        root.withdraw()
        app = KicklineApp(root)
        root.update_idletasks()

        assert root.title() == "kickline 白線ズレ解析"

        # 主要ウィジェットの存在確認
        for attr in (
            "video_entry",
            "image_entry",
            "config_entry",
            "tire_width_entry",
            "section_whole_radio",
            "section_manual_radio",
            "sections_text",
            "csv_graph_check",
            "hud_check",
            "debug_video_check",
            "postfilter_check",
            "calibrate_button",
            "analyze_button",
            "cancel_button",
            "progress_bar",
            "status_label",
            "result_summary_label",
            "result_tree",
            "open_graph_button",
            "open_hud_button",
            "open_folder_button",
            "log_text",
        ):
            widget = getattr(app, attr, None)
            assert widget is not None, f"ウィジェット {attr} が存在しません"
            assert widget.winfo_exists()

        # 初期状態の確認
        assert app.csv_graph_var.get() is True
        assert app.csv_graph_check.instate(["disabled"])
        assert app.cancel_button.instate(["disabled"])
        assert str(app.sections_text.cget("state")) == "disabled"

        # 結果テーブルに bin ラベル列が構成されていること
        headings = [
            app.result_tree.heading(col, "text")
            for col in app.result_tree["columns"]
        ]
        assert headings[:3] == ["区間", "検出率", "平均ズレ"]
        assert headings[3:] == ["≤-2", "-2〜-1", "-1〜0", "0〜+1", "+1〜+2", "≥+2"]

        # 「時刻で指定」に切り替えると複数行テキスト欄が有効になること
        app.section_mode_var.set("manual")
        app._update_section_text_state()
        assert str(app.sections_text.cget("state")) == "normal"

        # 「動画全体」に戻すと再び無効になること
        app.section_mode_var.set("whole")
        app._update_section_text_state()
        assert str(app.sections_text.cget("state")) == "disabled"
    finally:
        if app is not None:
            app.cleanup()
        root.destroy()
