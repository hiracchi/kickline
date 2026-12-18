"""calibration モジュールおよび calibrate CLI サブコマンドの単体テスト。"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

from kickline.__main__ import main
from kickline.calibration import (
    draw_body_preview,
    draw_tape_preview,
    estimate_body_centerline,
    estimate_body_centerline_from_image,
    gui_available,
    scale_point,
    tape_scale,
)
from kickline.config import DEFAULT_CONFIG, load_config, save_config
from kickline.io_utils import imwrite_unicode


def _make_body_frame(
    width: int = 1280,
    height: int = 720,
    center_a: float = 0.0,
    center_b: float = 610.0,
    y_top: int = 460,
    top_half_w: float = 130.0,
    bot_half_w: float = 200.0,
    shadow_right_x: int = 340,
) -> np.ndarray:
    """赤い地面・下部中央の黒い台形車体・左側の暗い影帯を持つ合成フレームを生成する。"""
    # 赤い地面（トラック相当）
    frame = np.full((height, width, 3), (60, 70, 200), dtype=np.uint8)

    # 左側の暗い紫色の影帯（V は低いが彩度 S が高い）
    if shadow_right_x > 0:
        cv2.rectangle(
            frame,
            (0, 0),
            (min(width - 1, shadow_right_x), height - 1),
            (55, 15, 45),
            thickness=-1,
        )

    # 下部中央の黒い台形の車体（中心線 x = center_a * y + center_b）
    y_bot = height - 1
    cx_top = center_a * float(y_top) + center_b
    cx_bot = center_a * float(y_bot) + center_b
    trapezoid = np.array(
        [
            [int(round(cx_top - top_half_w)), y_top],
            [int(round(cx_top + top_half_w)), y_top],
            [int(round(cx_bot + bot_half_w)), y_bot],
            [int(round(cx_bot - bot_half_w)), y_bot],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [trapezoid], (15, 15, 15))
    return frame


def _write_synthetic_video(
    path: Path,
    frames: list[np.ndarray],
    fps: float = 30.0,
) -> None:
    """フレーム列を mp4v 形式の動画ファイルとして書き出す。"""
    assert frames
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened(), f"VideoWriter を開けませんでした: {path}"
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def test_tape_scale_horizontal_and_tilted() -> None:
    """水平・斜めの 2 点に対して縮尺と計測ライン y が正しく算出されること。"""
    # 参考値相当: 30cm=(112, 183), 70cm=(1095, 183)
    px_per_cm, measure_row_y = tape_scale((112.0, 183.0), (1095.0, 183.0), 30.0, 70.0)
    assert math.isclose(px_per_cm, 983.0 / 40.0, rel_tol=1e-9)
    assert math.isclose(measure_row_y, 183.0, abs_tol=1e-9)

    # 斜め 2 点および cm1 > cm2（逆順指定）
    px_per_cm2, measure_row_y2 = tape_scale((100.0, 180.0), (500.0, 480.0), 50.0, 30.0)
    assert math.isclose(px_per_cm2, 500.0 / 20.0, rel_tol=1e-9)
    assert math.isclose(measure_row_y2, 330.0, abs_tol=1e-9)


def test_tape_scale_invalid_inputs() -> None:
    """目盛値が同じ、または同一座標の場合は ValueError を送出すること。"""
    with pytest.raises(ValueError):
        tape_scale((100.0, 180.0), (500.0, 180.0), 30.0, 30.0)

    with pytest.raises(ValueError):
        tape_scale((100.0, 180.0), (100.0, 180.0), 30.0, 70.0)


def test_scale_point() -> None:
    """異なる解像度間の座標変換と不正サイズ時の例外を検証する。"""
    # 1920x1080 -> 1280x720（2/3 倍）
    x1, y1 = scale_point((168.0, 274.5), (1920, 1080), (1280, 720))
    assert math.isclose(x1, 112.0, rel_tol=1e-9)
    assert math.isclose(y1, 183.0, rel_tol=1e-9)

    # 同解像度では恒等変換
    x2, y2 = scale_point((1095.0, 183.0), (1280, 720), (1280, 720))
    assert math.isclose(x2, 1095.0, rel_tol=1e-9)
    assert math.isclose(y2, 183.0, rel_tol=1e-9)

    with pytest.raises(ValueError):
        scale_point((100.0, 100.0), (0, 720), (1280, 720))
    with pytest.raises(ValueError):
        scale_point((100.0, 100.0), (1280, 720), (1280, -1))


def test_estimate_body_centerline_vertical_with_shadow(tmp_path: Path) -> None:
    """赤い地面＋黒い台形車体＋左側影帯の合成動画で真の中心 ±5px を返すこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    true_center_x = 610.0
    video_path = tmp_path / "synthetic_vertical.mp4"

    base_frame = _make_body_frame(
        center_a=0.0,
        center_b=true_center_x,
        shadow_right_x=340,
    )
    _write_synthetic_video(video_path, [base_frame.copy() for _ in range(20)])

    est = estimate_body_centerline(video_path, cfg, n_samples=15)

    for key in ("a", "b", "ref_x", "points", "n_points", "spread_px", "source"):
        assert key in est

    assert est["source"] == "video"
    assert est["a"] == 0.0
    assert abs(est["ref_x"] - true_center_x) <= 5.0
    assert est["n_points"] > 0
    assert est["spread_px"] <= 5.0

    measure_y = float(cfg["calibration"]["measure_row_y"])
    assert len(est["points"]) == 2
    assert math.isclose(est["points"][0][0], est["ref_x"], abs_tol=1e-6)
    assert math.isclose(est["points"][0][1], 719.0, abs_tol=1e-6)
    assert math.isclose(est["points"][1][0], est["ref_x"], abs_tol=1e-6)
    assert math.isclose(est["points"][1][1], measure_y, abs_tol=1e-6)


def test_estimate_body_centerline_tilted_trapezoid(tmp_path: Path) -> None:
    """allow_tilt=True のとき傾いた台形車体の計測ライン上 ref_x を ±5px で推定できること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    true_a = 0.05
    true_b = 580.0
    measure_y = float(cfg["calibration"]["measure_row_y"])
    true_ref_x = true_a * measure_y + true_b

    video_path = tmp_path / "synthetic_tilted.mp4"
    base_frame = _make_body_frame(
        center_a=true_a,
        center_b=true_b,
        shadow_right_x=320,
    )
    _write_synthetic_video(video_path, [base_frame.copy() for _ in range(20)])

    est = estimate_body_centerline(video_path, cfg, n_samples=15, allow_tilt=True)

    assert est["source"] == "video"
    assert abs(est["ref_x"] - true_ref_x) <= 5.0
    assert abs(est["a"] - true_a) <= 0.02
    assert est["n_points"] > 0


def test_estimate_body_centerline_from_image_with_shadow_and_strings() -> None:
    """左に接する暗い影と車体内の細い明るい紐を含む合成画像で縦線 ref_x が真値 ±5px になること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    width, height = 1280, 720
    true_center_x = 605.0

    # 灰色の床（寸法基準画像相当）
    img = np.full((height, width, 3), (160, 160, 160), dtype=np.uint8)

    # 黒い台形の車体（y=260〜719、幅 380〜500px = 0.30〜0.39W）
    y_top, y_bot = 260, height - 1
    trapezoid = np.array(
        [
            [int(round(true_center_x - 190)), y_top],
            [int(round(true_center_x + 190)), y_top],
            [int(round(true_center_x + 250)), y_bot],
            [int(round(true_center_x - 250)), y_bot],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [trapezoid], (15, 15, 15))

    # 車体の左に接する暗い影帯（下部 y=540〜719 で黒画素と結合し幅 > 0.55W にする）
    cv2.rectangle(img, (0, 540), (420, y_bot), (20, 20, 20), thickness=-1)

    # 車体内の細い明るい紐（横方向 close で埋まる幅）
    cv2.line(img, (530, y_top), (545, y_bot), (190, 190, 190), thickness=8)
    cv2.line(img, (670, y_top), (655, y_bot), (190, 190, 190), thickness=8)

    est = estimate_body_centerline_from_image(img, cfg)

    for key in ("a", "b", "ref_x", "points", "n_points", "spread_px", "source"):
        assert key in est

    assert est["source"] == "image"
    assert est["a"] == 0.0
    assert abs(est["ref_x"] - true_center_x) <= 5.0
    assert est["n_points"] > 0
    assert est["spread_px"] <= 5.0

    measure_y = float(cfg["calibration"]["measure_row_y"])
    assert len(est["points"]) == 2
    assert math.isclose(est["points"][0][0], est["ref_x"], abs_tol=1e-6)
    assert math.isclose(est["points"][0][1], float(height - 1), abs_tol=1e-6)
    assert math.isclose(est["points"][1][0], est["ref_x"], abs_tol=1e-6)
    assert math.isclose(est["points"][1][1], measure_y, abs_tol=1e-6)


def test_estimate_body_centerline_allow_tilt_short_y_span_falls_back_to_vertical() -> None:
    """allow_tilt=True でも有効行の y 範囲が画像高さの 30% 未満なら傾き 0 になること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    img = _make_body_frame(
        center_a=0.15,
        center_b=510.0,
        y_top=560,  # (719 - 560) / 720 ≈ 0.22 < 0.30
        top_half_w=150.0,
        bot_half_w=180.0,
        shadow_right_x=0,
    )

    est = estimate_body_centerline_from_image(img, cfg, allow_tilt=True)

    assert est["source"] == "image"
    assert est["a"] == 0.0
    assert math.isclose(est["b"], est["ref_x"], abs_tol=1e-9)
    assert est["n_points"] > 0


def test_draw_previews_return_copy_without_mutating_input() -> None:
    """プレビュー描画関数が元画像を破壊せず同じ shape/dtype の BGR 画像を返すこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    frame = _make_body_frame()
    orig = frame.copy()

    tape_vis = draw_tape_preview(frame, (112.0, 183.0), (1095.0, 183.0), 30.0, 70.0, 24.575)
    assert tape_vis.shape == frame.shape
    assert tape_vis.dtype == np.uint8
    assert np.array_equal(frame, orig)
    assert not np.array_equal(tape_vis, orig)

    est = {
        "a": 0.0,
        "b": 610.0,
        "ref_x": 610.0,
        "points": [[610.0, 719.0], [610.0, 183.0]],
        "n_points": 500,
        "spread_px": 0.5,
    }
    body_vis = draw_body_preview(frame, cfg, est)
    assert body_vis.shape == frame.shape
    assert body_vis.dtype == np.uint8
    assert np.array_equal(frame, orig)
    assert not np.array_equal(body_vis, orig)


def test_cli_calibrate_no_gui_updates_config_and_saves_previews(tmp_path: Path) -> None:
    """calibrate --no-gui --tape で --body-source image/video と解像度変換・設定保持が動くこと。"""
    # 1920x1080 の寸法基準画像（1280x720 リサイズ後の中心 x=610.0）と 1280x720 の走行動画（中心 x=520.0）を用意
    image_center_x_1280 = 610.0
    video_center_x_1280 = 520.0

    ref_img_path = tmp_path / "寸法基準.png"
    ref_img = _make_body_frame(
        width=1920,
        height=1080,
        center_a=0.0,
        center_b=image_center_x_1280 * 1.5,
        y_top=390,
        top_half_w=270.0,
        bot_half_w=360.0,
        shadow_right_x=0,
    )
    imwrite_unicode(ref_img_path, ref_img)

    video_path = tmp_path / "走行動画.mp4"
    frame = _make_body_frame(
        width=1280,
        height=720,
        center_a=0.0,
        center_b=video_center_x_1280,
        y_top=460,
        top_half_w=160.0,
        bot_half_w=200.0,
        shadow_right_x=260,
    )
    _write_synthetic_video(video_path, [frame.copy() for _ in range(16)])

    config_path = tmp_path / "config.json"
    initial_cfg = copy.deepcopy(DEFAULT_CONFIG)
    initial_cfg["tire_width_cm"] = 12.5
    save_config(config_path, initial_cfg)

    preview_dir = tmp_path / "previews"

    # --body-source image（明示指定）では基準画像から中心線を推定すること
    rc = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--tape",
            "168,274.5,30,1642.5,274.5,70",
            "--body-source",
            "image",
            "--no-gui",
            "--preview-dir",
            str(preview_dir),
        ]
    )
    assert rc == 0

    updated = load_config(config_path)
    cal = updated["calibration"]
    assert cal["image_size"] == [1280, 720]
    assert math.isclose(cal["px_per_cm"], 983.0 / 40.0, rel_tol=1e-6)
    assert math.isclose(cal["measure_row_y"], 183.0, abs_tol=1e-6)
    assert abs(cal["ref_x"] - image_center_x_1280) <= 5.0
    assert len(cal["body_centerline"]) == 2
    assert math.isclose(cal["body_centerline"][0][0], cal["ref_x"], abs_tol=1e-6)
    assert math.isclose(cal["body_centerline"][1][0], cal["ref_x"], abs_tol=1e-6)
    assert updated["tire_width_cm"] == 12.5

    assert (preview_dir / "calib_tape.png").exists()
    assert (preview_dir / "calib_body.png").exists()

    # --body-source video では走行動画から中心線を推定すること
    rc_vid = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--tape",
            "168,274.5,30,1642.5,274.5,70",
            "--body-source",
            "video",
            "--no-gui",
            "--preview-dir",
            str(preview_dir),
        ]
    )
    assert rc_vid == 0

    updated_vid = load_config(config_path)
    assert abs(updated_vid["calibration"]["ref_x"] - video_center_x_1280) <= 5.0


def test_cli_calibrate_no_gui_requires_tape_and_supports_ref_x_override(
    tmp_path: Path,
) -> None:
    """--no-gui で --tape 欠落時はエラー終了し、--ref-x 指定時は優先されること。"""
    ref_img_path = tmp_path / "ref.png"
    imwrite_unicode(ref_img_path, np.zeros((720, 1280, 3), dtype=np.uint8))

    video_path = tmp_path / "run.mp4"
    _write_synthetic_video(video_path, [_make_body_frame() for _ in range(10)])

    config_path = tmp_path / "config.json"

    # --no-gui かつ --tape なしはエラー
    rc_err = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--no-gui",
        ]
    )
    assert rc_err == 1

    # --ref-x 指定時は自動推定より優先される（preview-dir 省略時は config と同じフォルダ）
    rc_ok = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--tape",
            "112,183,30,1095,183,70",
            "--ref-x",
            "595.5",
            "--no-gui",
        ]
    )
    assert rc_ok == 0

    updated = load_config(config_path)
    assert math.isclose(updated["calibration"]["ref_x"], 595.5, abs_tol=1e-9)
    assert updated["calibration"]["body_centerline"] == [[595.5, 719.0], [595.5, 183.0]]
    assert (tmp_path / "calib_tape.png").exists()
    assert (tmp_path / "calib_body.png").exists()


def test_gui_available_by_platform_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """sys.platform と DISPLAY / WAYLAND_DISPLAY に応じて GUI 可否が判定されること。"""
    # Linux で DISPLAY も WAYLAND_DISPLAY も未設定または空なら False
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert gui_available() is False

    monkeypatch.setenv("DISPLAY", "")
    monkeypatch.setenv("WAYLAND_DISPLAY", "   ")
    assert gui_available() is False

    # Linux で DISPLAY または WAYLAND_DISPLAY が設定されていれば True
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert gui_available() is True

    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert gui_available() is True

    # Windows と macOS では環境変数に関わらず True
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    assert gui_available() is True

    monkeypatch.setattr(sys, "platform", "darwin")
    assert gui_available() is True


def test_cli_calibrate_exits_with_1_when_gui_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """GUI 不可環境では GUI を開かず終了コード 1 を返し、--no-gui / --ref-x 併用時は動作すること。"""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    def _fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("GUI 関数が呼び出されてはいけません")

    monkeypatch.setattr("kickline.__main__.interactive_tape", _fail_if_called)
    monkeypatch.setattr("kickline.__main__.interactive_body_confirm", _fail_if_called)

    ref_img_path = tmp_path / "ref.png"
    imwrite_unicode(ref_img_path, _make_body_frame())

    video_path = tmp_path / "run.mp4"
    _write_synthetic_video(video_path, [_make_body_frame() for _ in range(8)])

    config_path = tmp_path / "config.json"

    # --tape も --no-gui もなし -> GUI 不可のため終了コード 1
    rc_no_args = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
        ]
    )
    assert rc_no_args == 1
    err_no_args = capsys.readouterr().err
    assert "画面を表示できない環境です" in err_no_args
    assert "--tape" in err_no_args
    assert "--no-gui" in err_no_args

    # --tape のみ指定（--no-gui も --ref-x もなし）-> 車体中心線確認に GUI が必要なため終了コード 1
    rc_tape_only = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--tape",
            "112,183,30,1095,183,70",
        ]
    )
    assert rc_tape_only == 1
    err_tape_only = capsys.readouterr().err
    assert "画面を表示できない環境です" in err_tape_only

    # --tape と --no-gui を指定した場合は GUI 不可環境でも正常終了すること
    rc_ok_no_gui = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--tape",
            "112,183,30,1095,183,70",
            "--no-gui",
        ]
    )
    assert rc_ok_no_gui == 0

    # --tape と --ref-x を指定した場合（GUI 不要）も正常終了すること
    rc_ok_ref_x = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--tape",
            "112,183,30,1095,183,70",
            "--ref-x",
            "600",
        ]
    )
    assert rc_ok_ref_x == 0
