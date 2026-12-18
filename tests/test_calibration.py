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
    auto_tape_scale,
    draw_auto_tape_preview,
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


def _make_tape_image(
    width: int = 1280,
    height: int = 720,
    *,
    px_per_cm: float = 24.575,
    center_y: float = 183.0,
    band_half_h: float = 20.0,
    tilt_deg: float = 0.0,
    first_label_x: float = 112.0,
    label_indices: tuple[int, ...] = (0, 1, 2, 3, 4),
    draw_ticks: bool = True,
    draw_white_digits: bool = True,
    bolt_xs: tuple[float, ...] = (520.0, 655.0),
    include_body: bool = False,
    body_center_x: float = 610.0,
) -> np.ndarray:
    """灰色の床・白い巻尺帯・1cm黒目盛・10cm淡赤ラベル・ボルト2本を持つ合成画像を生成する。"""
    # 明るい灰色のコンクリート床
    img = np.full((height, width, 3), (155, 155, 155), dtype=np.uint8)

    if include_body:
        y_top = int(round(height * 0.36))
        y_bot = height - 1
        top_hw = width * 0.14
        bot_hw = width * 0.19
        trapezoid = np.array(
            [
                [int(round(body_center_x - top_hw)), y_top],
                [int(round(body_center_x + top_hw)), y_top],
                [int(round(body_center_x + bot_hw)), y_bot],
                [int(round(body_center_x - bot_hw)), y_bot],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [trapezoid], (15, 15, 15))

    # 画面下部の赤い車体部品（帯の外の赤が無視されることを確認するための妨害要素）
    red_y0 = int(round(height * 0.81))
    red_y1 = int(round(height * 0.88))
    red_x0 = int(round(width * 0.40))
    red_x1 = int(round(width * 0.56))
    cv2.rectangle(img, (red_x0, red_y0), (red_x1, red_y1), (35, 35, 225), thickness=-1)

    cx0 = 0.5 * float(width)
    cy0 = float(center_y)
    rad = math.radians(tilt_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    nx, ny = -uy, ux

    def _pt(s: float, n_off: float) -> tuple[int, int]:
        px = cx0 + s * ux + n_off * nx
        py = cy0 + s * uy + n_off * ny
        return int(round(px)), int(round(py))

    # 白い巻尺の帯
    s_span = float(width) * 0.75
    band_poly = np.array(
        [
            _pt(-s_span, -band_half_h),
            _pt(s_span, -band_half_h),
            _pt(s_span, band_half_h),
            _pt(-s_span, band_half_h),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [band_poly], (242, 242, 242))

    # 最初の 10cm ラベルの沿線座標（x = first_label_x 付近）
    s_first = (float(first_label_x) - cx0) / ux if abs(ux) > 1e-6 else 0.0

    # 1cm ごとの黒い細線
    if draw_ticks:
        tick_thick = max(1, int(round(float(width) / 1280.0)))
        tick_half = band_half_h * 0.85
        for k in range(-12, 65):
            s_k = s_first + float(k) * px_per_cm
            p_a = _pt(s_k, -tick_half)
            p_b = _pt(s_k, tick_half)
            if -20 <= p_a[0] <= width + 20 or -20 <= p_b[0] <= width + 20:
                cv2.line(img, p_a, p_b, (30, 30, 30), thickness=tick_thick)

    # 10cm ごとの淡い赤の四角（BGR で (150, 150, 250) 程度）
    d_10cm = px_per_cm * 10.0
    lbl_hw = px_per_cm * 0.65
    lbl_hh = band_half_h * 0.72
    font_scale = 0.55 * (float(width) / 1280.0)
    font_thick = max(1, int(round(2.0 * float(width) / 1280.0)))

    for m in label_indices:
        s_m = s_first + float(m) * d_10cm
        rect_poly = np.array(
            [
                _pt(s_m - lbl_hw, -lbl_hh),
                _pt(s_m + lbl_hw, -lbl_hh),
                _pt(s_m + lbl_hw, lbl_hh),
                _pt(s_m - lbl_hw, lbl_hh),
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(img, [rect_poly], (150, 150, 250))

        if draw_white_digits:
            center_pt = _pt(s_m, 0.0)
            text = str(30 + m * 10)
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick
            )
            cv2.putText(
                img,
                text,
                (center_pt[0] - tw // 2, center_pt[1] + th // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (245, 245, 245),
                font_thick,
                cv2.LINE_AA,
            )

    # ボルトに相当する黒い縦棒 2 本で帯を横切らせる
    bolt_half_w = max(8, int(round(11.0 * float(width) / 1280.0)))
    bolt_y0 = max(0, int(round(center_y - band_half_h * 3.0)))
    bolt_y1 = min(height - 1, int(round(center_y + band_half_h * 3.0)))
    for bx in bolt_xs:
        bx_i = int(round(bx))
        cv2.rectangle(
            img,
            (max(0, bx_i - bolt_half_w), bolt_y0),
            (min(width - 1, bx_i + bolt_half_w), bolt_y1),
            (20, 20, 20),
            thickness=-1,
        )

    return img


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

    auto_res = {
        "px_per_cm": 24.575,
        "measure_row_y": 183.0,
        "tape_line": [0.0, 183.0],
        "marks": [[112.0, 183.0], [357.75, 183.0], [603.5, 183.0]],
        "n_marks": 3,
        "confidence": 0.9,
        "method": "red_labels+ticks",
    }
    auto_tape_vis = draw_auto_tape_preview(frame, auto_res)
    assert auto_tape_vis.shape == frame.shape
    assert auto_tape_vis.dtype == np.uint8
    assert np.array_equal(frame, orig)
    assert not np.array_equal(auto_tape_vis, orig)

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


def test_auto_tape_scale_horizontal_synthetic() -> None:
    """水平な合成巻尺画像（ボルト2本・淡赤ラベル・1cm目盛・下部赤部品）で縮尺と中心行を精度よく検出できること。"""
    true_px_per_cm = 24.575
    true_y = 183.0
    img = _make_tape_image(
        px_per_cm=true_px_per_cm,
        center_y=true_y,
        tilt_deg=0.0,
        include_body=True,
    )

    res = auto_tape_scale(img, debug=True)

    for key in (
        "px_per_cm",
        "measure_row_y",
        "tape_line",
        "marks",
        "n_marks",
        "confidence",
        "method",
        "debug",
    ):
        assert key in res

    assert abs(res["px_per_cm"] - true_px_per_cm) / true_px_per_cm <= 0.01
    assert abs(res["measure_row_y"] - true_y) <= 3.0
    assert res["n_marks"] == 5
    assert len(res["marks"]) == 5
    assert 0.8 <= res["confidence"] <= 1.0
    assert res["method"] in ("red_labels", "red_labels+ticks")
    assert abs(res["tape_line"][0]) < 0.02


def test_auto_tape_scale_tilted_synthetic() -> None:
    """帯をわずかに傾けた（約 1 度）合成巻尺画像でも真値の ±1%・±3px 以内で検出できること。"""
    true_px_per_cm = 24.575
    true_y = 188.0

    for tilt_deg in (1.0, -1.2):
        img = _make_tape_image(
            px_per_cm=true_px_per_cm,
            center_y=true_y,
            tilt_deg=tilt_deg,
        )
        res = auto_tape_scale(img)

        assert abs(res["px_per_cm"] - true_px_per_cm) / true_px_per_cm <= 0.01
        assert abs(res["measure_row_y"] - true_y) <= 3.0
        assert res["n_marks"] >= 4
        expected_slope = math.tan(math.radians(tilt_deg))
        assert abs(res["tape_line"][0] - expected_slope) <= 0.015


def test_auto_tape_scale_missing_middle_and_two_labels() -> None:
    """中央ラベル欠損でも間隔を正しく推定し、ラベル 2 個時は低い信頼度で受け入れること。"""
    true_px_per_cm = 24.575
    true_y = 183.0

    # 中央の 50cm ラベルが欠損した 4 個ケース
    img_gap = _make_tape_image(
        px_per_cm=true_px_per_cm,
        center_y=true_y,
        label_indices=(0, 1, 3, 4),
    )
    res_gap = auto_tape_scale(img_gap)
    assert abs(res_gap["px_per_cm"] - true_px_per_cm) / true_px_per_cm <= 0.01
    assert abs(res_gap["measure_row_y"] - true_y) <= 3.0
    assert res_gap["n_marks"] == 4

    # 2 個のみ見えるケースは信頼度を下げて受け入れる
    img_two = _make_tape_image(
        px_per_cm=true_px_per_cm,
        center_y=true_y,
        label_indices=(0, 1),
        draw_ticks=False,
    )
    res_two = auto_tape_scale(img_two)
    assert abs(res_two["px_per_cm"] - true_px_per_cm) / true_px_per_cm <= 0.01
    assert abs(res_two["measure_row_y"] - true_y) <= 3.0
    assert res_two["n_marks"] == 2
    assert res_two["method"] == "red_labels"
    assert res_two["confidence"] < 0.6


def test_auto_tape_scale_raises_when_labels_insufficient() -> None:
    """赤ラベルが 1 個以下しか見えない画像や帯のない画像では RuntimeError を送出すること。"""
    img_one = _make_tape_image(label_indices=(2,))
    with pytest.raises(RuntimeError):
        auto_tape_scale(img_one)

    img_zero = _make_tape_image(label_indices=())
    with pytest.raises(RuntimeError):
        auto_tape_scale(img_zero)

    img_blank = np.full((720, 1280, 3), (155, 155, 155), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        auto_tape_scale(img_blank)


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


def test_cli_calibrate_no_gui_defaults_to_auto_and_supports_ref_x_override(
    tmp_path: Path,
) -> None:
    """--no-gui で --tape 省略時は自動読み取りを試行し、失敗時は終了コード 1、--ref-x は優先されること。"""
    ref_img_path = tmp_path / "ref.png"
    imwrite_unicode(ref_img_path, np.zeros((720, 1280, 3), dtype=np.uint8))

    video_path = tmp_path / "run.mp4"
    _write_synthetic_video(video_path, [_make_body_frame() for _ in range(10)])

    config_path = tmp_path / "config.json"

    # --no-gui かつ --tape 省略は自動読み取りを行う（巻尺のない黒画像では検出失敗でエラー終了）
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


def test_cli_calibrate_auto_tape_and_no_gui_default(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--tape auto および --no-gui（--tape 省略）で解像度換算と結果表示が正しく動作すること。"""
    true_px_per_cm_1280 = 24.575
    true_y_1280 = 183.0
    image_center_x_1280 = 610.0

    # 1920x1080 の寸法基準画像（1280x720 に対して 1.5 倍）と 1280x720 の走行動画
    ref_img_path = tmp_path / "tape_ref_1080p.png"
    ref_img = _make_tape_image(
        width=1920,
        height=1080,
        px_per_cm=true_px_per_cm_1280 * 1.5,
        center_y=true_y_1280 * 1.5,
        band_half_h=30.0,
        first_label_x=112.0 * 1.5,
        bolt_xs=(520.0 * 1.5, 655.0 * 1.5),
        include_body=True,
        body_center_x=image_center_x_1280 * 1.5,
    )
    imwrite_unicode(ref_img_path, ref_img)

    video_path = tmp_path / "run_720p.mp4"
    _write_synthetic_video(video_path, [_make_body_frame() for _ in range(10)])

    config_path = tmp_path / "config.json"
    preview_dir = tmp_path / "previews"

    # 1. --tape auto --no-gui
    rc_auto = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path),
            "--tape",
            "auto",
            "--no-gui",
            "--preview-dir",
            str(preview_dir),
        ]
    )
    assert rc_auto == 0
    out_auto = capsys.readouterr().out
    assert "method=" in out_auto
    assert "n_marks=" in out_auto
    assert "confidence=" in out_auto

    cal_auto = load_config(config_path)["calibration"]
    assert cal_auto["image_size"] == [1280, 720]
    assert abs(cal_auto["px_per_cm"] - true_px_per_cm_1280) / true_px_per_cm_1280 <= 0.01
    assert abs(cal_auto["measure_row_y"] - true_y_1280) <= 3.0
    assert abs(cal_auto["ref_x"] - image_center_x_1280) <= 5.0
    assert (preview_dir / "calib_tape.png").exists()
    assert (preview_dir / "calib_body.png").exists()

    # 2. --no-gui のみ（--tape 省略時は自動で auto を使う）
    config_path2 = tmp_path / "config_default.json"
    rc_default = main(
        [
            "calibrate",
            "--image",
            str(ref_img_path),
            "--video",
            str(video_path),
            "--config",
            str(config_path2),
            "--no-gui",
        ]
    )
    assert rc_default == 0
    cal_default = load_config(config_path2)["calibration"]
    assert abs(cal_default["px_per_cm"] - true_px_per_cm_1280) / true_px_per_cm_1280 <= 0.01
    assert abs(cal_default["measure_row_y"] - true_y_1280) <= 3.0


def test_cli_calibrate_gui_auto_accept_switch_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GUI モードで --tape 省略時の採用・手動切替・失敗時フォールバックを検証する。"""
    monkeypatch.setattr("kickline.__main__.gui_available", lambda: True)

    video_path = tmp_path / "run.mp4"
    _write_synthetic_video(video_path, [_make_body_frame() for _ in range(8)])

    tape_img_path = tmp_path / "tape_ok.png"
    imwrite_unicode(tape_img_path, _make_tape_image(include_body=True))

    blank_img_path = tmp_path / "tape_ng.png"
    imwrite_unicode(blank_img_path, _make_body_frame())

    # 1. 自動読み取り成功 & ユーザーが Enter 採用 -> interactive_tape は呼ばれない
    def _fail_manual(*args: object, **kwargs: object) -> object:
        raise AssertionError("自動読み取り採用時は手動クリックを呼んではいけません")

    monkeypatch.setattr("kickline.__main__.interactive_auto_tape_confirm", lambda *a, **kw: True)
    monkeypatch.setattr("kickline.__main__.interactive_tape", _fail_manual)

    cfg1 = tmp_path / "cfg_accept.json"
    rc1 = main(
        [
            "calibrate",
            "--image",
            str(tape_img_path),
            "--video",
            str(video_path),
            "--config",
            str(cfg1),
            "--ref-x",
            "600",
        ]
    )
    assert rc1 == 0
    assert abs(load_config(cfg1)["calibration"]["px_per_cm"] - 24.575) / 24.575 <= 0.01

    # 2. 自動読み取り成功 & ユーザーが c キーで手動切替 -> interactive_tape が呼ばれる
    manual_called = {"count": 0}

    def _fake_manual_tape(*args: object, **kwargs: object) -> tuple[tuple[float, float], tuple[float, float]]:
        manual_called["count"] += 1
        return (100.0, 180.0), (1100.0, 180.0)

    monkeypatch.setattr("kickline.__main__.interactive_auto_tape_confirm", lambda *a, **kw: False)
    monkeypatch.setattr("kickline.__main__.interactive_tape", _fake_manual_tape)
    monkeypatch.setattr("kickline.__main__.prompt_tape_cm", lambda: (0.0, 40.0))

    cfg2 = tmp_path / "cfg_switch.json"
    rc2 = main(
        [
            "calibrate",
            "--image",
            str(tape_img_path),
            "--video",
            str(video_path),
            "--config",
            str(cfg2),
            "--ref-x",
            "600",
        ]
    )
    assert rc2 == 0
    assert manual_called["count"] == 1
    assert math.isclose(load_config(cfg2)["calibration"]["px_per_cm"], 25.0, rel_tol=1e-6)

    # 3. 自動読み取り失敗 -> 手動クリックへフォールバック
    cfg3 = tmp_path / "cfg_fallback.json"
    rc3 = main(
        [
            "calibrate",
            "--image",
            str(blank_img_path),
            "--video",
            str(video_path),
            "--config",
            str(cfg3),
            "--ref-x",
            "600",
        ]
    )
    assert rc3 == 0
    assert manual_called["count"] == 2
    assert math.isclose(load_config(cfg3)["calibration"]["px_per_cm"], 25.0, rel_tol=1e-6)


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

    monkeypatch.setattr("kickline.__main__.interactive_auto_tape_confirm", _fail_if_called)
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
    assert "--tape auto" in err_no_args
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
