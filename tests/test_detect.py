"""detect モジュールの単体テスト。"""

from __future__ import annotations

import copy
import math

import cv2
import numpy as np

from kickline.config import DEFAULT_CONFIG
from kickline.detect import LineResult, detect_line, draw_overlay, measure, white_mask


def _make_synthetic_frame(
    width: int = 1280,
    height: int = 720,
    a: float | None = 0.08,
    b: float = 580.0,
    line_width_px: float = 100.0,
    bg_bgr: tuple[int, int, int] = (60, 70, 200),
    line_bgr: tuple[int, int, int] = (250, 250, 250),
    draw_occluder: bool = True,
) -> np.ndarray:
    """テスト用の合成トラック画像を生成する。

    赤い背景に直線 ``x = a * y + b`` を中心とする白い帯を描き、必要に応じて
    マスク領域相当の黒い遮蔽物（ストップウォッチ・車体）を上描きする。
    """
    frame = np.full((height, width, 3), bg_bgr, dtype=np.uint8)
    if a is not None:
        half_w = line_width_px / 2.0
        # 水平幅が line_width_px となる平行四辺形として白線を描画
        x_top = a * 0.0 + b
        x_bot = a * float(height - 1) + b
        pts = np.array(
            [
                [x_top - half_w, 0],
                [x_top + half_w, 0],
                [x_bot + half_w, height - 1],
                [x_bot - half_w, height - 1],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(frame, [pts], line_bgr)

    if draw_occluder:
        poly = np.array(DEFAULT_CONFIG["roi"]["mask_polygons"][0], dtype=np.int32)
        cv2.fillPoly(frame, [poly], (30, 30, 30))

    return frame


def test_detect_line_synthetic_occluded() -> None:
    """赤い背景＋傾いた白い帯＋マスク遮蔽の合成画像で高精度に検出できること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    true_a = 0.08
    true_b = 580.0
    measure_y = float(cfg["calibration"]["measure_row_y"])
    true_x_at_row = true_a * measure_y + true_b

    # マスク多角形が計測ライン y=183 付近を完全に隠していても外挿で検出できる
    frame = _make_synthetic_frame(
        a=true_a, b=true_b, line_width_px=100.0, draw_occluder=True
    )
    res = detect_line(frame, cfg)

    assert res.ok is True
    assert res.x_at_row is not None
    assert res.width_px is not None
    assert abs(res.x_at_row - true_x_at_row) <= 5.0
    assert abs(res.a - true_a) <= 0.02
    assert abs(res.width_px - 100.0) <= 10.0
    assert 0.7 <= res.confidence <= 1.0
    assert res.n_inliers >= cfg["detection"]["min_rows"]


def test_detect_line_no_white_line() -> None:
    """白線のない赤い背景画像では ok=False となり measure が None を返すこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    frame = _make_synthetic_frame(a=None, draw_occluder=True)

    res = detect_line(frame, cfg)
    assert res.ok is False
    assert res.x_at_row is None
    assert res.width_px is None
    assert res.confidence == 0.0

    m = measure(res, cfg)
    assert m == {"offset_cm": None, "offset_tire": None, "angle_deg": None}


def test_white_mask_excludes_green_tape() -> None:
    """緑色のテープや横線が白線として誤検出されないこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    frame = _make_synthetic_frame(a=None, draw_occluder=True)
    # 緑テープ相当の矩形（H≒56, S≒62, 明るい緑）を上部に描画
    cv2.rectangle(frame, (550, 20), (660, 140), (183, 239, 190), thickness=-1)

    mask = white_mask(frame, cfg)
    assert np.count_nonzero(mask) == 0

    res = detect_line(frame, cfg)
    assert res.ok is False


def test_measure_signs_and_values() -> None:
    """横ズレ・タイヤ換算・角度の符号と値が仕様通りであること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    ref_x = float(cfg["calibration"]["ref_x"])
    px_per_cm = float(cfg["calibration"]["px_per_cm"])
    tire_w = float(cfg["tire_width_cm"])

    # 車体が白線より右にある（画像上では白線が基準より左） -> offset_cm > 0
    # 傾き a > 0（車体が右を向いている） -> angle_deg > 0
    res = LineResult(
        ok=True,
        a=0.1,
        b=500.0,
        x_at_row=ref_x - 2.0 * px_per_cm,
        width_px=100.0,
        confidence=0.95,
        n_rows=30,
        n_inliers=30,
        residual_px=0.5,
    )
    m = measure(res, cfg)
    assert m["offset_cm"] is not None
    assert m["offset_tire"] is not None
    assert m["angle_deg"] is not None
    assert math.isclose(m["offset_cm"], 2.0, rel_tol=1e-6)
    assert math.isclose(m["offset_tire"], 2.0 / tire_w, rel_tol=1e-6)
    assert math.isclose(m["angle_deg"], math.degrees(math.atan(0.1)), rel_tol=1e-6)


def test_detect_line_resizes_different_resolution() -> None:
    """calibration.image_size と異なる解像度の画像でも自動的にリサイズして検出できること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    true_a = -0.06
    true_b = 620.0
    measure_y = float(cfg["calibration"]["measure_row_y"])
    true_x_at_row = true_a * measure_y + true_b

    full_frame = _make_synthetic_frame(a=true_a, b=true_b, line_width_px=100.0)
    half_frame = cv2.resize(full_frame, (640, 360), interpolation=cv2.INTER_AREA)

    res = detect_line(half_frame, cfg)
    assert res.ok is True
    assert res.x_at_row is not None
    assert abs(res.x_at_row - true_x_at_row) <= 5.0
    assert abs(res.a - true_a) <= 0.02


def test_detect_line_prev_priority_and_fallback() -> None:
    """prev がある場合に近傍の白線を優先し、見つからないときは全候補へフォールバックすること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    frame = _make_synthetic_frame(a=0.0, b=220.0, line_width_px=90.0, draw_occluder=True)
    # 右側にもう 1 本白い帯を描画（こちらの方が行数が多い場合でも prev 側が選ばれるか検証）
    cv2.rectangle(frame, (1000 - 45, 0), (1000 + 45, 719), (250, 250, 250), thickness=-1)

    prev_left = LineResult(
        ok=True,
        a=0.0,
        b=230.0,
        x_at_row=230.0,
        width_px=90.0,
        confidence=0.9,
        n_rows=50,
        n_inliers=50,
        residual_px=1.0,
    )
    res_near = detect_line(frame, cfg, prev=prev_left)
    assert res_near.ok is True
    assert res_near.x_at_row is not None
    assert abs(res_near.x_at_row - 220.0) <= 5.0

    # prev 付近（x=1150）に白線がない場合はフォールバックしてどちらかの白線を検出できる
    prev_far = LineResult(
        ok=True,
        a=0.0,
        b=1150.0,
        x_at_row=1150.0,
        width_px=90.0,
        confidence=0.9,
        n_rows=50,
        n_inliers=50,
        residual_px=1.0,
    )
    res_fallback = detect_line(frame, cfg, prev=prev_far)
    assert res_fallback.ok is True
    assert res_fallback.x_at_row is not None
    assert abs(res_fallback.x_at_row - 220.0) <= 5.0 or abs(res_fallback.x_at_row - 1000.0) <= 5.0


def test_draw_overlay_returns_copy() -> None:
    """draw_overlay が元画像を破壊せず同じ解像度の BGR 画像を返すこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    frame = _make_synthetic_frame(a=0.05, b=600.0)
    original = frame.copy()

    res = detect_line(frame, cfg)
    out = draw_overlay(frame, res, cfg)

    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.array_equal(frame, original)
    assert not np.array_equal(out, original)
