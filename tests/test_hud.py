"""HUD 描画（hud.py）および H.264 動画書き出し（video_writer.py）の単体テスト。"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from kickline.config import DEFAULT_CONFIG
from kickline.detect import LineResult, measure
from kickline.hud import HudRenderer, offset_cm_to_x, x_to_offset_cm
from kickline.video_writer import H264Writer


def _make_blank_frame(width: int = 1280, height: int = 720) -> np.ndarray:
    """テスト用の合成 BGR フレームを生成する。"""
    frame = np.full((height, width, 3), (60, 75, 190), dtype=np.uint8)
    cv2.rectangle(frame, (540, 0), (640, height - 1), (245, 245, 245), thickness=-1)
    return frame


def _make_detected_result(
    cfg: dict,
    offset_cm: float = 3.2,
    a: float = 0.04,
    width_px: float = 100.0,
    confidence: float = 0.95,
) -> LineResult:
    """指定した横ズレ [cm] に対応する合成 LineResult を生成する。"""
    cal = cfg["calibration"]
    ref_x = float(cal["ref_x"])
    px_per_cm = float(cal["px_per_cm"])
    row_y = float(cal["measure_row_y"])
    x_at_row = ref_x - offset_cm * px_per_cm
    b = x_at_row - a * row_y
    return LineResult(
        ok=True,
        a=a,
        b=b,
        x_at_row=x_at_row,
        width_px=width_px,
        confidence=confidence,
        n_rows=40,
        n_inliers=38,
        residual_px=1.2,
    )


def _make_lost_result() -> LineResult:
    """未検出（LOST）状態の合成 LineResult を生成する。"""
    return LineResult(
        ok=False,
        a=0.0,
        b=0.0,
        x_at_row=None,
        width_px=None,
        confidence=0.12,
        n_rows=2,
        n_inliers=0,
        residual_px=0.0,
    )


@pytest.mark.parametrize("offset_cm", [-25.0, -10.0, -5.0, 0.0, 3.2, 5.0, 12.5, 20.0])
def test_ruler_tick_position_formula(offset_cm: float) -> None:
    """定規の目盛位置関数（値 v -> x）が x = ref_x - v * px_per_cm と一致すること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    ref_x = float(cfg["calibration"]["ref_x"])
    px_per_cm = float(cfg["calibration"]["px_per_cm"])

    expected_x = ref_x - offset_cm * px_per_cm
    actual_x = offset_cm_to_x(offset_cm, ref_x, px_per_cm)
    assert math.isclose(actual_x, expected_x, rel_tol=1e-9, abs_tol=1e-9)

    # 逆変換と HudRenderer.offset_to_x の整合性
    assert math.isclose(
        x_to_offset_cm(actual_x, ref_x, px_per_cm), offset_cm, rel_tol=1e-9, abs_tol=1e-9
    )
    renderer = HudRenderer(cfg, fps=30.0)
    assert math.isclose(
        renderer.offset_to_x(offset_cm), expected_x, rel_tol=1e-9, abs_tol=1e-9
    )


def test_hud_render_detected_and_lost() -> None:
    """検出あり・未検出（LOST）の両フレームで同じサイズの BGR 画像を返し例外が出ないこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    fps = 30.0
    renderer = HudRenderer(cfg, fps=fps)
    frame = _make_blank_frame(1280, 720)
    original = frame.copy()

    # 1. 初回から未検出（直前値なし）でも例外が出ないこと
    lost_res = _make_lost_result()
    lost_meas = measure(lost_res, cfg)
    lost_row = {
        "frame": 0,
        "time_s": 0.0,
        "section": "全体",
        "offset_cm": np.nan,
        "offset_cm_smooth": np.nan,
        "confidence": lost_res.confidence,
        "detected": 0,
    }
    out_initial_lost = renderer.render(frame, lost_res, lost_meas, lost_row)
    assert out_initial_lost.shape == frame.shape
    assert out_initial_lost.dtype == np.uint8
    assert np.array_equal(frame, original)
    assert not np.array_equal(out_initial_lost, original)

    # 2. 検出ありフレーム（緑/黄/赤の各区分を通過しつつ履歴を蓄積）
    offsets = [3.2, 12.5, -22.0, -4.0]
    for idx, off_cm in enumerate(offsets, start=1):
        det_res = _make_detected_result(cfg, offset_cm=off_cm)
        det_meas = measure(det_res, cfg)
        det_row = {
            "frame": idx,
            "time_s": idx / fps,
            "section": "全体",
            "offset_cm": det_meas["offset_cm"],
            "offset_cm_smooth": np.nan if idx % 2 == 1 else off_cm,
            "confidence": det_res.confidence,
            "detected": 1,
        }
        out_det = renderer.render(frame, det_res, det_meas, det_row)
        assert out_det.shape == frame.shape
        assert out_det.dtype == np.uint8
        assert np.array_equal(frame, original)
        assert not np.array_equal(out_det, original)

    # 3. 検出後の未検出フレーム（直前値あり + LOST 表示 + ミニグラフ線途切れ）
    lost_row_after = {
        "frame": 5,
        "time_s": 5 / fps,
        "section": "全体",
        "offset_cm": np.nan,
        "offset_cm_smooth": np.nan,
        "confidence": lost_res.confidence,
        "detected": 0,
    }
    out_lost_after = renderer.render(frame, lost_res, lost_meas, lost_row_after)
    assert out_lost_after.shape == frame.shape
    assert out_lost_after.dtype == np.uint8
    assert np.array_equal(frame, original)


def test_hud_render_rejected_displays_reason() -> None:
    """後処理で除去されたフレームは LOST ではなく REJECTED (<理由>) として描画されること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    frame = _make_blank_frame(1280, 720)
    lost_res = _make_lost_result()
    lost_meas = measure(lost_res, cfg)

    renderer_lost = HudRenderer(cfg, fps=30.0)
    row_lost = {
        "frame": 10,
        "time_s": 10 / 30.0,
        "section": "全体",
        "offset_cm": np.nan,
        "offset_cm_smooth": np.nan,
        "confidence": 0.53,
        "detected": 0,
        "reject_reason": "",
    }
    out_lost = renderer_lost.render(frame, lost_res, lost_meas, row_lost)

    renderer_rej = HudRenderer(cfg, fps=30.0)
    row_rej = {
        **row_lost,
        "reject_reason": "jump",
    }
    out_rej = renderer_rej.render(frame, lost_res, lost_meas, row_rej)

    assert out_rej.shape == frame.shape
    assert out_rej.dtype == np.uint8
    # 左上状態パネル領域が LOST と異なる描画（REJECTED (jump)）になっていること
    assert not np.array_equal(out_lost[12:180, 12:340], out_rej[12:180, 12:340])


def test_hud_render_custom_bins_and_section_labels() -> None:
    """カスタム bins_tire と日本語/ASCII 混在区間名で正しく動作すること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["bins_tire"] = [-3.0, -1.5, 0.0, 1.5, 3.0]
    cfg["section"] = {
        "mode": "manual",
        "manual": [
            {"name": "スタート〜POINT1", "start_s": 0.0, "end_s": 5.0},
            {"name": "POINT1-POINT2", "start_s": 5.0, "end_s": 10.0},
        ],
    }

    renderer = HudRenderer(cfg, fps=30.0)
    assert renderer._format_section_label("スタート〜POINT1") == "section 1"
    assert renderer._format_section_label("POINT1-POINT2") == "POINT1-POINT2"
    assert renderer._format_section_label("未登録の日本語区間") == "section 2"

    frame = _make_blank_frame(1280, 720)
    res = _make_detected_result(cfg, offset_cm=18.0)
    meas = measure(res, cfg)
    row = {
        "frame": 10,
        "time_s": 10 / 30.0,
        "section": "スタート〜POINT1",
        "offset_cm": meas["offset_cm"],
        "offset_cm_smooth": meas["offset_cm"],
        "confidence": res.confidence,
        "detected": 1,
    }
    out = renderer.render(frame, res, meas, row)
    assert out.shape == (720, 1280, 3)
    assert out.dtype == np.uint8


def test_hud_render_resizes_to_calibration_size() -> None:
    """入力解像度が calibration.image_size と異なる場合、キャリブレーション解像度で返すこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    renderer = HudRenderer(cfg, fps=30.0)
    small_frame = _make_blank_frame(640, 360)
    res = _make_detected_result(cfg, offset_cm=0.0)
    meas = measure(res, cfg)
    row = {
        "frame": 0,
        "time_s": 0.0,
        "section": "全体",
        "offset_cm": meas["offset_cm"],
        "offset_cm_smooth": np.nan,
        "confidence": res.confidence,
        "detected": 1,
    }
    out = renderer.render(small_frame, res, meas, row)
    assert out.shape == (720, 1280, 3)


def test_hud_marker_avoids_ruler_numbers_and_clips_edge_labels() -> None:
    """区分マーカー縦線が定規数値に重ならず、画面端で切れる数値ラベルを描かないこと。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    renderer = HudRenderer(cfg, fps=30.0)
    row_y = int(round(renderer.measure_row_y))

    frame = np.full((720, 1280, 3), 120, dtype=np.uint8)
    res = _make_detected_result(cfg, offset_cm=3.2, a=0.0, width_px=40.0)
    meas = measure(res, cfg)
    row = {
        "frame": 1,
        "time_s": 1 / 30.0,
        "section": "全体",
        "offset_cm": meas["offset_cm"],
        "offset_cm_smooth": meas["offset_cm"],
        "confidence": res.confidence,
        "detected": 1,
    }
    out = renderer.render(frame, res, meas, row)

    # +1T (10 cm) のマーカー位置 x = 590 - 10 * 24.6 = 344
    bx = int(round(renderer.offset_to_x(10.0)))
    upper_patch = out[row_y - 32 : row_y - 16, bx - 1 : bx + 2]
    is_yellow_upper = (
        (upper_patch[:, :, 0] < 40)
        & (upper_patch[:, :, 1] > 180)
        & (upper_patch[:, :, 2] > 200)
    )
    assert np.any(is_yellow_upper)

    # 同じ x の数値ラベル領域 (+10) には黄色マーカー線が描かれない
    num_patch = out[row_y + 13 : row_y + 26, bx - 2 : bx + 3]
    is_yellow_num = (
        (num_patch[:, :, 0] < 40)
        & (num_patch[:, :, 1] > 180)
        & (num_patch[:, :, 2] > 200)
    )
    assert not np.any(is_yellow_num)

    # 画面左端 x=2 にある +5cm ラベルは切れるため描かれない
    edge_cfg = copy.deepcopy(DEFAULT_CONFIG)
    edge_cfg["calibration"]["ref_x"] = 125.0
    edge_renderer = HudRenderer(edge_cfg, fps=30.0)
    edge_res = _make_detected_result(edge_cfg, offset_cm=0.0, a=0.0, width_px=40.0)
    edge_meas = measure(edge_res, edge_cfg)
    edge_row = {
        "frame": 1,
        "time_s": 1 / 30.0,
        "section": "全体",
        "offset_cm": edge_meas["offset_cm"],
        "offset_cm_smooth": edge_meas["offset_cm"],
        "confidence": edge_res.confidence,
        "detected": 1,
    }
    edge_out = edge_renderer.render(frame, edge_res, edge_meas, edge_row)
    assert int(edge_out[row_y + 15 : row_y + 26, 0:25].max()) < 100


def test_hud_offset_label_background_near_tip_and_clipped() -> None:
    """ズレ量ラベルが半透明黒背景付きで矢印先端付近に描かれ、画面端でクリップされること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    renderer = HudRenderer(cfg, fps=30.0)
    row_y = int(round(renderer.measure_row_y))

    bright_frame = np.full((720, 1280, 3), 220, dtype=np.uint8)
    res = _make_detected_result(cfg, offset_cm=12.0, a=0.04, width_px=10.0)
    meas = measure(res, cfg)
    row = {
        "frame": 2,
        "time_s": 2 / 30.0,
        "section": "全体",
        "offset_cm": meas["offset_cm"],
        "offset_cm_smooth": meas["offset_cm"],
        "confidence": res.confidence,
        "detected": 1,
    }
    out = renderer.render(bright_frame, res, meas, row)

    x_tip = int(round(renderer.offset_to_x(12.0)))
    # 矢印先端付近のラベル背景は元の 220 より暗く合成される
    tip_label_patch = out[row_y + 33 : row_y + 58, x_tip - 5 : x_tip + 6]
    assert int(tip_label_patch.min()) < 120
    # 基準線寄り (x=500) にはラベル背景が広がらない
    assert np.array_equal(out[row_y + 35, 500], np.array([220, 220, 220], dtype=np.uint8))

    # 画面外に大きくはみ出す位置でも例外なくクリップ描画される
    for extreme_offset in (30.0, -30.0):
        ext_res = _make_detected_result(cfg, offset_cm=extreme_offset, a=0.0, width_px=10.0)
        ext_meas = measure(ext_res, cfg)
        ext_row = {
            "frame": 3,
            "time_s": 3 / 30.0,
            "section": "全体",
            "offset_cm": ext_meas["offset_cm"],
            "offset_cm_smooth": ext_meas["offset_cm"],
            "confidence": ext_res.confidence,
            "detected": 1,
        }
        ext_out = renderer.render(bright_frame, ext_res, ext_meas, ext_row)
        assert ext_out.shape == (720, 1280, 3)
        assert ext_out.dtype == np.uint8


def test_h264_writer_unicode_path_roundtrip(tmp_path: Path) -> None:
    """日本語を含むパスに H264Writer で書き出した MP4 を cv2.VideoCapture で読めてフレーム数が一致すること。"""
    out_path = tmp_path / "走行動画_テスト" / "確認用HUD_出力.mp4"
    width, height = 320, 240
    n_frames = 8
    fps = 30.0

    with H264Writer(out_path, fps=fps, size=(width, height)) as writer:
        for i in range(n_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = (i * 30) % 256
            frame[:, :, 1] = 120
            frame[:, :, 2] = 200 - i * 20
            cv2.putText(
                frame,
                f"frame {i}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
            )
            writer.write(frame)

    assert out_path.exists()
    assert out_path.stat().st_size > 0

    cap = cv2.VideoCapture(str(out_path))
    try:
        assert cap.isOpened()
        read_count = 0
        while True:
            ret, img = cap.read()
            if not ret or img is None:
                break
            assert img.shape == (height, width, 3)
            read_count += 1
        assert read_count == n_frames
    finally:
        cap.release()


def test_h264_writer_discards_on_exception(tmp_path: Path) -> None:
    """コンテキスト内で例外が発生した場合、出力先に不完全な MP4 を残さないこと。"""
    out_path = tmp_path / "異常終了テスト" / "broken.mp4"
    with pytest.raises(RuntimeError, match="意図的な中断"):
        with H264Writer(out_path, fps=30.0, size=(160, 120)) as writer:
            writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            raise RuntimeError("意図的な中断")

    assert not out_path.exists()
