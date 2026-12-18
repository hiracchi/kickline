"""api モジュール（run_calibration / run_analyze / 中止処理）の単体テスト。"""

from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import threading

import cv2
import numpy as np
import pandas as pd
import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_calibration import (  # noqa: E402
    _make_body_frame,
    _make_tape_image,
    _write_synthetic_video,
)

from kickline import analyze as analyze_mod  # noqa: E402
from kickline.api import AnalysisCancelled, run_analyze, run_calibration  # noqa: E402
from kickline.config import DEFAULT_CONFIG, load_config, save_config  # noqa: E402
from kickline.io_utils import imwrite_unicode  # noqa: E402


def _make_white_line_video(
    path: Path,
    *,
    n_frames: int = 12,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
) -> None:
    """画面中央付近に白線を含む短い合成動画を書き出す。"""
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        frame = np.full((height, width, 3), (60, 70, 180), dtype=np.uint8)
        cx = 590 + (i % 3) - 1
        cv2.rectangle(
            frame,
            (cx - 50, 0),
            (cx + 50, height - 1),
            (245, 245, 245),
            thickness=-1,
        )
        frames.append(frame)
    _write_synthetic_video(path, frames, fps=fps)


def test_run_calibration_auto_saves_config_and_returns_previews(tmp_path: Path) -> None:
    """run_calibration(tape='auto') が設定と確認用画像を保存し結果辞書を返すこと。"""
    true_px_per_cm = 24.575
    true_y = 183.0
    true_ref_x = 610.0

    ref_img_path = tmp_path / "寸法基準.png"
    ref_img = _make_tape_image(
        width=1280,
        height=720,
        px_per_cm=true_px_per_cm,
        center_y=true_y,
        include_body=True,
        body_center_x=true_ref_x,
    )
    imwrite_unicode(ref_img_path, ref_img)

    video_path = tmp_path / "走行動画.mp4"
    _write_synthetic_video(video_path, [_make_body_frame() for _ in range(8)])

    config_path = tmp_path / "config.json"
    preview_dir = tmp_path / "previews"

    result = run_calibration(
        image_path=ref_img_path,
        video_path=video_path,
        config_path=config_path,
        tape="auto",
        body_source="image",
        preview_dir=preview_dir,
    )

    # 返却辞書の主要キーと値の検証
    assert abs(result["px_per_cm"] - true_px_per_cm) / true_px_per_cm <= 0.01
    assert abs(result["measure_row_y"] - true_y) <= 3.0
    assert abs(result["ref_x"] - true_ref_x) <= 5.0
    assert result["spread_px"] is not None
    assert result["spread_px"] <= 5.0

    tape_info = result["tape"]
    assert tape_info["method"] in ("red_labels", "red_labels+ticks")
    assert tape_info["n_marks"] >= 4
    assert 0.8 <= tape_info["confidence"] <= 1.0

    assert Path(result["config_path"]) == config_path
    assert config_path.exists()
    assert Path(result["tape_preview_path"]).exists()
    assert Path(result["body_preview_path"]).exists()

    assert isinstance(result["tape_preview_image"], np.ndarray)
    assert isinstance(result["body_preview_image"], np.ndarray)
    assert result["tape_preview_image"].shape == (720, 1280, 3)
    assert result["body_preview_image"].shape == (720, 1280, 3)

    # 保存された config.json の内容を確認
    saved = load_config(config_path)
    cal = saved["calibration"]
    assert cal["image_size"] == [1280, 720]
    assert math.isclose(cal["px_per_cm"], result["px_per_cm"], rel_tol=1e-9)
    assert math.isclose(cal["measure_row_y"], result["measure_row_y"], abs_tol=1e-9)
    assert math.isclose(cal["ref_x"], result["ref_x"], abs_tol=1e-9)


def test_run_calibration_manual_tape_and_ref_x(tmp_path: Path) -> None:
    """run_calibration に手動の 6 要素タプルと ref_x を渡して計算・保存できること。"""
    ref_img_path = tmp_path / "ref_1080p.png"
    imwrite_unicode(ref_img_path, _make_body_frame(width=1920, height=1080))

    video_path = tmp_path / "run_720p.mp4"
    _write_synthetic_video(video_path, [_make_body_frame() for _ in range(6)])

    config_path = tmp_path / "config.json"

    result = run_calibration(
        image_path=ref_img_path,
        video_path=video_path,
        config_path=config_path,
        tape=(168.0, 274.5, 30.0, 1642.5, 274.5, 70.0),
        ref_x=595.0,
    )

    assert math.isclose(result["px_per_cm"], 983.0 / 40.0, rel_tol=1e-6)
    assert math.isclose(result["measure_row_y"], 183.0, abs_tol=1e-6)
    assert math.isclose(result["ref_x"], 595.0, abs_tol=1e-9)
    assert result["tape"]["method"] == "manual"
    assert config_path.exists()
    assert (tmp_path / "calib_tape.png").exists()
    assert (tmp_path / "calib_body.png").exists()


def test_run_analyze_returns_expected_dict_and_reports_progress(tmp_path: Path) -> None:
    """run_analyze が結果辞書を返し progress(stage, done, total) を呼ぶこと。"""
    video_path = tmp_path / "short_run.mp4"
    _make_white_line_video(video_path, n_frames=10)

    config_path = tmp_path / "config.json"
    save_config(config_path, copy.deepcopy(DEFAULT_CONFIG))

    out_dir = tmp_path / "out_result"
    progress_calls: list[tuple[str, int, int]] = []

    def _progress(stage: str, done: int, total: int) -> None:
        progress_calls.append((stage, done, total))

    result = run_analyze(
        video_path=video_path,
        config_path=config_path,
        out_dir=out_dir,
        hud=False,
        debug_video=False,
        postfilter=True,
        progress=_progress,
    )

    assert isinstance(result["frames_df"], pd.DataFrame)
    assert isinstance(result["summary_df"], pd.DataFrame)
    assert len(result["frames_df"]) == 10
    assert len(result["summary_df"]) == 1
    assert result["out_dir"] == out_dir
    assert set(result["rejected"].keys()) == {"total", "jump", "width", "isolated"}
    assert (out_dir / "frames.csv").exists()
    assert (out_dir / "summary.csv").exists()

    assert len(progress_calls) >= 1
    stage, done, total = progress_calls[-1]
    assert isinstance(stage, str)
    assert done == 10
    assert total == 10


def test_run_analyze_cancel_event_raises_analysis_cancelled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cancel_event がセットされたとき解析が中断され AnalysisCancelled が送出されること。"""
    video_path = tmp_path / "cancel_test.mp4"
    _make_white_line_video(video_path, n_frames=12)

    config_path = tmp_path / "config.json"
    save_config(config_path, copy.deepcopy(DEFAULT_CONFIG))

    # 1. 開始前にセット済みの場合、即座に AnalysisCancelled になること
    pre_cancelled = threading.Event()
    pre_cancelled.set()
    with pytest.raises(AnalysisCancelled):
        run_analyze(
            video_path=video_path,
            config_path=config_path,
            out_dir=tmp_path / "out_pre",
            cancel_event=pre_cancelled,
        )

    # 2. 解析の途中でセットされた場合、残りフレームを処理せず中断すること
    mid_cancel = threading.Event()
    real_detect_line = analyze_mod.detect_line
    processed = {"count": 0}

    def _cancelling_detect_line(*args: object, **kwargs: object) -> object:
        processed["count"] += 1
        res = real_detect_line(*args, **kwargs)  # type: ignore[arg-type]
        if processed["count"] >= 3:
            mid_cancel.set()
        return res

    monkeypatch.setattr(analyze_mod, "detect_line", _cancelling_detect_line)

    out_mid = tmp_path / "out_mid"
    with pytest.raises(AnalysisCancelled):
        run_analyze(
            video_path=video_path,
            config_path=config_path,
            out_dir=out_mid,
            cancel_event=mid_cancel,
        )

    assert processed["count"] == 3
    assert not (out_mid / "frames.csv").exists()
