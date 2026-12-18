"""動画全体の白線ズレ解析オーケストレーションモジュール。"""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

import cv2
import numpy as np
import pandas as pd

from kickline.detect import LineResult, detect_line, draw_overlay, measure
from kickline.io_utils import open_video, video_info
from kickline.report import summarize, write_outputs
from kickline.sections import compute_sections, section_of

_FRAMES_COLUMNS: list[str] = [
    "frame",
    "time_s",
    "section",
    "line_x_px",
    "offset_cm",
    "offset_tire",
    "angle_deg",
    "offset_cm_smooth",
    "confidence",
    "detected",
]

_MAX_CONSECUTIVE_FAILURES = 15


def run_analysis(
    video_path: str | os.PathLike[str],
    cfg: dict[str, Any],
    out_dir: str | os.PathLike[str],
    debug_video: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """動画全体を先頭から解析し、CSV・グラフ（および任意で確認用動画）を出力する。

    Args:
        video_path: 走行動画ファイルのパス。
        cfg: 設定辞書。
        out_dir: 出力先ディレクトリパス。
        debug_video: True の場合、検出結果を重畳した確認用動画 ``debug.mp4`` を出力する。
        progress: 進捗通知コールバック ``progress(done, total)``。
            100 フレームごとと全フレーム処理完了時に呼ばれる。

    Returns:
        ``(frames_df, summary_df)`` のタプル。

    Raises:
        FileNotFoundError: 動画ファイルが見つからない場合。
        RuntimeError: 動画の読み込みや確認用動画の書き出しに失敗した場合。
        ValueError: 区間設定などのパラメータが不正な場合。
        NotImplementedError: 未実装の区間モード（``green`` など）が指定された場合。
    """
    cap = open_video(video_path)
    out_path = Path(out_dir)

    writer: cv2.VideoWriter | None = None
    tmp_dir: Path | None = None
    tmp_video_path: Path | None = None
    completed = False

    try:
        info = video_info(cap)
        expected_frame_count = int(info["frame_count"])
        fps = float(info["fps"])

        # 設定の不備（未対応モードや不正な手動区間など）を解析前に検知する
        if expected_frame_count > 0:
            compute_sections(cfg, expected_frame_count, fps)
        else:
            mode = cfg.get("section", {}).get("mode", "whole")
            if mode == "green":
                raise NotImplementedError("緑線による自動判定は未実装です")
            if mode not in ("whole", "manual"):
                raise ValueError(f"未対応の区間モードです: {mode!r}")

        out_path.mkdir(parents=True, exist_ok=True)

        det_cfg = cfg.get("detection", {})
        min_confidence = float(det_cfg.get("min_confidence", 0.5))
        smooth_window = max(1, int(det_cfg.get("smooth_window", 5)))

        cal_size = cfg.get("calibration", {}).get(
            "image_size", [info["width"], info["height"]]
        )
        out_w, out_h = int(cal_size[0]), int(cal_size[1])

        if debug_video:
            writer_fps = fps if fps > 0 else 30.0
            tmp_dir = Path(tempfile.mkdtemp(prefix="kickline_debug_"))
            tmp_video_path = tmp_dir / "debug.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(tmp_video_path), fourcc, writer_fps, (out_w, out_h)
            )
            if not writer.isOpened():
                raise RuntimeError(
                    f"確認用動画のライターを開けませんでした: {tmp_video_path}"
                )

        prev: LineResult | None = None
        consecutive_failures = 0
        frame_idx = 0
        records: list[dict[str, Any]] = []
        last_reported: tuple[int, int] | None = None

        # 先頭から順に読み込む（シークしない）
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            result = detect_line(frame, cfg, prev)
            measured = measure(result, cfg)

            if result.ok:
                prev = result
                consecutive_failures = 0
            else:
                consecutive_failures += 1
                if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                    prev = None

            detected = bool(result.ok and result.confidence >= min_confidence)
            time_s = frame_idx / fps if fps > 0 else 0.0

            if detected:
                line_x_px = (
                    float(result.x_at_row)
                    if result.x_at_row is not None
                    else np.nan
                )
                offset_cm = (
                    float(measured["offset_cm"])
                    if measured["offset_cm"] is not None
                    else np.nan
                )
                offset_tire = (
                    float(measured["offset_tire"])
                    if measured["offset_tire"] is not None
                    else np.nan
                )
                angle_deg = (
                    float(measured["angle_deg"])
                    if measured["angle_deg"] is not None
                    else np.nan
                )
            else:
                line_x_px = np.nan
                offset_cm = np.nan
                offset_tire = np.nan
                angle_deg = np.nan

            records.append(
                {
                    "frame": frame_idx,
                    "time_s": time_s,
                    "section": "",
                    "line_x_px": line_x_px,
                    "offset_cm": offset_cm,
                    "offset_tire": offset_tire,
                    "angle_deg": angle_deg,
                    "offset_cm_smooth": np.nan,
                    "confidence": float(result.confidence),
                    "detected": 1 if detected else 0,
                }
            )

            if writer is not None:
                overlay = draw_overlay(
                    frame, result, cfg, info={**measured, "frame": frame_idx}
                )
                if overlay.shape[1] != out_w or overlay.shape[0] != out_h:
                    overlay = cv2.resize(overlay, (out_w, out_h))
                writer.write(overlay)

            frame_idx += 1
            if progress is not None and frame_idx % 100 == 0:
                total = max(expected_frame_count, frame_idx)
                progress(frame_idx, total)
                last_reported = (frame_idx, total)

        actual_frame_count = frame_idx
        if progress is not None:
            final_pair = (actual_frame_count, actual_frame_count)
            if last_reported != final_pair:
                progress(actual_frame_count, actual_frame_count)

        # 実フレーム数に基づいて区間を確定し、各フレームへ区間名を割り当てる
        sections = compute_sections(cfg, actual_frame_count, fps)
        for rec in records:
            rec["section"] = section_of(int(rec["frame"]), sections)

        frames_df = pd.DataFrame(records, columns=_FRAMES_COLUMNS)

        # detected フレームの offset_cm に対する移動中央値（NaN 行は NaN のまま）
        if len(frames_df) > 0:
            smoothed = (
                frames_df["offset_cm"]
                .rolling(window=smooth_window, center=True, min_periods=1)
                .median()
            )
            frames_df["offset_cm_smooth"] = smoothed.where(
                frames_df["offset_cm"].notna(), np.nan
            )

        summary_df = summarize(frames_df, sections, cfg, fps)
        write_outputs(frames_df, summary_df, sections, cfg, out_path)
        completed = True
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            if completed and tmp_video_path is not None and tmp_video_path.exists():
                shutil.move(str(tmp_video_path), str(out_path / "debug.mp4"))
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return frames_df, summary_df
