"""動画全体の白線ズレ解析オーケストレーションモジュール。"""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kickline.detect import LineResult, detect_line, draw_overlay, measure
from kickline.hud import HudRenderer
from kickline.io_utils import open_video, video_info
from kickline.report import summarize, write_outputs
from kickline.sections import Section, compute_sections, section_of
from kickline.video_writer import H264Writer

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


def _provisional_section(
    frame_idx: int,
    time_s: float,
    cfg: dict[str, Any],
    pre_sections: list[Section] | None,
) -> str:
    """単一パス中の HUD 描画用に、現在フレームの暫定区間名を返す。"""
    if pre_sections is not None:
        return section_of(frame_idx, pre_sections)
    sec_cfg = cfg.get("section", {})
    mode = sec_cfg.get("mode", "whole")
    if mode == "whole":
        return "全体"
    if mode == "manual":
        for item in sec_cfg.get("manual", []):
            if isinstance(item, dict) and float(item["start_s"]) <= time_s < float(item["end_s"]):
                return str(item["name"])
    return ""


def run_analysis(
    video_path: str | os.PathLike[str],
    cfg: dict[str, Any],
    out_dir: str | os.PathLike[str],
    debug_video: bool = False,
    progress: Callable[[int, int], None] | None = None,
    hud_video: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """動画全体を先頭から解析し、CSV・グラフ（および任意で確認用・HUD 動画）を出力する。

    Note:
        ``frames_df`` の ``offset_cm_smooth`` は全フレーム解析後に中央寄せの移動中央値で
        算出されるが、``hud_video=True`` 時の HUD 動画（``hud.mp4``）のミニグラフでは
        単一パスで描画できるよう、同じ窓幅（``detection.smooth_window``）による
        「過去のみの移動中央値」で平滑化値を近似する（未来フレームは使用しない）。

    Args:
        video_path: 走行動画ファイルのパス。
        cfg: 設定辞書。
        out_dir: 出力先ディレクトリパス。
        debug_video: True の場合、検出結果を重畳した確認用動画 ``debug.mp4`` を
            H.264 形式で出力する。
        progress: 進捗通知コールバック ``progress(done, total)``。
            100 フレームごとと全フレーム処理完了時に呼ばれる。
        hud_video: True の場合、定規・区分マーカー・状態パネル・ミニグラフを重ねた
            HUD 動画 ``hud.mp4`` を H.264 形式で出力する。

    Returns:
        ``(frames_df, summary_df)`` のタプル。

    Raises:
        FileNotFoundError: 動画ファイルが見つからない場合。
        RuntimeError: 動画の読み込みや動画の書き出しに失敗した場合。
        ValueError: 区間設定などのパラメータが不正な場合。
        NotImplementedError: 未実装の区間モード（``green`` など）が指定された場合。
    """
    cap = open_video(video_path)
    out_path = Path(out_dir)

    debug_writer: H264Writer | None = None
    hud_writer: H264Writer | None = None
    hud_renderer: HudRenderer | None = None
    completed = False

    try:
        info = video_info(cap)
        expected_frame_count = int(info["frame_count"])
        fps = float(info["fps"])

        # 設定の不備（未対応モードや不正な手動区間など）を解析前に検知する
        pre_sections: list[Section] | None = None
        if expected_frame_count > 0:
            pre_sections = compute_sections(cfg, expected_frame_count, fps)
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

        writer_fps = fps if fps > 0 else 30.0
        if debug_video:
            debug_writer = H264Writer(
                out_path / "debug.mp4", writer_fps, (out_w, out_h)
            )
        if hud_video:
            hud_writer = H264Writer(
                out_path / "hud.mp4", writer_fps, (out_w, out_h)
            )
            hud_renderer = HudRenderer(cfg, writer_fps)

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

            record: dict[str, Any] = {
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
            records.append(record)

            if debug_writer is not None:
                overlay = draw_overlay(
                    frame, result, cfg, info={**measured, "frame": frame_idx}
                )
                debug_writer.write(overlay)

            if hud_writer is not None and hud_renderer is not None:
                hud_row = {
                    **record,
                    "section": _provisional_section(
                        frame_idx, time_s, cfg, pre_sections
                    ),
                }
                hud_frame = hud_renderer.render(frame, result, measured, hud_row)
                hud_writer.write(hud_frame)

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
        if debug_writer is not None:
            debug_writer.close(commit=completed)
        if hud_writer is not None:
            hud_writer.close(commit=completed)

    return frames_df, summary_df
