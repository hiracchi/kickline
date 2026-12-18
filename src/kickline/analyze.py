"""動画全体の白線ズレ解析オーケストレーションモジュール。"""

from __future__ import annotations

from collections.abc import Callable
import inspect
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np
import pandas as pd

from kickline.detect import LineResult, detect_line, draw_overlay, measure
from kickline.hud import HudRenderer
from kickline.io_utils import open_video, video_info
from kickline.postfilter import apply_postfilter, compute_offset_smooth
from kickline.report import summarize, write_outputs
from kickline.sections import compute_sections, section_of
from kickline.video_writer import H264Writer

_PASS1_COLUMNS: list[str] = [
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
    "width_px",
    "slope_a",
]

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
    "reject_reason",
    "raw_offset_cm",
    "width_px",
]

_MAX_CONSECUTIVE_FAILURES = 15


class AnalysisCancelled(Exception):
    """ユーザーの中止要求により解析が中断されたことを表す例外。"""


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    """中止イベントがセットされていれば AnalysisCancelled を送出する。"""
    if cancel_event is not None and cancel_event.is_set():
        raise AnalysisCancelled("解析が中止されました。")


def _emit_progress(
    progress: Callable[..., None] | None,
    done: int,
    total: int,
    stage: str,
) -> None:
    """進捗コールバックを呼び出す（2 引数・3 引数の両形式に対応）。"""
    if progress is None:
        return
    try:
        sig = inspect.signature(progress)
        params = list(sig.parameters.values())
        accepts_stage = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
        ) or len(params) >= 3
    except (TypeError, ValueError):
        accepts_stage = False

    if accepts_stage:
        progress(done, total, stage)
    else:
        progress(done, total)


def _to_rejected_result(result: LineResult) -> LineResult:
    """後処理で除去されたフレーム向けに ``ok=False`` 相当の LineResult を返す。"""
    return LineResult(
        ok=False,
        a=0.0,
        b=0.0,
        x_at_row=None,
        width_px=None,
        confidence=result.confidence,
        n_rows=result.n_rows,
        n_inliers=0,
        residual_px=result.residual_px,
    )


def run_analysis(
    video_path: str | os.PathLike[str],
    cfg: dict[str, Any],
    out_dir: str | os.PathLike[str],
    debug_video: bool = False,
    progress: Callable[[int, int], None] | Callable[[int, int, str], None] | None = None,
    hud_video: bool = False,
    cancel_event: threading.Event | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """動画全体を 2 パス方式で解析し、CSV・グラフ（および任意で動画）を出力する。

    - **パス 1（検出・計測）**: 動画を先頭から順に読み込み、全フレームの白線検出と
      計測を行う。メモリ節約のため画像自体は保持せず、各フレームの
      :class:`~kickline.detect.LineResult` と計測結果のみを保持する。
    - **後処理**: ``postfilter.enabled`` が True の場合、時間方向の整合性フィルタ
      （:func:`~kickline.postfilter.apply_postfilter`）で誤検出を除去し、
      ``offset_cm_smooth`` を再計算する。除去されたフレームは ``LineResult`` も
      ``ok=False`` 相当として扱う。
    - **パス 2（動画書き出し、``hud_video`` または ``debug_video`` 指定時のみ）**:
      動画を先頭から読み直し、確定した ``frames_df`` と ``LineResult`` を用いて
      ``hud.mp4`` / ``debug.mp4`` を書き出す。HUD のミニグラフには確定済みの
      ``offset_cm_smooth`` を使用する（直近 5 秒のみ表示）。

    Args:
        video_path: 走行動画ファイルのパス。
        cfg: 設定辞書。
        out_dir: 出力先ディレクトリパス。
        debug_video: True の場合、検出結果を重畳した確認用動画 ``debug.mp4`` を
            H.264 形式で出力する。
        progress: 進捗通知コールバック。``progress(done, total)`` または段階名付きの
            ``progress(done, total, stage)`` に対応。100 フレームごとと各パス完了時に呼ばれる。
        hud_video: True の場合、定規・区分マーカー・状態パネル・ミニグラフを重ねた
            HUD 動画 ``hud.mp4`` を H.264 形式で出力する。
        cancel_event: 中止要求を受け取るイベント。セットされた場合、処理中のフレームで
            中断して :class:`AnalysisCancelled` を送出する。

    Returns:
        ``(frames_df, summary_df)`` のタプル。

    Raises:
        FileNotFoundError: 動画ファイルが見つからない場合。
        RuntimeError: 動画の読み込みや動画の書き出しに失敗した場合。
        ValueError: 区間設定などのパラメータが不正な場合。
        NotImplementedError: 未実装の区間モード（``green`` など）が指定された場合。
        AnalysisCancelled: ``cancel_event`` がセットされて解析が中断された場合。
    """
    _check_cancelled(cancel_event)
    out_path = Path(out_dir)

    det_cfg = cfg.get("detection", {})
    min_confidence = float(det_cfg.get("min_confidence", 0.5))
    smooth_window = max(1, int(det_cfg.get("smooth_window", 5)))
    postfilter_enabled = bool(cfg.get("postfilter", {}).get("enabled", True))

    # --- パス 1: 全フレームを検出・計測 ---
    cap = open_video(video_path)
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

        cal_size = cfg.get("calibration", {}).get(
            "image_size", [info["width"], info["height"]]
        )
        out_w, out_h = int(cal_size[0]), int(cal_size[1])
        writer_fps = fps if fps > 0 else 30.0

        prev: LineResult | None = None
        consecutive_failures = 0
        frame_idx = 0
        records: list[dict[str, Any]] = []
        results: list[LineResult] = []
        last_reported: tuple[int, int] | None = None

        # 先頭から順に読み込む（シークしない）
        while True:
            _check_cancelled(cancel_event)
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
                width_px = (
                    float(result.width_px)
                    if result.width_px is not None
                    else np.nan
                )
                slope_a = float(result.a)
            else:
                line_x_px = np.nan
                offset_cm = np.nan
                offset_tire = np.nan
                angle_deg = np.nan
                width_px = np.nan
                slope_a = np.nan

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
                    "width_px": width_px,
                    "slope_a": slope_a,
                }
            )
            results.append(result)

            frame_idx += 1
            if frame_idx % 100 == 0:
                total = max(expected_frame_count, frame_idx)
                _emit_progress(progress, frame_idx, total, "パス1: 検出")
                last_reported = (frame_idx, total)

        actual_frame_count = frame_idx
        final_pair = (actual_frame_count, actual_frame_count)
        if last_reported != final_pair:
            _emit_progress(
                progress, actual_frame_count, actual_frame_count, "パス1: 検出"
            )
    finally:
        cap.release()

    # 実フレーム数に基づいて区間を確定し、各フレームへ区間名を割り当てる
    _check_cancelled(cancel_event)
    sections = compute_sections(cfg, actual_frame_count, fps)
    for rec in records:
        rec["section"] = section_of(int(rec["frame"]), sections)

    frames_df = pd.DataFrame(records, columns=_PASS1_COLUMNS)

    # 検出済みフレームの offset_cm に対する移動中央値（NaN 行は NaN のまま）
    if len(frames_df) > 0:
        frames_df["offset_cm_smooth"] = compute_offset_smooth(
            frames_df["offset_cm"], smooth_window
        )

    # 時間方向の整合性による後処理フィルタ
    if postfilter_enabled:
        frames_df = apply_postfilter(frames_df, cfg, fps)
    else:
        if len(frames_df) > 0:
            frames_df["reject_reason"] = [""] * len(frames_df)
            frames_df["raw_offset_cm"] = frames_df["offset_cm"].where(
                frames_df["detected"] == 1, np.nan
            )
        else:
            frames_df["reject_reason"] = pd.Series([], dtype="object")
            frames_df["raw_offset_cm"] = pd.Series([], dtype=float)

    frames_df = frames_df[_FRAMES_COLUMNS]

    # 後処理で除去されたフレームは LineResult を ok=False 相当として扱う
    if len(frames_df) > 0:
        for idx, reason in enumerate(frames_df["reject_reason"].tolist()):
            if reason:
                results[idx] = _to_rejected_result(results[idx])

    # --- パス 2: 動画書き出し（hud_video または debug_video のときのみ） ---
    if debug_video or hud_video:
        debug_writer: H264Writer | None = None
        hud_writer: H264Writer | None = None
        hud_renderer: HudRenderer | None = None
        cap2 = open_video(video_path)
        completed = False
        try:
            if debug_video:
                debug_writer = H264Writer(
                    out_path / "debug.mp4", writer_fps, (out_w, out_h)
                )
            if hud_video:
                hud_writer = H264Writer(
                    out_path / "hud.mp4", writer_fps, (out_w, out_h)
                )
                hud_renderer = HudRenderer(cfg, writer_fps)

            row_dicts = frames_df.to_dict("records")
            write_idx = 0
            last_reported_p2: tuple[int, int] | None = None

            while write_idx < actual_frame_count:
                _check_cancelled(cancel_event)
                ret, frame = cap2.read()
                if not ret or frame is None:
                    break

                res = results[write_idx]
                row = row_dicts[write_idx]
                measured = measure(res, cfg)

                if debug_writer is not None:
                    overlay = draw_overlay(
                        frame, res, cfg, info={**measured, "frame": write_idx}
                    )
                    debug_writer.write(overlay)

                if hud_writer is not None and hud_renderer is not None:
                    hud_frame = hud_renderer.render(frame, res, measured, row)
                    hud_writer.write(hud_frame)

                write_idx += 1
                if write_idx % 100 == 0:
                    _emit_progress(
                        progress,
                        write_idx,
                        actual_frame_count,
                        "パス2: 動画書き出し",
                    )
                    last_reported_p2 = (write_idx, actual_frame_count)

            final_p2 = (write_idx, actual_frame_count)
            if last_reported_p2 != final_p2:
                _emit_progress(
                    progress,
                    write_idx,
                    actual_frame_count,
                    "パス2: 動画書き出し",
                )
            completed = True
        finally:
            cap2.release()
            if debug_writer is not None:
                debug_writer.close(commit=completed)
            if hud_writer is not None:
                hud_writer.close(commit=completed)

    _check_cancelled(cancel_event)
    summary_df = summarize(frames_df, sections, cfg, fps)
    write_outputs(frames_df, summary_df, sections, cfg, out_path)

    return frames_df, summary_df
