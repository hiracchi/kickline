"""CLI と GUI から共通で利用するキャリブレーション・解析 API モジュール。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import math
import os
from pathlib import Path
import threading
from typing import Any
import unicodedata

import cv2
import numpy as np

from kickline.analyze import AnalysisCancelled, run_analysis
from kickline.calibration import (
    auto_tape_scale,
    draw_auto_tape_preview,
    draw_body_preview,
    draw_tape_preview,
    estimate_body_centerline,
    estimate_body_centerline_from_image,
    load_reference_image,
    scale_point,
    tape_scale,
)
from kickline.config import DEFAULT_CONFIG, load_config, save_config
from kickline.io_utils import imwrite_unicode, open_video, resolve_path, video_info

__all__ = [
    "AnalysisCancelled",
    "default_out_dir",
    "run_analyze",
    "run_calibration",
]


def default_out_dir(video_path: Path) -> Path:
    """入力動画パスから解析の既定出力先ディレクトリパスを生成する。"""
    # macOS 由来の NFD ファイル名でも Linux/Windows から開きやすいよう NFC に正規化する
    folder_name = unicodedata.normalize("NFC", f"{video_path.stem}_result")
    return video_path.parent / folder_name


def _read_video_size_and_frame(
    video_path: str | os.PathLike[str],
) -> tuple[int, int, np.ndarray]:
    """走行動画の解像度 (width, height) と確認用の代表フレームを 1 枚取得する。"""
    cap = open_video(video_path)
    try:
        info = video_info(cap)
        frame_count = int(info["frame_count"])
        frame: np.ndarray | None = None

        if frame_count > 0:
            mid_idx = frame_count // 2
            cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
            ret, candidate = cap.read()
            if ret and candidate is not None:
                frame = candidate

        if frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, candidate = cap.read()
            if ret and candidate is not None:
                frame = candidate

        if frame is None:
            raise RuntimeError(f"動画からフレームを読み込めませんでした: {video_path}")

        vid_h, vid_w = frame.shape[:2]
        return int(vid_w), int(vid_h), frame
    finally:
        cap.release()


def _scale_auto_tape_result(
    result: dict[str, Any],
    src_size: Sequence[int | float],
    dst_size: Sequence[int | float],
) -> dict[str, Any]:
    """巻尺自動読み取り結果（座標・直線・縮尺）を動画解像度へ変換する。"""
    src_w, src_h = float(src_size[0]), float(src_size[1])
    dst_w, dst_h = float(dst_size[0]), float(dst_size[1])
    sx = dst_w / src_w
    sy = dst_h / src_h

    c_src = float(result["tape_line"][0])
    d_src = float(result["tape_line"][1])
    c_dst = c_src * (sy / sx)
    d_dst = d_src * sy

    _, measure_row_y = scale_point(
        (0.5 * src_w, float(result["measure_row_y"])),
        src_size,
        dst_size,
    )
    scale_along = math.hypot(sx, sy * c_src) / math.hypot(1.0, c_src)
    px_per_cm = float(result["px_per_cm"]) * scale_along
    marks_dst = [
        list(scale_point(pt, src_size, dst_size)) for pt in result.get("marks", [])
    ]

    return {
        **result,
        "px_per_cm": float(px_per_cm),
        "measure_row_y": float(measure_row_y),
        "tape_line": [float(c_dst), float(d_dst)],
        "marks": marks_dst,
    }


def _parse_tape_tuple(
    tape: Sequence[float],
) -> tuple[tuple[float, float], float, tuple[float, float], float]:
    """6 要素の巻尺指定 ``(x1, y1, cm1, x2, y2, cm2)`` を検証して分解する。"""
    if len(tape) != 6:
        raise ValueError(
            "tape は (x1, y1, cm1, x2, y2, cm2) の 6 要素で指定してください。"
        )
    try:
        vals = [float(v) for v in tape]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"tape の数値を解釈できませんでした: {tape!r}") from exc

    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"tape に不正な数値が含まれています: {tape!r}")

    x1, y1, cm1, x2, y2, cm2 = vals
    return (x1, y1), cm1, (x2, y2), cm2


def _run_calibration_impl(
    image_path: str | os.PathLike[str],
    video_path: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    *,
    tape: str | Sequence[float] | None = "auto",
    ref_x: float | None = None,
    body_source: str = "image",
    preview_dir: str | os.PathLike[str] | None = None,
    interactive_tape_confirm: Callable[[np.ndarray, dict[str, Any]], bool] | None = None,
    interactive_tape_select: Callable[
        [np.ndarray],
        tuple[tuple[float, float], float, tuple[float, float], float],
    ]
    | None = None,
    interactive_body_confirm: Callable[
        [np.ndarray, dict[str, Any], dict[str, Any]],
        tuple[float, list[list[float]]],
    ]
    | None = None,
    on_tape_message: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """キャリブレーションの共通実装（自動モードおよび CLI 対話モード共用）。"""
    if ref_x is not None:
        ref_x = float(ref_x)
        if not math.isfinite(ref_x):
            raise ValueError("ref_x には有限な数値を指定してください。")

    if body_source not in ("image", "video"):
        raise ValueError(
            f"body_source は 'image' または 'video' を指定してください: {body_source!r}"
        )

    tape_is_auto = False
    manual_points: (
        tuple[tuple[float, float], float, tuple[float, float], float] | None
    ) = None

    if tape is None:
        tape_is_auto = True
    elif isinstance(tape, str):
        if tape.strip().lower() == "auto":
            tape_is_auto = True
        else:
            raise ValueError(
                'tape には "auto"、None、または 6 要素の座標タプルを指定してください。'
            )
    else:
        manual_points = _parse_tape_tuple(tape)

    cfg = load_config(config_path)
    ref_img = load_reference_image(image_path)
    vid_w, vid_h, sample_frame = _read_video_size_and_frame(video_path)
    img_h, img_w = ref_img.shape[:2]

    # 1. 巻尺による縮尺と計測ラインの取得
    auto_result_img: dict[str, Any] | None = None
    auto_result_vid: dict[str, Any] | None = None
    p1_vid: tuple[float, float] | None = None
    p2_vid: tuple[float, float] | None = None
    cm1 = 0.0
    cm2 = 0.0

    if tape_is_auto:
        if interactive_tape_confirm is not None and interactive_tape_select is not None:
            candidate: dict[str, Any] | None = None
            try:
                candidate = auto_tape_scale(ref_img)
            except RuntimeError as exc:
                if on_tape_message is not None:
                    on_tape_message(
                        f"巻尺の自動読み取りに失敗しました（{exc}）。手動クリックへ切り替えます。"
                    )

            if candidate is not None:
                if interactive_tape_confirm(ref_img, candidate):
                    auto_result_img = candidate
                elif on_tape_message is not None:
                    on_tape_message(
                        "手動クリックによる巻尺キャリブレーションへ切り替えます。"
                    )

            if auto_result_img is None:
                manual_points = interactive_tape_select(ref_img)
        else:
            auto_result_img = auto_tape_scale(ref_img)

    if auto_result_img is not None:
        auto_result_vid = _scale_auto_tape_result(
            auto_result_img, (img_w, img_h), (vid_w, vid_h)
        )
        px_per_cm = float(auto_result_vid["px_per_cm"])
        measure_row_y = float(auto_result_vid["measure_row_y"])
    else:
        assert manual_points is not None
        p1_img, cm1, p2_img, cm2 = manual_points
        p1_vid = scale_point(p1_img, (img_w, img_h), (vid_w, vid_h))
        p2_vid = scale_point(p2_img, (img_w, img_h), (vid_w, vid_h))
        px_per_cm, measure_row_y = tape_scale(p1_vid, p2_vid, cm1, cm2)

    cal_cfg = cfg.setdefault("calibration", {})
    cal_cfg["image_size"] = [int(vid_w), int(vid_h)]
    cal_cfg["px_per_cm"] = float(px_per_cm)
    cal_cfg["measure_row_y"] = float(measure_row_y)

    # 基準画像を走行動画の解像度へリサイズ（車体中心線推定・プレビュー共通で使用）
    if (img_w, img_h) != (vid_w, vid_h):
        interp = (
            cv2.INTER_AREA if (img_w > vid_w or img_h > vid_h) else cv2.INTER_LINEAR
        )
        ref_img_resized = cv2.resize(ref_img, (vid_w, vid_h), interpolation=interp)
    else:
        ref_img_resized = ref_img

    body_base_frame = ref_img_resized if body_source == "image" else sample_frame

    # 2. 車体中心線の自動推定および確認・確定
    est: dict[str, Any] | None = None
    try:
        if body_source == "image":
            est = estimate_body_centerline_from_image(ref_img_resized, cfg)
        else:
            est = estimate_body_centerline(video_path, cfg)
    except (FileNotFoundError, RuntimeError, ValueError):
        if ref_x is None:
            raise

    spread_px: float | None = float(est["spread_px"]) if est is not None else None

    if ref_x is not None:
        final_ref_x = float(ref_x)
        body_points: list[list[float]] = [
            [final_ref_x, float(vid_h - 1)],
            [final_ref_x, float(measure_row_y)],
        ]
        est_for_preview: dict[str, Any] = {
            "a": 0.0,
            "b": final_ref_x,
            "ref_x": final_ref_x,
            "points": body_points,
            "n_points": est["n_points"] if est is not None else 0,
            "spread_px": spread_px,
            "source": body_source,
        }
    elif interactive_body_confirm is not None:
        assert est is not None
        final_ref_x, body_points = interactive_body_confirm(body_base_frame, est, cfg)
        dy = float(body_points[1][1]) - float(body_points[0][1])
        if abs(dy) >= 1e-6:
            a_final = (float(body_points[1][0]) - float(body_points[0][0])) / dy
            b_final = float(body_points[0][0]) - a_final * float(body_points[0][1])
        else:
            a_final = 0.0
            b_final = float(final_ref_x)
        est_for_preview = {
            **est,
            "a": a_final,
            "b": b_final,
            "ref_x": float(final_ref_x),
            "points": body_points,
        }
    else:
        assert est is not None
        final_ref_x = float(est["ref_x"])
        body_points = est["points"]
        est_for_preview = est

    cal_cfg["ref_x"] = float(final_ref_x)
    cal_cfg["body_centerline"] = body_points

    # 3. 設定ファイルと確認用画像の保存
    config_file = Path(config_path)
    save_config(config_file, cfg)

    preview_path = (
        Path(preview_dir) if preview_dir is not None else config_file.parent
    )
    if auto_result_vid is not None:
        tape_preview = draw_auto_tape_preview(ref_img_resized, auto_result_vid)
        tape_info: dict[str, Any] = {
            "method": str(auto_result_vid["method"]),
            "n_marks": int(auto_result_vid["n_marks"]),
            "confidence": float(auto_result_vid["confidence"]),
        }
    else:
        assert p1_vid is not None and p2_vid is not None
        tape_preview = draw_tape_preview(
            ref_img_resized, p1_vid, p2_vid, cm1, cm2, px_per_cm
        )
        tape_info = {
            "method": "manual",
            "n_marks": 2,
            "confidence": None,
        }

    body_preview = draw_body_preview(body_base_frame, cfg, est_for_preview)

    tape_preview_path = preview_path / "calib_tape.png"
    body_preview_path = preview_path / "calib_body.png"
    imwrite_unicode(tape_preview_path, tape_preview)
    imwrite_unicode(body_preview_path, body_preview)

    return {
        "image_size": [int(vid_w), int(vid_h)],
        "ref_image_size": [int(img_w), int(img_h)],
        "px_per_cm": float(px_per_cm),
        "measure_row_y": float(measure_row_y),
        "ref_x": float(final_ref_x),
        "body_centerline": body_points,
        "spread_px": spread_px,
        "body_source": body_source,
        "tape": tape_info,
        "config_path": config_file,
        "tape_preview_path": tape_preview_path,
        "body_preview_path": body_preview_path,
        "tape_preview_image": tape_preview,
        "body_preview_image": body_preview,
        "ref_image": ref_img,
        "body_base_image": body_base_frame,
    }


def run_calibration(
    image_path: str | os.PathLike[str],
    video_path: str | os.PathLike[str],
    config_path: str | os.PathLike[str],
    *,
    tape: str | Sequence[float] | None = "auto",
    ref_x: float | None = None,
    body_source: str = "image",
    preview_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """GUI 不要でキャリブレーションを実行し、設定ファイルと確認用画像を保存する。

    Args:
        image_path: 寸法基準画像（または動画）のパス。
        video_path: 走行動画ファイルのパス。
        config_path: 保存先の設定ファイル（config.json）のパス。
        tape: ``"auto"``（または ``None``）で巻尺自動読み取り、または
            ``(x1, y1, cm1, x2, y2, cm2)`` の 6 要素タプル（寸法基準画像の元座標）。
        ref_x: 車体中心線の基準 x 座標 [px]（動画解像度座標系）。指定時は自動推定より優先。
        body_source: 車体中心線の推定元（``"image"`` または ``"video"``）。
        preview_dir: 確認用画像の保存先ディレクトリ（省略時は ``config_path`` と同じフォルダ）。

    Returns:
        以下のキーを含む結果辞書:
        - ``image_size``: 走行動画解像度 ``[width, height]``
        - ``ref_image_size``: 寸法基準画像の元解像度 ``[width, height]``
        - ``px_per_cm``: 縮尺 [px/cm]
        - ``measure_row_y``: 計測ライン y 座標 [px]
        - ``ref_x``: 車体中心基準 x 座標 [px]
        - ``body_centerline``: 車体中心線の 2 点リスト
        - ``spread_px``: 車体中点のばらつき [px]（推定できなかった場合は ``None``）
        - ``body_source``: 車体中心線の推定元（``"image"`` または ``"video"``）
        - ``tape``: ``{"method", "n_marks", "confidence"}`` の辞書
        - ``config_path``: 保存した設定ファイルの Path
        - ``tape_preview_path``: 巻尺確認用画像の Path
        - ``body_preview_path``: 車体確認用画像の Path
        - ``tape_preview_image``: 巻尺確認用画像（BGR numpy 配列）
        - ``body_preview_image``: 車体確認用画像（BGR numpy 配列）
        - ``ref_image``: 元の寸法基準画像（BGR numpy 配列）
        - ``body_base_image``: 動画解像度の車体基準画像（BGR numpy 配列）
    """
    return _run_calibration_impl(
        image_path=image_path,
        video_path=video_path,
        config_path=config_path,
        tape=tape,
        ref_x=ref_x,
        body_source=body_source,
        preview_dir=preview_dir,
    )


def run_analyze(
    video_path: str | os.PathLike[str],
    config_path: str | os.PathLike[str] | None = None,
    *,
    out_dir: str | os.PathLike[str] | None = None,
    hud: bool = False,
    debug_video: bool = False,
    postfilter: bool | None = True,
    progress: Callable[[str, int, int], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """走行動画全体を解析し、CSV・グラフ（および任意で動画）を出力して結果辞書を返す。

    Args:
        video_path: 走行動画ファイルのパス。
        config_path: 設定ファイル（config.json）のパス。``None`` の場合は既定設定を使用。
        out_dir: 出力先ディレクトリ。省略時は ``<動画名>_result/``。
        hud: True の場合、HUD 動画 ``hud.mp4`` を出力する。
        debug_video: True の場合、確認用動画 ``debug.mp4`` を出力する。
        postfilter: 後処理フィルタの有効／無効。``None`` の場合は設定ファイル側の値に従う。
        progress: 進捗コールバック ``progress(stage, done, total)``。
        cancel_event: 中止イベント。セットされた場合は :class:`AnalysisCancelled` を送出する。

    Returns:
        以下のキーを含む結果辞書:
        - ``summary_df``: 区間ごとの集計 DataFrame
        - ``frames_df``: フレームごとの解析結果 DataFrame
        - ``out_dir``: 出力先ディレクトリの Path
        - ``rejected``: 後処理除去数の内訳辞書（``total``, ``jump``, ``width``, ``isolated``）
        - ``bins_tire``: 使用した区分境界のリスト
        - ``cfg``: 解析に使用した設定辞書
    """
    cfg = (
        load_config(config_path)
        if config_path is not None
        else copy.deepcopy(DEFAULT_CONFIG)
    )
    if postfilter is not None:
        cfg.setdefault("postfilter", {})["enabled"] = bool(postfilter)

    resolved_video = resolve_path(video_path)
    out_path = default_out_dir(resolved_video) if out_dir is None else Path(out_dir)

    def _progress_adapter(done: int, total: int, stage: str = "検出") -> None:
        if progress is not None:
            progress(stage, done, total)

    frames_df, summary_df = run_analysis(
        video_path=resolved_video,
        cfg=cfg,
        out_dir=out_path,
        debug_video=debug_video,
        hud_video=hud,
        progress=_progress_adapter if progress is not None else None,
        cancel_event=cancel_event,
    )

    if "reject_reason" in frames_df.columns and len(frames_df) > 0:
        reasons = frames_df["reject_reason"].fillna("").astype(str).str.strip()
        n_jump = int((reasons == "jump").sum())
        n_width = int((reasons == "width").sum())
        n_isolated = int((reasons == "isolated").sum())
        n_rejected_total = int((reasons != "").sum())
    else:
        n_jump = n_width = n_isolated = n_rejected_total = 0

    return {
        "summary_df": summary_df,
        "frames_df": frames_df,
        "out_dir": out_path,
        "rejected": {
            "total": n_rejected_total,
            "jump": n_jump,
            "width": n_width,
            "isolated": n_isolated,
        },
        "bins_tire": list(cfg.get("bins_tire", [-2, -1, 0, 1, 2])),
        "cfg": cfg,
    }
