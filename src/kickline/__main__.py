"""kickline CLI エントリポイント。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
import math
from pathlib import Path
import sys
from typing import Any
import unicodedata

import cv2
import numpy as np
import pandas as pd

from kickline import __version__
from kickline.analyze import run_analysis
from kickline.calibration import (
    auto_tape_scale,
    draw_auto_tape_preview,
    draw_body_preview,
    draw_tape_preview,
    estimate_body_centerline,
    estimate_body_centerline_from_image,
    gui_available,
    interactive_auto_tape_confirm,
    interactive_body_confirm,
    interactive_tape,
    load_reference_image,
    prompt_tape_cm,
    scale_point,
    tape_scale,
)
from kickline.config import DEFAULT_CONFIG, load_config, save_config
from kickline.detect import detect_line, draw_overlay, measure, white_mask
from kickline.io_utils import imwrite_unicode, open_video, resolve_path, video_info
from kickline.report import bin_labels


def _configure_stdio() -> None:
    """Windows コンソールでの日本語文字化けを防ぐため UTF-8 を設定する。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
        except Exception:
            pass


def _build_parser() -> argparse.ArgumentParser:
    """コマンドライン引数のパーサーを構築する。"""
    parser = argparse.ArgumentParser(
        prog="kickline",
        description="キックボード走行動画の白線ズレ解析ツール",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
        help="実行するサブコマンド",
    )

    # info サブコマンド
    info_parser = subparsers.add_parser(
        "info",
        help="動画のメタ情報を表示する",
    )
    info_parser.add_argument(
        "--video",
        required=True,
        help="対象の走行動画ファイルパス",
    )

    # calibrate サブコマンド
    calibrate_parser = subparsers.add_parser(
        "calibrate",
        help="寸法基準画像と動画からキャリブレーションを行う",
    )
    calibrate_parser.add_argument(
        "--image",
        required=True,
        help="寸法基準画像（または動画）のパス",
    )
    calibrate_parser.add_argument(
        "--video",
        required=True,
        help="走行動画ファイルのパス",
    )
    calibrate_parser.add_argument(
        "--config",
        required=True,
        help="設定ファイル（config.json）のパス",
    )
    calibrate_parser.add_argument(
        "--tape",
        default=None,
        help='巻尺の指定（"auto" で自動読み取り、または "x1,y1,cm1,x2,y2,cm2" を --image の画像座標で指定。省略時は自動読み取りを試行）',
    )
    calibrate_parser.add_argument(
        "--ref-x",
        type=float,
        default=None,
        help="車体中心線の基準 x 座標 [px] を手動指定（自動推定より優先）",
    )
    calibrate_parser.add_argument(
        "--no-gui",
        action="store_true",
        help="GUI ウィンドウを表示せずに実行する（--tape 省略時は自動読み取りを使用）",
    )
    calibrate_parser.add_argument(
        "--body-source",
        choices=("image", "video"),
        default="image",
        help="車体中心線の推定元（image: 寸法基準画像 / video: 走行動画、既定: image）",
    )
    calibrate_parser.add_argument(
        "--preview-dir",
        default=None,
        help="確認用画像の保存先ディレクトリ（省略時は --config と同じフォルダ）",
    )

    # analyze サブコマンド
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="走行動画を解析して CSV とグラフを出力する",
    )
    analyze_parser.add_argument(
        "--video",
        required=True,
        help="走行動画ファイルのパス",
    )
    analyze_parser.add_argument(
        "--config",
        default=None,
        help="設定ファイル（config.json）のパス（省略時は既定設定を使用）",
    )
    analyze_parser.add_argument(
        "--out",
        default=None,
        help="出力先ディレクトリ（省略時は <動画名>_result/）",
    )
    analyze_parser.add_argument(
        "--debug-video",
        action="store_true",
        help="検出結果を重畳した確認用動画を出力する",
    )
    analyze_parser.add_argument(
        "--hud",
        action="store_true",
        help="HUD を重ねた動画 hud.mp4 を出力する",
    )
    analyze_parser.add_argument(
        "--no-postfilter",
        action="store_true",
        help="時間方向の整合性チェックによる誤検出除去（後処理フィルタ）を無効化する",
    )

    # detect-test サブコマンド
    detect_test_parser = subparsers.add_parser(
        "detect-test",
        help="指定フレームに対して白線検出を試し、確認用画像を保存する",
    )
    detect_test_parser.add_argument(
        "--video",
        required=True,
        help="対象の走行動画ファイルパス",
    )
    detect_test_parser.add_argument(
        "--config",
        default=None,
        help="設定ファイル（config.json）のパス（省略時は既定設定を使用）",
    )
    detect_test_parser.add_argument(
        "--frames",
        default=None,
        help="対象フレーム番号のカンマ区切りリスト（例: 200,470,700,1000。省略時は等間隔 12 フレーム）",
    )
    detect_test_parser.add_argument(
        "--out",
        required=True,
        help="確認用画像（オーバーレイ・マスク）の出力先ディレクトリ",
    )

    return parser


def _cmd_info(video_path: str) -> int:
    """動画のメタ情報を取得して表示する。"""
    cap = None
    try:
        cap = open_video(video_path)
        info = video_info(cap)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    finally:
        if cap is not None:
            cap.release()

    print(f"動画ファイル: {video_path}")
    print(f"解像度: {info['width']} x {info['height']}")
    print(f"FPS: {info['fps']:.2f}")
    print(f"フレーム数: {info['frame_count']}")
    print(f"再生時間: {info['duration_s']:.2f} 秒")
    return 0


def _parse_frame_indices(frames_arg: str | None, frame_count: int) -> list[int]:
    """フレーム指定文字列を整数リストに変換する。省略時は等間隔に最大 12 フレームを選ぶ。"""
    if frame_count <= 0:
        return []
    if frames_arg is None:
        n = min(12, frame_count)
        indices = np.linspace(0, frame_count - 1, n, dtype=int).tolist()
        return sorted(set(indices))

    parsed: list[int] = []
    for token in frames_arg.split(","):
        s = token.strip()
        if not s:
            continue
        idx = int(s)
        if idx < 0 or idx >= frame_count:
            raise ValueError(
                f"フレーム番号が範囲外です: {idx}（有効範囲: 0〜{frame_count - 1}）"
            )
        parsed.append(idx)
    if not parsed:
        raise ValueError("--frames に有効なフレーム番号が指定されていません。")
    return parsed


def _cmd_detect_test(
    video_path: str,
    config_path: str | None,
    frames_arg: str | None,
    out_dir: str,
) -> int:
    """指定フレームで白線検出を実行し、オーバーレイ画像とマスク画像を保存する。"""
    try:
        cfg = load_config(config_path) if config_path is not None else copy.deepcopy(DEFAULT_CONFIG)
    except (ValueError, OSError) as exc:
        print(f"設定ファイル読み込みエラー: {exc}", file=sys.stderr)
        return 1

    cap = None
    try:
        cap = open_video(video_path)
        info = video_info(cap)
        frame_count = int(info["frame_count"])
        target_frames = _parse_frame_indices(frames_arg, frame_count)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        if cap is not None:
            cap.release()
        return 1

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    try:
        for idx in target_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                print(f"フレーム {idx:05d}: 読み込み失敗", file=sys.stderr)
                continue

            result = detect_line(frame, cfg)
            measured = measure(result, cfg)
            overlay = draw_overlay(frame, result, cfg, info={**measured, "frame": idx})
            mask = white_mask(frame, cfg)

            imwrite_unicode(out_path / f"frame_{idx:05d}.jpg", overlay)
            imwrite_unicode(out_path / f"frame_{idx:05d}_mask.png", mask)

            if result.ok and result.x_at_row is not None and measured["offset_cm"] is not None:
                print(
                    f"フレーム {idx:05d}: 検出=OK"
                    f"  x={result.x_at_row:6.1f}px"
                    f"  横ズレ={measured['offset_cm']:+6.2f}cm"
                    f"  タイヤ換算={measured['offset_tire']:+5.2f}"
                    f"  角度={measured['angle_deg']:+6.2f}deg"
                    f"  幅={result.width_px:5.1f}px"
                    f"  信頼度={result.confidence:.2f}"
                    f"  インライア={result.n_inliers}/{result.n_rows}"
                    f"  残差={result.residual_px:.1f}px"
                )
            else:
                print(
                    f"フレーム {idx:05d}: 検出=NG"
                    f"  信頼度={result.confidence:.2f}"
                    f"  候補行数={result.n_rows}"
                )
    finally:
        cap.release()

    print(f"出力先: {out_path}")
    return 0


def default_out_dir(video_path: Path) -> Path:
    """入力動画パスから analyze の既定出力先ディレクトリパスを生成する。"""
    # macOS 由来の NFD ファイル名でも Linux/Windows から開きやすいよう NFC に正規化する
    folder_name = unicodedata.normalize("NFC", f"{video_path.stem}_result")
    return video_path.parent / folder_name


def _cmd_analyze(
    video_path: str,
    config_path: str | None,
    out_dir: str | None,
    debug_video: bool,
    hud_video: bool = False,
    no_postfilter: bool = False,
) -> int:
    """走行動画全体を解析し、CSV・グラフ（および任意で確認用・HUD 動画）を出力する。"""
    try:
        cfg = (
            load_config(config_path)
            if config_path is not None
            else copy.deepcopy(DEFAULT_CONFIG)
        )
    except (ValueError, OSError) as exc:
        print(f"設定ファイル読み込みエラー: {exc}", file=sys.stderr)
        return 1

    if no_postfilter:
        cfg.setdefault("postfilter", {})["enabled"] = False

    try:
        resolved_video = resolve_path(video_path)
    except FileNotFoundError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1

    if out_dir is None:
        out_path = default_out_dir(resolved_video)
    else:
        out_path = Path(out_dir)

    def _on_progress(done: int, total: int, stage: str = "検出") -> None:
        print(f"[{stage}] 処理中: {done}/{total} フレーム", flush=True)

    try:
        frames_df, summary_df = run_analysis(
            video_path=resolved_video,
            cfg=cfg,
            out_dir=out_path,
            debug_video=debug_video,
            hud_video=hud_video,
            progress=_on_progress,
        )
    except (
        FileNotFoundError,
        RuntimeError,
        ValueError,
        NotImplementedError,
        OSError,
    ) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1

    if "reject_reason" in frames_df.columns and len(frames_df) > 0:
        reasons = frames_df["reject_reason"].fillna("").astype(str).str.strip()
        n_jump = int((reasons == "jump").sum())
        n_width = int((reasons == "width").sum())
        n_isolated = int((reasons == "isolated").sum())
        n_rejected_total = int((reasons != "").sum())
    else:
        n_jump = n_width = n_isolated = n_rejected_total = 0

    print(f"出力先: {out_path}")
    print(
        f"後処理で除去: {n_rejected_total} フレーム"
        f"（jump {n_jump}, width {n_width}, isolated {n_isolated}）"
    )
    labels = bin_labels(cfg.get("bins_tire", [-2, -1, 0, 1, 2]))
    if len(summary_df) == 0:
        print("サマリー: 対象区間なし")
        return 0

    print("--- 解析サマリー ---")
    for _, row in summary_df.iterrows():
        sec_name = row["section"]
        n_det = int(row["n_detected"])
        n_fr = int(row["n_frames"])
        det_rate = float(row["detection_rate_pct"])

        mean_val = row["offset_cm_mean"]
        mean_str = "-" if pd.isna(mean_val) else f"{float(mean_val):+.2f} cm"

        bin_parts = []
        for lbl in labels:
            v = row[lbl]
            v_str = "-" if pd.isna(v) else f"{float(v):.1f}%"
            bin_parts.append(f"{lbl}={v_str}")

        print(
            f"[{sec_name}] 検出率: {det_rate:.1f}% ({n_det}/{n_fr})"
            f" / 平均ズレ: {mean_str}"
            f" / 区分割合: {', '.join(bin_parts)}"
        )

    return 0


def _parse_tape_arg(
    tape_arg: str,
) -> tuple[tuple[float, float], float, tuple[float, float], float]:
    """--tape 引数文字列 ``x1,y1,cm1,x2,y2,cm2`` をパースする。"""
    parts = [p.strip() for p in tape_arg.split(",")]
    if len(parts) != 6:
        raise ValueError(
            '--tape は "x1,y1,cm1,x2,y2,cm2" の 6 数値で指定してください。'
        )
    try:
        vals = [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(
            f'--tape の数値を解釈できませんでした: "{tape_arg}"'
        ) from exc

    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f'--tape に不正な数値が含まれています: "{tape_arg}"')

    x1, y1, cm1, x2, y2, cm2 = vals
    return (x1, y1), cm1, (x2, y2), cm2


def _read_video_size_and_frame(video_path: str) -> tuple[int, int, np.ndarray]:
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


def _cmd_calibrate(
    image_path: str,
    video_path: str,
    config_path: str,
    tape_arg: str | None,
    ref_x_arg: float | None,
    no_gui: bool,
    preview_dir: str | None,
    body_source: str = "image",
) -> int:
    """寸法基準画像と走行動画からキャリブレーションを実行し、設定と確認用画像を保存する。"""
    if ref_x_arg is not None and not math.isfinite(ref_x_arg):
        print("エラー: --ref-x には有限な数値を指定してください。", file=sys.stderr)
        return 1

    tape_is_auto = tape_arg is not None and tape_arg.strip().lower() == "auto"
    tape_is_omitted = tape_arg is None

    needs_gui = (not no_gui) and (tape_is_omitted or ref_x_arg is None)
    if needs_gui and not gui_available():
        print(
            '画面を表示できない環境です（SSH 接続など）。--no-gui（自動読み取り: --tape auto または --tape "x1,y1,cm1,x2,y2,cm2"）を指定して実行してください。',
            file=sys.stderr,
        )
        return 1

    try:
        cfg = load_config(config_path)
    except (ValueError, OSError) as exc:
        print(f"設定ファイル読み込みエラー: {exc}", file=sys.stderr)
        return 1

    try:
        ref_img = load_reference_image(image_path)
        vid_w, vid_h, sample_frame = _read_video_size_and_frame(video_path)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1

    img_h, img_w = ref_img.shape[:2]

    # 1. 巻尺による縮尺と計測ラインの取得
    auto_result_vid: dict[str, Any] | None = None
    p1_vid: tuple[float, float] | None = None
    p2_vid: tuple[float, float] | None = None
    cm1 = 0.0
    cm2 = 0.0

    try:
        auto_result_img: dict[str, Any] | None = None
        manual_points: tuple[tuple[float, float], float, tuple[float, float], float] | None = None

        if tape_is_auto or (tape_is_omitted and no_gui):
            auto_result_img = auto_tape_scale(ref_img)
        elif tape_arg is not None:
            manual_points = _parse_tape_arg(tape_arg)
        else:
            # GUI モードで --tape 省略時: まず自動読み取りを試み、採用確認または手動切替を行う
            candidate: dict[str, Any] | None = None
            try:
                candidate = auto_tape_scale(ref_img)
            except RuntimeError as exc:
                print(
                    f"巻尺の自動読み取りに失敗しました（{exc}）。手動クリックへ切り替えます。"
                )

            if candidate is not None:
                if interactive_auto_tape_confirm(ref_img, candidate):
                    auto_result_img = candidate
                else:
                    print("手動クリックによる巻尺キャリブレーションへ切り替えます。")

            if auto_result_img is None:
                p1_img, p2_img = interactive_tape(ref_img)
                cm1_in, cm2_in = prompt_tape_cm()
                manual_points = (p1_img, cm1_in, p2_img, cm2_in)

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
    except (ValueError, RuntimeError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1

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
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        if ref_x_arg is None:
            print(f"エラー: {exc}", file=sys.stderr)
            return 1

    spread_px: float | None = float(est["spread_px"]) if est is not None else None

    if ref_x_arg is not None:
        ref_x = float(ref_x_arg)
        body_points: list[list[float]] = [
            [ref_x, float(vid_h - 1)],
            [ref_x, float(measure_row_y)],
        ]
        est_for_preview: dict[str, Any] = {
            "a": 0.0,
            "b": ref_x,
            "ref_x": ref_x,
            "points": body_points,
            "n_points": est["n_points"] if est is not None else 0,
            "spread_px": spread_px,
            "source": body_source,
        }
    elif no_gui:
        assert est is not None
        ref_x = float(est["ref_x"])
        body_points = est["points"]
        est_for_preview = est
    else:
        assert est is not None
        try:
            ref_x, body_points = interactive_body_confirm(body_base_frame, est, cfg)
        except RuntimeError as exc:
            print(f"エラー: {exc}", file=sys.stderr)
            return 1

        # 手動修正された場合も確認用画像へ反映するため直線を再構成する
        dy = float(body_points[1][1]) - float(body_points[0][1])
        if abs(dy) >= 1e-6:
            a_final = (float(body_points[1][0]) - float(body_points[0][0])) / dy
            b_final = float(body_points[0][0]) - a_final * float(body_points[0][1])
        else:
            a_final = 0.0
            b_final = ref_x
        est_for_preview = {
            **est,
            "a": a_final,
            "b": b_final,
            "ref_x": ref_x,
            "points": body_points,
        }

    cal_cfg["ref_x"] = float(ref_x)
    cal_cfg["body_centerline"] = body_points

    # 3. 設定ファイルと確認用画像の保存
    try:
        save_config(config_path, cfg)

        preview_path = (
            Path(preview_dir) if preview_dir is not None else Path(config_path).parent
        )
        if auto_result_vid is not None:
            tape_preview = draw_auto_tape_preview(ref_img_resized, auto_result_vid)
        else:
            assert p1_vid is not None and p2_vid is not None
            tape_preview = draw_tape_preview(
                ref_img_resized, p1_vid, p2_vid, cm1, cm2, px_per_cm
            )
        body_preview = draw_body_preview(body_base_frame, cfg, est_for_preview)

        tape_preview_path = preview_path / "calib_tape.png"
        body_preview_path = preview_path / "calib_body.png"
        imwrite_unicode(tape_preview_path, tape_preview)
        imwrite_unicode(body_preview_path, body_preview)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"保存エラー: {exc}", file=sys.stderr)
        return 1

    # 4. 結果の日本語表示
    spread_str = f"{spread_px:.2f} px" if spread_px is not None else "なし"
    print("キャリブレーションが完了しました。")
    print(f"  動画解像度: {vid_w} x {vid_h}")
    print(f"  縮尺 (px_per_cm): {px_per_cm:.3f} px/cm")
    print(f"  計測ライン (measure_row_y): {measure_row_y:.1f} px")
    if auto_result_vid is not None:
        print(
            f"  巻尺検出: method={auto_result_vid['method']}"
            f", n_marks={auto_result_vid['n_marks']}"
            f", confidence={auto_result_vid['confidence']:.2f}"
        )
    else:
        print("  巻尺検出: method=manual")
    print(f"  車体中心基準 (ref_x): {ref_x:.1f} px（推定元: {body_source}）")
    print(f"  車体中点のばらつき (spread_px): {spread_str}")
    print(f"  設定ファイル保存先: {config_path}")
    print(f"  確認用画像: {tape_preview_path}, {body_preview_path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI のメイン処理を実行し、終了コードを返す。"""
    _configure_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "info":
        return _cmd_info(args.video)

    if args.command == "detect-test":
        return _cmd_detect_test(args.video, args.config, args.frames, args.out)

    if args.command == "analyze":
        return _cmd_analyze(
            args.video,
            args.config,
            args.out,
            args.debug_video,
            args.hud,
            args.no_postfilter,
        )

    if args.command == "calibrate":
        return _cmd_calibrate(
            image_path=args.image,
            video_path=args.video,
            config_path=args.config,
            tape_arg=args.tape,
            ref_x_arg=args.ref_x,
            no_gui=args.no_gui,
            preview_dir=args.preview_dir,
            body_source=args.body_source,
        )

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
