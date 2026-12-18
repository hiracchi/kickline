"""kickline CLI エントリポイント。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
import math
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import pandas as pd

from kickline import __version__
from kickline.api import (
    _run_calibration_impl,
    default_out_dir,
    run_analyze,
    run_calibration,
)
from kickline.calibration import (
    gui_available,
    interactive_auto_tape_confirm,
    interactive_body_confirm,
    interactive_tape,
    prompt_tape_cm,
)
from kickline.config import DEFAULT_CONFIG, load_config
from kickline.detect import detect_line, draw_overlay, measure, white_mask
from kickline.io_utils import imwrite_unicode, open_video, video_info
from kickline.report import bin_labels

__all__ = ["default_out_dir", "main"]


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
        description="キックボード走行動画の白線ズレ解析ツール（引数なしで GUI を起動）",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=False,
        help="実行するサブコマンド（省略時は GUI を起動）",
    )

    # gui サブコマンド
    subparsers.add_parser(
        "gui",
        help="デスクトップ GUI を起動する",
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
        cfg = (
            load_config(config_path)
            if config_path is not None
            else copy.deepcopy(DEFAULT_CONFIG)
        )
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


def _cmd_analyze(
    video_path: str,
    config_path: str | None,
    out_dir: str | None,
    debug_video: bool,
    hud_video: bool = False,
    no_postfilter: bool = False,
) -> int:
    """走行動画全体を解析し、CSV・グラフ（および任意で確認用・HUD 動画）を出力する。"""
    def _on_progress(stage: str, done: int, total: int) -> None:
        print(f"[{stage}] 処理中: {done}/{total} フレーム", flush=True)

    try:
        result = run_analyze(
            video_path=video_path,
            config_path=config_path,
            out_dir=out_dir,
            hud=hud_video,
            debug_video=debug_video,
            postfilter=False if no_postfilter else None,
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

    out_path: Path = result["out_dir"]
    summary_df: pd.DataFrame = result["summary_df"]
    rejected: dict[str, int] = result["rejected"]

    print(f"出力先: {out_path}")
    print(
        f"後処理で除去: {rejected['total']} フレーム"
        f"（jump {rejected['jump']}, width {rejected['width']}, isolated {rejected['isolated']}）"
    )
    labels = bin_labels(result["bins_tire"])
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


def _parse_tape_arg(tape_arg: str) -> tuple[float, float, float, float, float, float]:
    """--tape 引数文字列 ``x1,y1,cm1,x2,y2,cm2`` を 6 数値タプルにパースする。"""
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
    return (x1, y1, cm1, x2, y2, cm2)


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

    tape_param: str | tuple[float, float, float, float, float, float]
    if tape_is_auto or tape_is_omitted:
        tape_param = "auto"
    else:
        try:
            tape_param = _parse_tape_arg(tape_arg)  # type: ignore[arg-type]
        except ValueError as exc:
            print(f"エラー: {exc}", file=sys.stderr)
            return 1

    try:
        if not needs_gui:
            result = run_calibration(
                image_path=image_path,
                video_path=video_path,
                config_path=config_path,
                tape=tape_param,
                ref_x=ref_x_arg,
                body_source=body_source,
                preview_dir=preview_dir,
            )
        else:
            def _select_manual_tape(
                ref_img: np.ndarray,
            ) -> tuple[tuple[float, float], float, tuple[float, float], float]:
                p1_img, p2_img = interactive_tape(ref_img)
                cm1_in, cm2_in = prompt_tape_cm()
                return p1_img, cm1_in, p2_img, cm2_in

            result = _run_calibration_impl(
                image_path=image_path,
                video_path=video_path,
                config_path=config_path,
                tape=tape_param,
                ref_x=ref_x_arg,
                body_source=body_source,
                preview_dir=preview_dir,
                interactive_tape_confirm=(
                    interactive_auto_tape_confirm if tape_is_omitted else None
                ),
                interactive_tape_select=(
                    _select_manual_tape if tape_is_omitted else None
                ),
                interactive_body_confirm=(
                    interactive_body_confirm if ref_x_arg is None else None
                ),
                on_tape_message=print,
            )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1

    vid_w, vid_h = result["image_size"]
    px_per_cm = result["px_per_cm"]
    measure_row_y = result["measure_row_y"]
    ref_x = result["ref_x"]
    spread_px = result["spread_px"]
    tape_info: dict[str, Any] = result["tape"]

    spread_str = f"{spread_px:.2f} px" if spread_px is not None else "なし"
    print("キャリブレーションが完了しました。")
    print(f"  動画解像度: {vid_w} x {vid_h}")
    print(f"  縮尺 (px_per_cm): {px_per_cm:.3f} px/cm")
    print(f"  計測ライン (measure_row_y): {measure_row_y:.1f} px")
    if tape_info["method"] != "manual":
        print(
            f"  巻尺検出: method={tape_info['method']}"
            f", n_marks={tape_info['n_marks']}"
            f", confidence={tape_info['confidence']:.2f}"
        )
    else:
        print("  巻尺検出: method=manual")
    print(f"  車体中心基準 (ref_x): {ref_x:.1f} px（推定元: {body_source}）")
    print(f"  車体中点のばらつき (spread_px): {spread_str}")
    print(f"  設定ファイル保存先: {config_path}")
    print(
        f"  確認用画像: {result['tape_preview_path']}, {result['body_preview_path']}"
    )
    return 0


def _cmd_gui() -> int:
    """デスクトップ GUI を起動する。"""
    try:
        from kickline.gui import launch_gui
    except Exception as exc:
        print(f"GUI の読み込みに失敗しました: {exc}", file=sys.stderr)
        return 1

    try:
        launch_gui()
    except Exception as exc:
        print(f"GUI の起動に失敗しました: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI のメイン処理を実行し、終了コードを返す。"""
    _configure_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command is None or args.command == "gui":
        return _cmd_gui()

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
