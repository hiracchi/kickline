"""kickline CLI エントリポイント。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import copy
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

from kickline import __version__
from kickline.analyze import run_analysis
from kickline.config import DEFAULT_CONFIG, load_config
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
        help="寸法基準画像のパス",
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


def _cmd_analyze(
    video_path: str,
    config_path: str | None,
    out_dir: str | None,
    debug_video: bool,
) -> int:
    """走行動画全体を解析し、CSV・グラフ（および任意で確認用動画）を出力する。"""
    try:
        cfg = (
            load_config(config_path)
            if config_path is not None
            else copy.deepcopy(DEFAULT_CONFIG)
        )
    except (ValueError, OSError) as exc:
        print(f"設定ファイル読み込みエラー: {exc}", file=sys.stderr)
        return 1

    try:
        resolved_video = resolve_path(video_path)
    except FileNotFoundError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        return 1

    if out_dir is None:
        out_path = resolved_video.parent / f"{resolved_video.stem}_result"
    else:
        out_path = Path(out_dir)

    def _on_progress(done: int, total: int) -> None:
        print(f"処理中: {done}/{total} フレーム", flush=True)

    try:
        _, summary_df = run_analysis(
            video_path=resolved_video,
            cfg=cfg,
            out_dir=out_path,
            debug_video=debug_video,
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

    print(f"出力先: {out_path}")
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
        return _cmd_analyze(args.video, args.config, args.out, args.debug_video)

    if args.command == "calibrate":
        print(f"{args.command} は未実装です。", file=sys.stderr)
        return 1

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
