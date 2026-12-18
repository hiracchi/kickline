"""解析結果の集計・CSV 出力・グラフ描画モジュール。"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from kickline.sections import Section

_JAPANESE_FONT_CANDIDATES: tuple[str, ...] = (
    "Yu Gothic",
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "Meiryo",
    "MS Gothic",
    "Noto Sans CJK JP",
    "IPAexGothic",
    "IPAGothic",
    "DejaVu Sans",
)

_FONT_CONFIGURED = False


def _configure_japanese_font() -> None:
    """利用可能な日本語フォントを探して matplotlib に設定する。"""
    global _FONT_CONFIGURED
    if _FONT_CONFIGURED:
        return

    available = {f.name for f in font_manager.fontManager.ttflist}
    for font_name in _JAPANESE_FONT_CANDIDATES:
        if font_name in available:
            plt.rcParams["font.family"] = font_name
            break

    plt.rcParams["axes.unicode_minus"] = False
    _FONT_CONFIGURED = True


def _validate_bins(bins: Sequence[int | float]) -> list[float]:
    """区分境界リストを検証して float リストに変換する。"""
    if len(bins) == 0:
        raise ValueError("bins は 1 つ以上の境界値を含む必要があります。")

    vals = [float(b) for b in bins]
    for i in range(len(vals) - 1):
        if vals[i] >= vals[i + 1]:
            raise ValueError(f"bins は狭義単調増加である必要があります: {bins}")
    return vals


def _format_edge(value: float) -> str:
    """区分境界値を表示用文字列に整形する（正数は + 付き、整数は小数点なし）。"""
    v = 0.0 if value == 0.0 else float(value)
    if v.is_integer():
        iv = int(v)
        return f"+{iv}" if iv > 0 else str(iv)

    body = f"{abs(v):f}".rstrip("0").rstrip(".")
    if v > 0:
        return f"+{body}"
    return f"-{body}"


def bin_labels(bins: Sequence[int | float]) -> list[str]:
    """区分境界リストから区分ラベルのリストを生成する。

    例:
        ``bins = [-2, -1, 0, 1, 2]`` の場合、
        ``["≤-2", "-2〜-1", "-1〜0", "0〜+1", "+1〜+2", "≥+2"]`` を返す。

    Args:
        bins: 昇順の境界値リスト。

    Returns:
        長さ ``len(bins) + 1`` の区分ラベルリスト。
    """
    edges = _validate_bins(bins)
    formatted = [_format_edge(v) for v in edges]

    labels: list[str] = [f"≤{formatted[0]}"]
    for i in range(len(formatted) - 1):
        labels.append(f"{formatted[i]}〜{formatted[i + 1]}")
    labels.append(f"≥{formatted[-1]}")
    return labels


def classify(
    values: Iterable[float],
    bins: Sequence[int | float],
) -> list[str]:
    """各値を区分ラベルに分類する。

    区分定義（左右対称）:
        - ``x <= b_0`` → 先頭ラベル（``≤b_0``）
        - ``b_i < x <= b_{i+1}`` → 中間ラベル（ただし最後の中間区分は ``b_{n-2} < x < b_{n-1}``）
        - ``x >= b_{n-1}`` → 末尾ラベル（``≥b_{n-1}``）
        - NaN などの欠損値は空文字 ``""`` とする。

    Args:
        values: 分類対象の数値列。
        bins: 昇順の境界値リスト。

    Returns:
        各値に対応する区分ラベルのリスト。
    """
    edges = _validate_bins(bins)
    labels = bin_labels(edges)
    n = len(edges)

    result: list[str] = []
    for raw in values:
        if pd.isna(raw):
            result.append("")
            continue
        x = float(raw)
        if x <= edges[0]:
            result.append(labels[0])
            continue
        if n == 1:
            result.append(labels[1])
            continue
        if x >= edges[-1]:
            result.append(labels[-1])
            continue

        # 中間区分: edges[0] < x < edges[-1]
        assigned = labels[-2]
        for i in range(n - 2):
            if x <= edges[i + 1]:
                assigned = labels[i + 1]
                break
        result.append(assigned)

    return result


def summarize(
    frames_df: pd.DataFrame,
    sections: Sequence[Section],
    cfg: dict[str, Any],
    fps: float,
) -> pd.DataFrame:
    """フレームごとの解析結果から区間ごとの集計テーブルを作成する。

    Args:
        frames_df: フレームごとの解析結果 DataFrame。
        sections: 解析区間のリスト。
        cfg: 設定辞書（``bins_tire``, ``tire_width_cm`` を参照）。
        fps: 動画のフレームレート [fps]。

    Returns:
        区間ごとに 1 行の集計 DataFrame。
    """
    bins = cfg.get("bins_tire", [-2, -1, 0, 1, 2])
    labels = bin_labels(bins)
    tire_width_cm = float(cfg.get("tire_width_cm", 10.0))

    columns = [
        "section",
        "start_s",
        "end_s",
        "n_frames",
        "n_detected",
        "n_rejected",
        "detection_rate_pct",
        "offset_cm_mean",
        "offset_cm_std",
        "offset_cm_min",
        "offset_cm_max",
        "angle_deg_mean",
        "angle_deg_std",
        "tire_width_cm",
        *labels,
    ]

    if not sections:
        return pd.DataFrame(columns=columns)

    has_frame_col = "frame" in frames_df.columns
    rows: list[dict[str, Any]] = []

    for sec in sections:
        if has_frame_col:
            sub = frames_df[
                (frames_df["frame"] >= sec.start_frame)
                & (frames_df["frame"] < sec.end_frame)
            ]
        else:
            sub = frames_df[frames_df["section"] == sec.name]

        n_frames = int(len(sub))
        det = sub[sub["detected"] == 1] if n_frames > 0 else sub
        n_detected = int(len(det))
        if n_frames > 0 and "reject_reason" in sub.columns:
            reasons = sub["reject_reason"].fillna("").astype(str).str.strip()
            n_rejected = int((reasons != "").sum())
        else:
            n_rejected = 0
        detection_rate_pct = (
            round(100.0 * n_detected / n_frames, 1) if n_frames > 0 else 0.0
        )

        start_s = round(sec.start_frame / fps, 3) if fps > 0 else 0.0
        end_s = round(sec.end_frame / fps, 3) if fps > 0 else 0.0

        offset_vals = det["offset_cm"].dropna() if n_detected > 0 else pd.Series(dtype=float)
        angle_vals = det["angle_deg"].dropna() if n_detected > 0 else pd.Series(dtype=float)
        tire_vals = det["offset_tire"].dropna() if n_detected > 0 else pd.Series(dtype=float)

        if len(offset_vals) > 0:
            offset_mean = round(float(offset_vals.mean()), 3)
            offset_std = (
                round(float(offset_vals.std()), 3) if len(offset_vals) >= 2 else np.nan
            )
            offset_min = round(float(offset_vals.min()), 3)
            offset_max = round(float(offset_vals.max()), 3)
        else:
            offset_mean = np.nan
            offset_std = np.nan
            offset_min = np.nan
            offset_max = np.nan

        if len(angle_vals) > 0:
            angle_mean = round(float(angle_vals.mean()), 3)
            angle_std = (
                round(float(angle_vals.std()), 3) if len(angle_vals) >= 2 else np.nan
            )
        else:
            angle_mean = np.nan
            angle_std = np.nan

        row: dict[str, Any] = {
            "section": sec.name,
            "start_s": start_s,
            "end_s": end_s,
            "n_frames": n_frames,
            "n_detected": n_detected,
            "n_rejected": n_rejected,
            "detection_rate_pct": detection_rate_pct,
            "offset_cm_mean": offset_mean,
            "offset_cm_std": offset_std,
            "offset_cm_min": offset_min,
            "offset_cm_max": offset_max,
            "angle_deg_mean": angle_mean,
            "angle_deg_std": angle_std,
            "tire_width_cm": tire_width_cm,
        }

        if len(tire_vals) > 0:
            classified = classify(tire_vals.tolist(), bins)
            counts = {lbl: 0 for lbl in labels}
            for lbl in classified:
                if lbl in counts:
                    counts[lbl] += 1
            total_valid = len(tire_vals)
            for lbl in labels:
                row[lbl] = round(100.0 * counts[lbl] / total_valid, 1)
        else:
            for lbl in labels:
                row[lbl] = np.nan

        rows.append(row)

    return pd.DataFrame(rows, columns=columns)


def _save_figure(fig: plt.Figure, path: Path) -> None:
    """非 ASCII パスに対応して matplotlib 図を PNG ファイルとして保存する。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        fig.savefig(f, format="png", dpi=150, bbox_inches="tight")


def _plot_timeseries(
    frames_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    sections: Sequence[Section],
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """横ズレの時系列グラフ（offset_timeseries.png）を描画して保存する。"""
    _configure_japanese_font()
    tire_width_cm = float(cfg.get("tire_width_cm", 10.0))

    fig, ax = plt.subplots(figsize=(12, 5))

    if len(frames_df) > 0:
        time_s = frames_df["time_s"]
        ax.scatter(
            time_s,
            frames_df["offset_cm"],
            s=8,
            alpha=0.25,
            color="#4C78A8",
            label="計測値",
            zorder=2,
        )
        ax.plot(
            time_s,
            frames_df["offset_cm_smooth"],
            color="#E45756",
            linewidth=1.6,
            label="平滑化",
            zorder=3,
        )

    ax.axhline(0.0, color="#666666", linestyle="-", linewidth=0.9, zorder=1)

    # 区間境界の破線と区間名の描画
    if len(summary_df) > 0:
        boundaries: set[float] = set()
        for _, row in summary_df.iterrows():
            s_t = float(row["start_s"])
            e_t = float(row["end_s"])
            boundaries.add(s_t)
            boundaries.add(e_t)

        for b_t in sorted(boundaries):
            ax.axvline(b_t, color="#2E7D32", linestyle="--", linewidth=1.0, alpha=0.75)

        y_min, y_max = ax.get_ylim()
        # 上部に区間名を配置するための余白を少し確保
        span = y_max - y_min if y_max > y_min else 10.0
        ax.set_ylim(y_min, y_max + span * 0.12)
        text_y = y_max + span * 0.04

        for _, row in summary_df.iterrows():
            s_t = float(row["start_s"])
            e_t = float(row["end_s"])
            mid_t = 0.5 * (s_t + e_t)
            ax.text(
                mid_t,
                text_y,
                str(row["section"]),
                ha="center",
                va="bottom",
                fontsize=9,
                color="#1B5E20",
            )
    elif sections:
        # summary_df が空だが sections がある場合でもエラーにしない
        pass

    ax.set_title("白線からの横ズレ推移")
    ax.set_xlabel("時刻 [s]")
    ax.set_ylabel("横ズレ [cm]")
    ax.grid(True, linestyle=":", alpha=0.5)
    if len(frames_df) > 0:
        ax.legend(loc="upper right")

    # 右側にタイヤ個数換算の第 2 軸を追加
    ax2 = ax.twinx()
    y_min, y_max = ax.get_ylim()
    if tire_width_cm > 0:
        ax2.set_ylim(y_min / tire_width_cm, y_max / tire_width_cm)
    ax2.set_ylabel("横ズレ [タイヤ個数]")

    fig.tight_layout()
    _save_figure(fig, out_path)
    plt.close(fig)


def _plot_histogram(
    summary_df: pd.DataFrame,
    cfg: dict[str, Any],
    out_path: Path,
) -> None:
    """区間ごとのタイヤ個数換算区分割合の棒グラフ（offset_histogram.png）を保存する。"""
    _configure_japanese_font()
    bins = cfg.get("bins_tire", [-2, -1, 0, 1, 2])
    labels = bin_labels(bins)

    n_sec = len(summary_df)
    if n_sec == 0:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.set_title("区間ごとの横ズレ区分割合（データなし）")
        ax.set_xlabel("横ズレ区分 [タイヤ個数]")
        ax.set_ylabel("割合 [%]")
        fig.tight_layout()
        _save_figure(fig, out_path)
        plt.close(fig)
        return

    fig, axes = plt.subplots(
        n_sec,
        1,
        figsize=(8, max(3.6, 3.0 * n_sec)),
        squeeze=False,
    )

    for idx, (_, row) in enumerate(summary_df.iterrows()):
        ax = axes[idx, 0]
        vals = [
            0.0 if (lbl not in row or pd.isna(row[lbl])) else float(row[lbl])
            for lbl in labels
        ]
        bars = ax.bar(
            labels,
            vals,
            color="#4C78A8",
            edgecolor="#264653",
            linewidth=0.6,
        )
        max_val = max(vals) if vals else 0.0
        y_top = max(100.0, max_val * 1.15) if max_val <= 100.0 else max_val * 1.15
        ax.set_ylim(0.0, y_top)

        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + y_top * 0.015,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        n_det = int(row["n_detected"])
        n_fr = int(row["n_frames"])
        det_rate = float(row["detection_rate_pct"])
        ax.set_title(f"{row['section']}（検出: {n_det}/{n_fr}, {det_rate:.1f}%）")
        ax.set_ylabel("割合 [%]")
        ax.grid(axis="y", linestyle=":", alpha=0.6)

        if idx == n_sec - 1:
            ax.set_xlabel("横ズレ区分 [タイヤ個数]")

    fig.tight_layout()
    _save_figure(fig, out_path)
    plt.close(fig)


def write_outputs(
    frames_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    sections: Sequence[Section],
    cfg: dict[str, Any],
    out_dir: str | os.PathLike[str],
) -> None:
    """CSV（frames.csv, summary.csv）とグラフ（PNG）を指定フォルダへ出力する。

    Args:
        frames_df: フレームごとの解析結果 DataFrame。
        summary_df: 区間ごとの集計結果 DataFrame。
        sections: 解析区間のリスト。
        cfg: 設定辞書。
        out_dir: 出力先ディレクトリパス。
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # frames.csv（浮動小数点列は小数 3 桁に丸める）
    frames_out = frames_df.copy()
    round_cols = [
        "time_s",
        "line_x_px",
        "offset_cm",
        "offset_tire",
        "angle_deg",
        "offset_cm_smooth",
        "confidence",
        "raw_offset_cm",
        "width_px",
    ]
    for col in round_cols:
        if col in frames_out.columns:
            frames_out[col] = frames_out[col].round(3)

    frames_out.to_csv(
        out_path / "frames.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # summary.csv
    summary_df.to_csv(
        out_path / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # グラフ出力
    _plot_timeseries(
        frames_df=frames_df,
        summary_df=summary_df,
        sections=sections,
        cfg=cfg,
        out_path=out_path / "offset_timeseries.png",
    )
    _plot_histogram(
        summary_df=summary_df,
        cfg=cfg,
        out_path=out_path / "offset_histogram.png",
    )
