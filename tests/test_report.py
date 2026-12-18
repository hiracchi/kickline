"""report モジュールの単体テスト。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kickline.report import bin_labels, classify, summarize, write_outputs
from kickline.sections import Section


def test_bin_labels_default() -> None:
    """既定の境界 [-2, -1, 0, 1, 2] から期待通りのラベルが生成されること。"""
    assert bin_labels([-2, -1, 0, 1, 2]) == [
        "≤-2",
        "-2〜-1",
        "-1〜0",
        "0〜+1",
        "+1〜+2",
        "≥+2",
    ]


def test_bin_labels_float_and_integer() -> None:
    """正数に + が付き、整数は小数点なし、小数は不要な末尾 0 なしで整形されること。"""
    assert bin_labels([-1.5, 0.0, 0.5, 2.0]) == [
        "≤-1.5",
        "-1.5〜0",
        "0〜+0.5",
        "+0.5〜+2",
        "≥+2",
    ]


@pytest.mark.parametrize("bad_bins", [[], [1, 1], [2, 1, 0]])
def test_bin_labels_invalid(bad_bins: list[float]) -> None:
    """空または昇順でない bins は ValueError を送出すること。"""
    with pytest.raises(ValueError):
        bin_labels(bad_bins)


def test_classify_boundaries() -> None:
    """境界値を含めて左右対称な区分に分類されること。"""
    bins = [-2, -1, 0, 1, 2]
    values = [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, np.nan]
    expected = [
        "≤-2",
        "≤-2",
        "-2〜-1",
        "-2〜-1",
        "-1〜0",
        "-1〜0",
        "0〜+1",
        "0〜+1",
        "+1〜+2",
        "≥+2",
        "≥+2",
        "",
    ]
    assert classify(values, bins) == expected


def _make_sample_frames() -> pd.DataFrame:
    """テスト用のフレーム解析結果 DataFrame を生成する。"""
    # 0..9: 区間1（8/10 検出、offset_tire が各区分に分散）
    # 10..19: 区間2（10/10 検出）
    tire_vals = [
        -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 0.0, 1.0, np.nan, np.nan,
        -2.0, -1.0, 0.0, 0.2, 0.8, 1.2, 1.8, 2.0, 2.2, -0.2,
    ]
    rows = []
    for i, t_val in enumerate(tire_vals):
        detected = 0 if pd.isna(t_val) else 1
        offset_cm = np.nan if detected == 0 else t_val * 10.0
        angle_deg = np.nan if detected == 0 else float(i % 5 - 2)
        rows.append(
            {
                "frame": i,
                "time_s": i / 10.0,
                "section": "区間1" if i < 10 else "区間2",
                "line_x_px": np.nan if detected == 0 else 590.0 - offset_cm * 24.6,
                "offset_cm": offset_cm,
                "offset_tire": t_val,
                "angle_deg": angle_deg,
                "offset_cm_smooth": offset_cm,
                "confidence": 0.9 if detected else 0.1,
                "detected": detected,
            }
        )
    return pd.DataFrame(rows)


def test_summarize_percentage_sum_100() -> None:
    """検出フレームがある区間で区分割合の合計が 100% になり、統計値が正しいこと。"""
    frames_df = _make_sample_frames()
    sections = [
        Section(name="区間1", start_frame=0, end_frame=10),
        Section(name="区間2", start_frame=10, end_frame=20),
    ]
    cfg = {
        "tire_width_cm": 10.0,
        "bins_tire": [-2, -1, 0, 1, 2],
    }
    labels = bin_labels(cfg["bins_tire"])

    summary_df = summarize(frames_df, sections, cfg, fps=10.0)

    assert len(summary_df) == 2
    assert list(summary_df["section"]) == ["区間1", "区間2"]

    # 区間 1: 8/10 検出 (80.0%)
    row0 = summary_df.iloc[0]
    assert row0["n_frames"] == 10
    assert row0["n_detected"] == 8
    assert row0["detection_rate_pct"] == pytest.approx(80.0)
    assert row0["start_s"] == pytest.approx(0.0)
    assert row0["end_s"] == pytest.approx(1.0)
    assert row0["tire_width_cm"] == pytest.approx(10.0)
    pct_sum_0 = sum(float(row0[lbl]) for lbl in labels)
    assert pct_sum_0 == pytest.approx(100.0, abs=0.2)

    # 区間 2: 10/10 検出 (100.0%)、10 件なので各割合は小数 1 桁で厳密に合計 100.0
    row1 = summary_df.iloc[1]
    assert row1["n_frames"] == 10
    assert row1["n_detected"] == 10
    assert row1["detection_rate_pct"] == pytest.approx(100.0)
    pct_sum_1 = sum(float(row1[lbl]) for lbl in labels)
    assert pct_sum_1 == pytest.approx(100.0)


def test_summarize_no_detected_frames() -> None:
    """検出フレームが 0 の区間でも例外にならず集計できること。"""
    frames_df = pd.DataFrame(
        [
            {
                "frame": i,
                "time_s": i / 30.0,
                "section": "未検出区間",
                "line_x_px": np.nan,
                "offset_cm": np.nan,
                "offset_tire": np.nan,
                "angle_deg": np.nan,
                "offset_cm_smooth": np.nan,
                "confidence": 0.0,
                "detected": 0,
            }
            for i in range(5)
        ]
    )
    sections = [Section(name="未検出区間", start_frame=0, end_frame=5)]
    cfg = {"tire_width_cm": 10.0, "bins_tire": [-2, -1, 0, 1, 2]}
    labels = bin_labels(cfg["bins_tire"])

    summary_df = summarize(frames_df, sections, cfg, fps=30.0)
    row = summary_df.iloc[0]
    assert row["n_frames"] == 5
    assert row["n_detected"] == 0
    assert row["detection_rate_pct"] == pytest.approx(0.0)
    assert pd.isna(row["offset_cm_mean"])
    for lbl in labels:
        assert pd.isna(row[lbl])


def test_write_outputs_creates_files(tmp_path: Path) -> None:
    """非 ASCII パス配下へ CSV（UTF-8 BOM）とグラフ PNG が出力されること。"""
    frames_df = _make_sample_frames()
    sections = [
        Section(name="区間1", start_frame=0, end_frame=10),
        Section(name="区間2", start_frame=10, end_frame=20),
    ]
    cfg = {"tire_width_cm": 10.0, "bins_tire": [-2, -1, 0, 1, 2]}
    summary_df = summarize(frames_df, sections, cfg, fps=10.0)

    out_dir = tmp_path / "解析結果_テスト"
    write_outputs(frames_df, summary_df, sections, cfg, out_dir)

    frames_csv = out_dir / "frames.csv"
    summary_csv = out_dir / "summary.csv"
    ts_png = out_dir / "offset_timeseries.png"
    hist_png = out_dir / "offset_histogram.png"

    for p in (frames_csv, summary_csv, ts_png, hist_png):
        assert p.exists()
        assert p.stat().st_size > 0

    # UTF-8 BOM（utf-8-sig）で保存されていること
    assert frames_csv.read_bytes().startswith(b"\xef\xbb\xbf")
    assert summary_csv.read_bytes().startswith(b"\xef\xbb\xbf")

    loaded_summary = pd.read_csv(summary_csv, encoding="utf-8-sig")
    assert list(loaded_summary["section"]) == ["区間1", "区間2"]
    assert "n_rejected" in loaded_summary.columns


def test_summarize_counts_n_rejected() -> None:
    """区間ごとの後処理除去数（n_rejected）が正しく集計されること。"""
    frames_df = _make_sample_frames()
    reasons = [""] * len(frames_df)
    reasons[8] = "jump"
    reasons[9] = "width"
    frames_df["reject_reason"] = reasons

    sections = [
        Section(name="区間1", start_frame=0, end_frame=10),
        Section(name="区間2", start_frame=10, end_frame=20),
    ]
    cfg = {"tire_width_cm": 10.0, "bins_tire": [-2, -1, 0, 1, 2]}
    summary_df = summarize(frames_df, sections, cfg, fps=10.0)

    assert list(summary_df["n_rejected"]) == [2, 0]
