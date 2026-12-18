"""postfilter モジュールの単体テスト。"""

from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
import pytest

from kickline.config import DEFAULT_CONFIG
from kickline.postfilter import apply_postfilter, compute_offset_smooth


def _make_synthetic_frames(
    offsets: list[float | None],
    widths: list[float | None] | None = None,
    slopes: list[float | None] | None = None,
    fps: float = 29.97,
    smooth_window: int = 5,
) -> pd.DataFrame:
    """テスト用の合成 frames_df（width_px, slope_a 列を含む）を生成する。"""
    n = len(offsets)
    if widths is None:
        widths = [100.0 if v is not None else None for v in offsets]
    if slopes is None:
        slopes = [0.0 if v is not None else None for v in offsets]

    ref_x = float(DEFAULT_CONFIG["calibration"]["ref_x"])
    px_per_cm = float(DEFAULT_CONFIG["calibration"]["px_per_cm"])
    tire_w = float(DEFAULT_CONFIG["tire_width_cm"])

    rows = []
    for i in range(n):
        off = offsets[i]
        detected = 0 if (off is None or (isinstance(off, float) and math.isnan(off))) else 1
        if detected:
            off_val = float(off)  # type: ignore[arg-type]
            line_x = ref_x - off_val * px_per_cm
            off_tire = off_val / tire_w
            slope_val = 0.0 if slopes[i] is None else float(slopes[i])  # type: ignore[arg-type]
            angle_val = math.degrees(math.atan(slope_val))
            width_val = np.nan if widths[i] is None else float(widths[i])  # type: ignore[arg-type]
            conf = 0.85
        else:
            off_val = np.nan
            line_x = np.nan
            off_tire = np.nan
            slope_val = np.nan
            angle_val = np.nan
            width_val = np.nan
            conf = 0.10

        rows.append(
            {
                "frame": i,
                "time_s": i / fps,
                "section": "全体",
                "line_x_px": line_x,
                "offset_cm": off_val,
                "offset_tire": off_tire,
                "angle_deg": angle_val,
                "offset_cm_smooth": np.nan,
                "confidence": conf,
                "detected": detected,
                "width_px": width_val,
                "slope_a": slope_val,
            }
        )

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df["offset_cm_smooth"] = compute_offset_smooth(df["offset_cm"], smooth_window)
    return df


def test_postfilter_default_config_parameters() -> None:
    """DEFAULT_CONFIG['postfilter'] が改訂後のパラメータ構成であること。"""
    pf = DEFAULT_CONFIG["postfilter"]
    assert pf == {
        "enabled": True,
        "half_window": 4,
        "max_dev_cm": 4.0,
        "max_rate_cm_per_frame": 3.0,
        "max_gap_frames": 15,
        "short_run_frames": 5,
        "min_run_frames": 3,
        "width_window": 30,
        "width_ratio_range": [0.6, 1.6],
    }
    assert "isolated_gap" not in pf


def test_postfilter_real_data_review_cases() -> None:
    """実データ（29.97fps）のレビュー数列を再現し、957, 958, 1028 のみが除去されること。

    再現対象:
      - 715〜723（幅 55〜60px の正常連続区間、前後を幅 100px で挟む）: すべて残す
      - 930〜1040 の系列: 957, 958, 1028 のみ jump で除去し、950〜952 や 1032 等は残す
      - 1170〜1178（一部幅 55〜58px）: 検出フレームはすべて残す
      - 1244〜1252（一部幅 55〜58px）: すべて残す
      - 1264〜1272（1268 の小さな誤差 -2.8、幅 55px でも）: すべて残す
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    n = 1285
    offsets: list[float | None] = [None] * n
    widths: list[float | None] = [None] * n

    def set_val(frame: int, off: float, width: float = 100.0) -> None:
        offsets[frame] = off
        widths[frame] = width

    # --- 715〜723（レビューの 715〜720 の 9 値）+ 前後に幅 100px の正常区間 ---
    for f in range(700, 715):
        set_val(f, 9.1, 100.0)
    seq_715 = [9.1, 8.3, 7.8, 7.5, 7.3, 6.9, 7.2, 7.5, 8.0]
    widths_715 = [100.0, 100.0, 100.0, 55.0, 56.0, 57.0, 58.0, 59.0, 60.0]
    for k, (off, w) in enumerate(zip(seq_715, widths_715, strict=True)):
        set_val(715 + k, off, w)
    for f in range(724, 741):
        set_val(f, 8.0, 100.0)

    # --- 930〜1040 の系列 ---
    seq_930_1040: dict[int, float] = {
        930: -5.0,
        931: -4.0,
        932: -4.0,
        933: -3.0,
        934: -2.0,
        938: 2.0,
        939: 3.0,
        940: 4.0,
        941: 6.0,
        942: 8.0,
        943: 11.0,
        950: 26.0,
        951: 26.0,
        952: 27.0,
        957: -13.0,
        958: -14.0,
        982: -10.0,
        983: -11.0,
        984: -11.0,
        985: -11.0,
        986: -11.0,
        987: -11.0,
        988: -11.0,
        1019: -3.0,
        1020: -2.0,
        1024: -5.0,
        1028: 8.0,
        1032: -8.0,
        1035: -14.0,
        1036: -15.0,
        1037: -15.0,
        1038: -16.0,
        1039: -16.0,
        1040: -17.0,
    }
    for f, off in seq_930_1040.items():
        set_val(f, off, 100.0)

    # --- 1170〜1178（1170, 1176 は未検出、1173〜1175 は幅 55〜58px） ---
    seq_1170: dict[int, tuple[float, float]] = {
        1171: (9.0, 100.0),
        1172: (8.5, 100.0),
        1173: (8.4, 55.0),
        1174: (8.4, 56.0),
        1175: (7.8, 58.0),
        1177: (4.4, 100.0),
        1178: (4.4, 100.0),
    }
    for f, (off, w) in seq_1170.items():
        set_val(f, off, w)

    # --- 1244〜1252（1247〜1248 は幅 55〜58px） ---
    seq_1244 = [-10.5, -9.9, -9.3, -8.8, -8.9, -7.2, -6.6, -6.0, -5.4]
    widths_1244 = [100.0, 100.0, 100.0, 55.0, 58.0, 100.0, 100.0, 100.0, 100.0]
    for k, (off, w) in enumerate(zip(seq_1244, widths_1244, strict=True)):
        set_val(1244 + k, off, w)

    # --- 1264〜1272（1268 は前後から 1.7cm ずれ、幅 55px でも除去しない） ---
    seq_1264 = [-4.5, -4.6, -4.6, -5.2, -2.8, -4.5, -4.4, -4.2, -4.1]
    widths_1264 = [100.0, 100.0, 100.0, 100.0, 55.0, 100.0, 100.0, 100.0, 100.0]
    for k, (off, w) in enumerate(zip(seq_1264, widths_1264, strict=True)):
        set_val(1264 + k, off, w)

    df = _make_synthetic_frames(offsets, widths=widths, fps=29.97)
    df_before = df.copy(deep=True)
    res = apply_postfilter(df, cfg, fps=29.97)

    # 入力 DataFrame が破壊されていないこと
    pd.testing.assert_frame_equal(df, df_before)

    expected_rejected = {957, 958, 1028}
    actual_rejected = set(res.index[res["reject_reason"] != ""].tolist())
    assert actual_rejected == expected_rejected

    for f in expected_rejected:
        assert res.loc[f, "detected"] == 0
        assert res.loc[f, "reject_reason"] == "jump"
        assert pd.isna(res.loc[f, "line_x_px"])
        assert pd.isna(res.loc[f, "offset_cm"])
        assert pd.isna(res.loc[f, "offset_tire"])
        assert pd.isna(res.loc[f, "angle_deg"])
        assert pd.isna(res.loc[f, "offset_cm_smooth"])
        assert res.loc[f, "raw_offset_cm"] == pytest.approx(offsets[f])

    # それ以外の検出フレーム（幅 55〜60px の区間、950〜952、1032、1268 等）はすべて残ること
    for f, orig_off in enumerate(offsets):
        if orig_off is None:
            assert res.loc[f, "detected"] == 0
            assert res.loc[f, "reject_reason"] == ""
            assert pd.isna(res.loc[f, "raw_offset_cm"])
        elif f not in expected_rejected:
            assert res.loc[f, "detected"] == 1
            assert res.loc[f, "reject_reason"] == ""
            assert res.loc[f, "offset_cm"] == pytest.approx(orig_off)
            assert res.loc[f, "raw_offset_cm"] == pytest.approx(orig_off)


def test_postfilter_run_level_rules() -> None:
    """run 単位の両側不一致・片側不一致（短/長 run）・孤立短区間を検証する。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    # 1. 両側に比較対象があり両側とも |Δ| > allow -> jump で除去
    offsets_both: list[float | None] = (
        [0.0] * 8 + [None] * 2 + [30.0, 30.0] + [None] * 2 + [0.0] * 8
    )
    res_both = apply_postfilter(_make_synthetic_frames(offsets_both), cfg, fps=29.97)
    for idx in (10, 11):
        assert res_both.loc[idx, "detected"] == 0
        assert res_both.loc[idx, "reject_reason"] == "jump"
        assert res_both.loc[idx, "raw_offset_cm"] == pytest.approx(30.0)
    for idx in list(range(0, 8)) + list(range(14, 22)):
        assert res_both.loc[idx, "detected"] == 1
        assert res_both.loc[idx, "reject_reason"] == ""

    # 2. 片側のみ比較対象: 短い run（<= short_run_frames=5）は jump で除去
    offsets_one_short: list[float | None] = (
        [0.0] * 8 + [None] * 2 + [30.0] * 5 + [None] * 20
    )
    res_one_short = apply_postfilter(
        _make_synthetic_frames(offsets_one_short), cfg, fps=29.97
    )
    for idx in range(10, 15):
        assert res_one_short.loc[idx, "detected"] == 0
        assert res_one_short.loc[idx, "reject_reason"] == "jump"
    for idx in range(0, 8):
        assert res_one_short.loc[idx, "detected"] == 1

    # 3. 片側のみ比較対象: 長い run（> short_run_frames=5）は片側不一致では除去しない
    offsets_one_long: list[float | None] = (
        [0.0] * 8 + [None] * 2 + [30.0] * 6 + [None] * 20
    )
    res_one_long = apply_postfilter(
        _make_synthetic_frames(offsets_one_long), cfg, fps=29.97
    )
    for idx in list(range(0, 8)) + list(range(10, 16)):
        assert res_one_long.loc[idx, "detected"] == 1
        assert res_one_long.loc[idx, "reject_reason"] == ""

    # 4. 両側に比較対象なし（ギャップ > max_gap_frames=15）:
    #    min_run_frames=3 未満は isolated で除去、3 以上は残す
    offsets_iso: list[float | None] = (
        [0.0] * 8
        + [None] * 16
        + [0.0, 0.0]
        + [None] * 16
        + [0.0] * 3
        + [None] * 16
        + [0.0] * 8
    )
    res_iso = apply_postfilter(_make_synthetic_frames(offsets_iso), cfg, fps=29.97)
    for idx in (24, 25):
        assert res_iso.loc[idx, "detected"] == 0
        assert res_iso.loc[idx, "reject_reason"] == "isolated"
        assert pd.isna(res_iso.loc[idx, "offset_cm"])
        assert res_iso.loc[idx, "raw_offset_cm"] == pytest.approx(0.0)
    for idx in list(range(0, 8)) + list(range(42, 45)) + list(range(61, 69)):
        assert res_iso.loc[idx, "detected"] == 1
        assert res_iso.loc[idx, "reject_reason"] == ""


def test_postfilter_in_run_spike_and_fast_ramp() -> None:
    """run 内スパイクが除去され、1 フレーム 3cm の高速線形変化や小さな誤差は残ること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    # run 内部の 1 フレームスパイク（10.0 > max_dev_cm=4.0）と小さな誤差（3.5 <= 4.0）
    offsets: list[float | None] = [0.0] * 30
    offsets[10] = 10.0
    offsets[20] = 3.5
    df = _make_synthetic_frames(offsets)
    res = apply_postfilter(df, cfg, fps=29.97)

    assert res.loc[10, "detected"] == 0
    assert res.loc[10, "reject_reason"] == "jump"
    assert pd.isna(res.loc[10, "offset_cm"])
    assert pd.isna(res.loc[10, "offset_cm_smooth"])
    assert res.loc[10, "raw_offset_cm"] == pytest.approx(10.0)

    assert res.loc[20, "detected"] == 1
    assert res.loc[20, "reject_reason"] == ""
    assert res.loc[20, "offset_cm"] == pytest.approx(3.5)

    # run の先頭・末尾のフレームは run 内スパイク判定の対象外であること
    edge_offsets: list[float | None] = [0.0] * 10 + [16.0] + [None] * 20
    res_edge = apply_postfilter(_make_synthetic_frames(edge_offsets), cfg, fps=29.97)
    assert (res_edge.loc[0:10, "detected"] == 1).all()
    assert (res_edge.loc[0:10, "reject_reason"] == "").all()

    head_offsets: list[float | None] = [None] * 20 + [16.0] + [0.0] * 10
    res_head = apply_postfilter(_make_synthetic_frames(head_offsets), cfg, fps=29.97)
    assert (res_head.loc[20:30, "detected"] == 1).all()
    assert (res_head.loc[20:30, "reject_reason"] == "").all()

    # 1 フレーム 3cm で 20 フレーム線形に変化する区間および V 字折り返しはすべて残ること
    ramp: list[float | None] = (
        [0.0] * 10 + [3.0 * k for k in range(1, 21)] + [60.0] * 10
    )
    res_ramp = apply_postfilter(_make_synthetic_frames(ramp), cfg, fps=29.97)
    assert (res_ramp["detected"] == 1).all()
    assert (res_ramp["reject_reason"] == "").all()

    v_ramp: list[float | None] = [3.0 * k for k in range(20)] + [
        3.0 * (18 - k) for k in range(19)
    ]
    res_v = apply_postfilter(_make_synthetic_frames(v_ramp), cfg, fps=29.97)
    assert (res_v["detected"] == 1).all()
    assert (res_v["reject_reason"] == "").all()


def test_postfilter_width_auxiliary_condition() -> None:
    """幅は単独では除去されず、しきい値半減超過との組み合わせ時のみ width で除去されること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    # 1. 幅異常単独（0.5 倍・1.8 倍）では値が滑らかなら除去されないこと
    offsets_flat: list[float | None] = [1.5] * 40
    widths_flat: list[float | None] = [100.0] * 40
    widths_flat[20] = 50.0   # 0.5 倍（< 0.6）
    widths_flat[30] = 180.0  # 1.8 倍（> 1.6）
    res_flat = apply_postfilter(
        _make_synthetic_frames(offsets_flat, widths=widths_flat), cfg, fps=29.97
    )
    assert (res_flat["detected"] == 1).all()
    assert (res_flat["reject_reason"] == "").all()

    # 2. run 内の小さな振れ（max_dev_cm=4.0 以下）+ 幅異常でも width では除去されないこと
    offsets_inrun: list[float | None] = [0.0] * 10 + [3.0] + [0.0] * 10
    widths_inrun_abn: list[float | None] = [100.0] * 10 + [55.0] + [100.0] * 10
    res_inrun_abn = apply_postfilter(
        _make_synthetic_frames(offsets_inrun, widths=widths_inrun_abn), cfg, fps=29.97
    )
    assert (res_inrun_abn["detected"] == 1).all()
    assert (res_inrun_abn["reject_reason"] == "").all()

    # 3. run 単位判定の半減超過（g=4 -> allow=16, allow/2=8 < 10 <= 16）+ 幅異常 -> width で除去
    offsets_run: list[float | None] = [0.0] * 10 + [None] * 3 + [10.0, 10.0] + [None] * 20
    widths_run_abn: list[float | None] = (
        [100.0] * 10 + [None] * 3 + [55.0, 55.0] + [None] * 20
    )
    res_run_abn = apply_postfilter(
        _make_synthetic_frames(offsets_run, widths=widths_run_abn), cfg, fps=29.97
    )
    for idx in (13, 14):
        assert res_run_abn.loc[idx, "detected"] == 0
        assert res_run_abn.loc[idx, "reject_reason"] == "width"
        assert res_run_abn.loc[idx, "raw_offset_cm"] == pytest.approx(10.0)
    assert (res_run_abn.loc[0:9, "detected"] == 1).all()

    # 同じ run でも幅が正常なら残ること
    res_run_ok = apply_postfilter(_make_synthetic_frames(offsets_run), cfg, fps=29.97)
    for idx in (13, 14):
        assert res_run_ok.loc[idx, "detected"] == 1
        assert res_run_ok.loc[idx, "reject_reason"] == ""

    # 4. 通常しきい値も超えている場合は jump が width に優先すること
    offsets_prio: list[float | None] = [0.0] * 10 + [16.0] + [0.0] * 10
    widths_prio: list[float | None] = [100.0] * 10 + [55.0] + [100.0] * 10
    res_prio = apply_postfilter(
        _make_synthetic_frames(offsets_prio, widths=widths_prio), cfg, fps=29.97
    )
    assert res_prio.loc[10, "detected"] == 0
    assert res_prio.loc[10, "reject_reason"] == "jump"


def test_postfilter_disabled_and_empty_df() -> None:
    """postfilter.enabled=False で値が変化しないこと、および空 DataFrame を処理できること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg["postfilter"]["enabled"] = False

    offsets: list[float | None] = [0.0] * 20 + [None] * 18 + [0.0] * 2 + [None] * 18
    widths: list[float | None] = [100.0 if v is not None else None for v in offsets]
    offsets[5] = 20.0   # jump 条件を満たす
    widths[12] = 55.0   # width 異常

    df = _make_synthetic_frames(offsets, widths=widths)
    res = apply_postfilter(df, cfg, fps=29.97)

    assert (res["detected"] == df["detected"]).all()
    assert (res["reject_reason"] == "").all()
    for col in ("line_x_px", "offset_cm", "offset_tire", "angle_deg", "offset_cm_smooth"):
        np.testing.assert_allclose(
            res[col].to_numpy(dtype=float),
            df[col].to_numpy(dtype=float),
            equal_nan=True,
        )

    # 空の DataFrame でも例外が出ず必要列が付与されること
    empty_df = _make_synthetic_frames([])
    empty_res = apply_postfilter(empty_df, copy.deepcopy(DEFAULT_CONFIG), fps=29.97)
    assert len(empty_res) == 0
    assert "reject_reason" in empty_res.columns
    assert "raw_offset_cm" in empty_res.columns
    assert "offset_cm_smooth" in empty_res.columns


def test_postfilter_strict_in_run_spike_and_no_inrun_width_reject() -> None:
    """速い実変化・幅異常を伴う滑らかな端フレームを残し、厳密な run 内スパイクのみ除去すること。"""
    cfg = copy.deepcopy(DEFAULT_CONFIG)

    # 1. 751〜757: 1 フレーム 4cm 超を含む速い変化 + 幅変化でも除去されないこと
    offsets_751: list[float | None] = [None] * 770
    widths_751: list[float | None] = [None] * 770
    seq_751 = [-30.0, -26.0, -22.0, -17.0, -13.0, -9.0, -7.0]
    w_751 = [57.0, 131.0, 153.0, 120.0, 110.0, 105.0, 100.0]
    for k, (off, w) in enumerate(zip(seq_751, w_751, strict=True)):
        offsets_751[751 + k] = off
        widths_751[751 + k] = w

    res_751 = apply_postfilter(
        _make_synthetic_frames(offsets_751, widths=widths_751), cfg, fps=29.97
    )
    for f, orig_off in zip(range(751, 758), seq_751, strict=True):
        assert res_751.loc[f, "detected"] == 1
        assert res_751.loc[f, "reject_reason"] == ""
        assert res_751.loc[f, "offset_cm"] == pytest.approx(orig_off)
    assert (res_751["reject_reason"] == "").all()

    # 2. 700〜712: 700 の幅だけ 48px・ほか 100px（前後は未検出）でも除去されないこと
    offsets_700: list[float | None] = [None] * 725
    widths_700: list[float | None] = [None] * 725
    seq_700: dict[int, tuple[float, float]] = {
        700: (26.0, 48.0),
        701: (24.0, 100.0),
        702: (22.0, 100.0),
        703: (21.0, 100.0),
        706: (16.0, 100.0),
        707: (15.0, 100.0),
        708: (14.0, 100.0),
        709: (13.0, 100.0),
        710: (12.0, 100.0),
        711: (11.0, 100.0),
        712: (10.0, 100.0),
    }
    for f, (off, w) in seq_700.items():
        offsets_700[f] = off
        widths_700[f] = w

    res_700 = apply_postfilter(
        _make_synthetic_frames(offsets_700, widths=widths_700), cfg, fps=29.97
    )
    for f, (orig_off, _) in seq_700.items():
        assert res_700.loc[f, "detected"] == 1
        assert res_700.loc[f, "reject_reason"] == ""
        assert res_700.loc[f, "offset_cm"] == pytest.approx(orig_off)
    assert (res_700["reject_reason"] == "").all()

    # 3. run 内（10〜14）の 12:+9 のみがスパイクとして除去されること
    offsets_spike: list[float | None] = [None] * 25
    for f, off in ((10, 0.0), (11, 0.0), (12, 9.0), (13, 0.0), (14, 0.0)):
        offsets_spike[f] = off

    res_spike = apply_postfilter(_make_synthetic_frames(offsets_spike), cfg, fps=29.97)
    assert res_spike.loc[12, "detected"] == 0
    assert res_spike.loc[12, "reject_reason"] == "jump"
    assert pd.isna(res_spike.loc[12, "offset_cm"])
    assert res_spike.loc[12, "raw_offset_cm"] == pytest.approx(9.0)
    for f in (10, 11, 13, 14):
        assert res_spike.loc[f, "detected"] == 1
        assert res_spike.loc[f, "reject_reason"] == ""
        assert res_spike.loc[f, "offset_cm"] == pytest.approx(0.0)
