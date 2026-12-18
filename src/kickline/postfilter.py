"""時間方向の整合性チェックによる誤検出除去（後処理フィルタ）モジュール。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_offset_smooth(offset_cm: pd.Series, smooth_window: int) -> pd.Series:
    """有効な横ズレ値に対し、中央寄せ移動中央値で平滑化系列を算出する。

    未検出や除去によって欠損（NaN）となっている行は NaN のまま維持する。

    Args:
        offset_cm: フレームごとの横ズレ系列 [cm]。
        smooth_window: 移動中央値の窓幅（フレーム数）。1 未満は 1 に丸める。

    Returns:
        平滑化された横ズレ系列 [cm]。
    """
    win = max(1, int(smooth_window))
    if len(offset_cm) == 0:
        return pd.Series(dtype=float, index=offset_cm.index)

    smoothed = offset_cm.rolling(window=win, center=True, min_periods=1).median()
    return smoothed.where(offset_cm.notna(), np.nan)


def _extract_runs(valid: np.ndarray) -> list[tuple[int, int]]:
    """有効な検出フラグが連続する区間（run）の ``(start, end)`` リストを抽出する。"""
    n = len(valid)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if valid[i]:
            start = i
            while i < n and valid[i]:
                i += 1
            runs.append((start, i))
        else:
            i += 1
    return runs


def _evaluate_runs(
    runs: list[tuple[int, int]],
    offset_cm: np.ndarray,
    max_dev_cm: float,
    max_rate_cm_per_frame: float,
    max_gap_frames: int,
    short_run_frames: int,
    min_run_frames: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """連続検出区間（run）単位の整合性と孤立性を判定する。

    各 run について、前方向および後方向に ``max_gap_frames`` 以内で最も近い
    run 外の検出フレームを探し、run 側の端フレームの値との差 ``|Δ|`` と
    フレーム間隔 ``g`` から許容量 ``allow = max_dev_cm + max_rate_cm_per_frame * g``
    を計算して判定する。

    - 比較対象が両側にあり、両側とも ``|Δ| > allow`` なら run 全体を ``jump`` で除去する。
      また、``run_len <= short_run_frames`` の短い run が前後両側から同じ向きに飛び出し、
      両側とも ``max(max_dev_cm, max_rate_cm_per_frame * g)`` を超える往復スパイクも
      ``jump`` として除去する。
    - 比較対象が片側だけなら、``run_len <= short_run_frames`` かつその側で
      ``|Δ| > allow`` のとき run 全体を ``jump`` で除去する。
    - 比較対象がどちらにもなく ``run_len < min_run_frames`` なら ``isolated`` で除去する。

    併せて、幅異常の補助判定向けに ``allow`` を半分にした条件に該当するフレームのマスクも返す。

    Returns:
        ``(jump_mask, iso_mask, half_jump_mask)`` のタプル。
    """
    n = len(offset_cm)
    jump_mask = np.zeros(n, dtype=bool)
    iso_mask = np.zeros(n, dtype=bool)
    half_jump_mask = np.zeros(n, dtype=bool)

    num_runs = len(runs)
    for idx, (start, end) in enumerate(runs):
        run_len = end - start
        v_start = float(offset_cm[start])
        v_end = float(offset_cm[end - 1])

        has_prev = False
        d_prev = 0.0
        g_prev = 0
        allow_prev = 0.0
        if idx > 0:
            prev_i = runs[idx - 1][1] - 1
            g_prev = start - prev_i
            if g_prev <= max_gap_frames:
                has_prev = True
                d_prev = v_start - float(offset_cm[prev_i])
                allow_prev = max_dev_cm + max_rate_cm_per_frame * g_prev

        has_next = False
        d_next = 0.0
        g_next = 0
        allow_next = 0.0
        if idx + 1 < num_runs:
            next_i = runs[idx + 1][0]
            g_next = next_i - (end - 1)
            if g_next <= max_gap_frames:
                has_next = True
                d_next = v_end - float(offset_cm[next_i])
                allow_next = max_dev_cm + max_rate_cm_per_frame * g_next

        if has_prev and has_next:
            abs_prev = abs(d_prev)
            abs_next = abs(d_next)
            both_exceed = abs_prev > allow_prev and abs_next > allow_next
            rebound_spike = (
                run_len <= short_run_frames
                and (d_prev * d_next > 0.0)
                and abs_prev > max(max_dev_cm, max_rate_cm_per_frame * g_prev)
                and abs_next > max(max_dev_cm, max_rate_cm_per_frame * g_next)
            )
            if both_exceed or rebound_spike:
                jump_mask[start:end] = True
            elif abs_prev > allow_prev * 0.5 and abs_next > allow_next * 0.5:
                half_jump_mask[start:end] = True
        elif has_prev or has_next:
            if run_len <= short_run_frames:
                abs_d = abs(d_prev) if has_prev else abs(d_next)
                allow = allow_prev if has_prev else allow_next
                if abs_d > allow:
                    jump_mask[start:end] = True
                elif abs_d > allow * 0.5:
                    half_jump_mask[start:end] = True
        else:
            if run_len < min_run_frames:
                iso_mask[start:end] = True

    return jump_mask, iso_mask, half_jump_mask


def _evaluate_in_run_spikes(
    runs: list[tuple[int, int]],
    offset_cm: np.ndarray,
    max_dev_cm: float,
) -> np.ndarray:
    """各 run 内部の単発スパイクを判定する。

    長さ 3 以上の run について、直前と直後の両方のフレームが同じ run 内に存在する
    フレーム（先頭と末尾を除く各フレーム）だけを対象とし、以下のすべてを満たすときに
    スパイクとして検出する:

    - ``|x - prev| > max_dev_cm``
    - ``|x - next| > max_dev_cm``
    - ``|prev - next| <= max_dev_cm``

    Returns:
        スパイク判定マスク（``bool`` 配列）。
    """
    n = len(offset_cm)
    spike_mask = np.zeros(n, dtype=bool)
    if n == 0:
        return spike_mask

    for start, end in runs:
        if end - start < 3:
            continue

        for i in range(start + 1, end - 1):
            prev_val = float(offset_cm[i - 1])
            val = float(offset_cm[i])
            next_val = float(offset_cm[i + 1])

            if (
                abs(val - prev_val) > max_dev_cm
                and abs(val - next_val) > max_dev_cm
                and abs(prev_val - next_val) <= max_dev_cm
            ):
                spike_mask[i] = True

    return spike_mask


def _find_abnormal_width(
    detected: np.ndarray,
    width_px: np.ndarray,
    width_window: int,
    ratio_min: float,
    ratio_max: float,
) -> np.ndarray:
    """前後 ``width_window`` フレームの白線幅中央値から比率が外れるフレームを判定する。"""
    n = len(detected)
    abnormal = np.zeros(n, dtype=bool)
    if n == 0 or width_window <= 0:
        return abnormal

    has_width = detected & np.isfinite(width_px) & (width_px > 0.0)
    det_indices = np.flatnonzero(has_width)
    m = int(det_indices.size)
    if m < 2:
        return abnormal

    for k in range(m):
        i = int(det_indices[k])
        neighbors: list[float] = []

        p = k - 1
        while p >= 0 and (i - int(det_indices[p])) <= width_window:
            neighbors.append(float(width_px[det_indices[p]]))
            p -= 1

        q = k + 1
        while q < m and (int(det_indices[q]) - i) <= width_window:
            neighbors.append(float(width_px[det_indices[q]]))
            q += 1

        if not neighbors:
            continue

        med_w = float(np.median(neighbors))
        if med_w <= 0.0:
            continue

        ratio = float(width_px[i]) / med_w
        if ratio < ratio_min or ratio > ratio_max:
            abnormal[i] = True

    return abnormal


def apply_postfilter(
    frames_df: pd.DataFrame,
    cfg: dict[str, Any],
    fps: float,
) -> pd.DataFrame:
    """時間方向の整合性に基づき、白線検出結果から誤検出フレームを除去する。

    全フレーム（未来のフレームを含む）を参照し、``detected == 1`` の連続検出区間（run）を
    単位として以下の 3 段階の判定を 1 パスで順に適用する（除去後の再判定は行わない）:

    1. **run 単位の整合性・孤立判定（``jump`` / ``isolated``）**:
       各 run について前後 ``max_gap_frames``（既定 15）以内で最も近い run 外の検出フレームを
       探し、端フレームとの値差 ``|Δ|`` とフレーム間隔 ``g`` から許容量
       ``allow = max_dev_cm + max_rate_cm_per_frame * g``（既定 ``4.0 + 3.0 * g``）を算出する。
       - 両側に比較対象があり、両側とも ``|Δ| > allow``（または ``short_run_frames`` 以下の
         短い run が前後両方から同じ向きに飛び出し両側とも
         ``max(max_dev_cm, max_rate_cm_per_frame * g)`` を超える往復スパイク）なら
         run 全体を ``"jump"`` で除去する。
       - 片側だけに比較対象がある場合、run 長が ``short_run_frames``（既定 5）以下で
         その側が ``|Δ| > allow`` なら run 全体を ``"jump"`` で除去する。
       - どちら側にも比較対象がなく run 長が ``min_run_frames``（既定 3）未満なら
         run 全体を ``"isolated"`` で除去する。
    2. **run 内部のスパイク判定（``jump``）**:
       長さ 3 以上の run について、直前と直後の両方のフレームが同じ run 内に存在する
       （先頭・末尾を除く）各フレーム ``x`` を対象に、``|x - prev| > max_dev_cm`` かつ
       ``|x - next| > max_dev_cm`` かつ ``|prev - next| <= max_dev_cm`` を満たすとき
       ``"jump"`` で除去する。
    3. **白線幅の補助判定（``width``）**:
       幅異常単独では除去しない。前後 ``width_window``（既定 30）フレームの ``width_px``
       中央値に対する比が ``width_ratio_range``（既定 ``[0.6, 1.6]``）の範囲外であり、
       かつ上記 1 の run 単位判定で ``|Δ|`` が許容量の半分（``allow / 2``）を超える場合に
       限り ``"width"`` で除去する（run 内部のスパイク判定には適用しない）。

    除去されたフレームは ``detected = 0`` とし、``line_x_px`` / ``offset_cm`` /
    ``offset_tire`` / ``angle_deg`` を NaN にして ``reject_reason`` 列に除去理由
    （``"jump"`` / ``"isolated"`` / ``"width"``、該当なしは ``""``）を設定する。
    除去前の ``offset_cm`` は全フレームについて ``raw_offset_cm`` 列へ保持し
    （未検出は NaN）、最後に ``offset_cm_smooth`` を再計算する。

    Args:
        frames_df: フレームごとの解析結果 DataFrame（``width_px``, ``slope_a`` 列を含む）。
            入力自体は変更せず、コピーを処理して返す。
        cfg: 設定辞書（``postfilter`` および ``detection.smooth_window`` を参照）。
        fps: 動画のフレームレート [fps]。

    Returns:
        後処理適用後の新しい DataFrame。
    """
    _ = fps  # 将来的な時間換算パラメータ拡張に備えて引数として受け取る
    out = frames_df.copy()

    pf_cfg = cfg.get("postfilter", {})
    enabled = bool(pf_cfg.get("enabled", True))
    det_cfg = cfg.get("detection", {})
    smooth_window = max(1, int(det_cfg.get("smooth_window", 5)))

    n = len(out)
    if n == 0:
        if "reject_reason" not in out.columns:
            out["reject_reason"] = pd.Series([], dtype="object", index=out.index)
        if "raw_offset_cm" not in out.columns:
            out["raw_offset_cm"] = pd.Series([], dtype=float, index=out.index)
        if "offset_cm_smooth" not in out.columns:
            out["offset_cm_smooth"] = pd.Series([], dtype=float, index=out.index)
        return out

    if not enabled:
        if "reject_reason" not in out.columns:
            out["reject_reason"] = [""] * n
        if "raw_offset_cm" not in out.columns:
            detected_orig = out["detected"].to_numpy(dtype=np.int64) == 1
            offset_orig = out["offset_cm"].to_numpy(dtype=np.float64)
            out["raw_offset_cm"] = np.where(detected_orig, offset_orig, np.nan)
        return out

    max_dev_cm = float(pf_cfg.get("max_dev_cm", 4.0))
    max_rate_cm_per_frame = float(pf_cfg.get("max_rate_cm_per_frame", 3.0))
    max_gap_frames = int(pf_cfg.get("max_gap_frames", 15))
    short_run_frames = int(pf_cfg.get("short_run_frames", 5))
    min_run_frames = int(pf_cfg.get("min_run_frames", 3))
    width_window = int(pf_cfg.get("width_window", 30))
    width_ratio_range = pf_cfg.get("width_ratio_range", [0.6, 1.6])
    ratio_min = float(width_ratio_range[0])
    ratio_max = float(width_ratio_range[1])

    detected = out["detected"].to_numpy(dtype=np.int64, copy=True) == 1
    offset_cm = out["offset_cm"].to_numpy(dtype=np.float64, copy=True)
    raw_offset_cm = np.where(detected, offset_cm, np.nan)
    reject_reason = np.full(n, "", dtype=object)

    valid = detected & np.isfinite(offset_cm)
    runs = _extract_runs(valid)

    # 1. run 単位の整合性・孤立判定
    run_jump_mask, run_iso_mask, run_half_jump_mask = _evaluate_runs(
        runs,
        offset_cm,
        max_dev_cm,
        max_rate_cm_per_frame,
        max_gap_frames,
        short_run_frames,
        min_run_frames,
    )
    detected[run_jump_mask] = False
    reject_reason[run_jump_mask] = "jump"
    detected[run_iso_mask] = False
    reject_reason[run_iso_mask] = "isolated"

    # 2. run 内部のスパイク判定
    spike_mask = _evaluate_in_run_spikes(runs, offset_cm, max_dev_cm)
    spike_apply = detected & spike_mask
    detected[spike_apply] = False
    reject_reason[spike_apply] = "jump"

    # 3. 幅異常の補助判定（しきい値を半分にした判定 1 と組み合わせる）
    if "width_px" in out.columns:
        width_px = out["width_px"].to_numpy(dtype=np.float64, copy=True)
        width_abnormal = _find_abnormal_width(
            detected, width_px, width_window, ratio_min, ratio_max
        )
        width_mask = detected & width_abnormal & run_half_jump_mask
        detected[width_mask] = False
        reject_reason[width_mask] = "width"

    rejected_any = reject_reason != ""

    out["detected"] = detected.astype(np.int64)
    for col in ("line_x_px", "offset_cm", "offset_tire", "angle_deg"):
        if col in out.columns:
            vals = out[col].to_numpy(dtype=np.float64, copy=True)
            vals[rejected_any] = np.nan
            out[col] = vals

    out["reject_reason"] = reject_reason.tolist()
    out["raw_offset_cm"] = raw_offset_cm
    out["offset_cm_smooth"] = compute_offset_smooth(out["offset_cm"], smooth_window)

    return out
