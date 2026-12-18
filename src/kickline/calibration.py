"""巻尺による縮尺キャリブレーションおよび車体中心線推定モジュール。"""

from __future__ import annotations

from collections.abc import Sequence
import math
import os
import sys
from typing import Any

import cv2
import numpy as np

from kickline.io_utils import imread_unicode, open_video, resolve_path, video_info

_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".webm"}
)


def gui_available() -> bool:
    """GUI ウィンドウを表示できる環境かどうかを判定する。

    Linux では環境変数 ``DISPLAY`` と ``WAYLAND_DISPLAY`` の両方が空または未設定なら
    ``False`` を返す。Windows と macOS では ``True`` を返す。
    """
    if sys.platform.startswith("linux"):
        return bool(
            os.environ.get("DISPLAY", "").strip()
            or os.environ.get("WAYLAND_DISPLAY", "").strip()
        )
    return True


def load_reference_image(path: str | os.PathLike[str]) -> np.ndarray:
    """寸法基準ファイル（画像または動画の先頭フレーム）を BGR 画像として読み込む。

    拡張子が動画形式の場合は先頭フレームを 1 枚読み込み、それ以外は画像として
    読み込む。非 ASCII パスおよび NFD/NFC 正規化の差異に対応する。

    Args:
        path: 寸法基準画像または動画ファイルのパス。

    Returns:
        読み込んだ BGR 画像配列（shape=(H, W, 3), dtype=uint8）。

    Raises:
        FileNotFoundError: ファイルが見つからない場合。
        RuntimeError: 画像または動画フレームの読み込みに失敗した場合。
    """
    resolved = resolve_path(path)
    if resolved.suffix.lower() in _VIDEO_EXTENSIONS:
        cap = open_video(resolved)
        try:
            ret, frame = cap.read()
        finally:
            cap.release()
        if not ret or frame is None:
            raise RuntimeError(f"寸法基準動画からフレームを読み込めませんでした: {resolved}")
        return frame

    return imread_unicode(resolved, cv2.IMREAD_COLOR)


def tape_scale(
    p1: Sequence[float],
    p2: Sequence[float],
    cm1: float,
    cm2: float,
) -> tuple[float, float]:
    """巻尺上の 2 点と目盛値から縮尺 [px/cm] と計測ライン y 座標を求める。

    Args:
        p1: 1 点目の画像座標 ``(x1, y1)`` [px]。
        p2: 2 点目の画像座標 ``(x2, y2)`` [px]。
        cm1: 1 点目の巻尺目盛値 [cm]。
        cm2: 2 点目の巻尺目盛値 [cm]。

    Returns:
        ``(px_per_cm, measure_row_y)`` のタプル。
        ``measure_row_y`` は 2 点の y 座標の平均。

    Raises:
        ValueError: ``cm1`` と ``cm2`` が同じ値、または 2 点が同一座標の場合。
    """
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    diff_cm = abs(float(cm2) - float(cm1))
    if diff_cm == 0.0:
        raise ValueError("2 点の目盛値（cm1, cm2）には異なる値を指定してください。")

    dist_px = math.hypot(x2 - x1, y2 - y1)
    if dist_px <= 0.0:
        raise ValueError("巻尺上の 2 点には異なる座標を指定してください。")

    px_per_cm = dist_px / diff_cm
    measure_row_y = 0.5 * (y1 + y2)
    return float(px_per_cm), float(measure_row_y)


def _detect_tape_band(
    hsv: np.ndarray,
) -> tuple[float, float, float, int, np.ndarray]:
    """HSV 画像から巻尺の白い帯を検出し、中心線 ``y = c * x + d`` と半幅を返す。

    Returns:
        ``(c, d, band_half_h, n_inliers, band_mask)`` のタプル。

    Raises:
        RuntimeError: 巻尺の白い帯を検出できない場合。
    """
    h, w = hsv.shape[:2]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # 縦方向のトップハット変換で、周囲の床より明るい細長い水平帯を強調する
    k_vert = max(31, int(round(h * 0.20)) | 1)
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_vert))
    v_open = cv2.morphologyEx(v_ch, cv2.MORPH_OPEN, kernel_v)
    v_tophat = cv2.subtract(v_ch, v_open)

    # 明るく低彩度かつ縦方向の局所背景より十分に明るい画素を巻尺の白地候補とする
    band_mask = (
        (v_ch >= 165) & (s_ch <= 85) & (v_tophat >= 22)
    ).astype(np.uint8) * 255

    # 小さな孤立ノイズを除去し、横方向のクロージングで黒い目盛や数字の隙間を埋める
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    band_mask = cv2.morphologyEx(band_mask, cv2.MORPH_OPEN, kernel_open)

    k_close_h = max(7, int(round(w * 0.012)) | 1)
    kernel_close_h = cv2.getStructuringElement(cv2.MORPH_RECT, (k_close_h, 1))
    band_mask = cv2.morphologyEx(band_mask, cv2.MORPH_CLOSE, kernel_close_h)

    # 行ごとの白地割合を縦方向に軽く平滑化し、帯がわずかに傾いていても粗い中心行を拾う
    row_ratio = np.mean(band_mask > 0, axis=1)
    smooth_h = max(7, int(round(h * 0.035)) | 1)
    kernel_1d = np.ones(smooth_h, dtype=np.float64) / float(smooth_h)
    smoothed = np.convolve(row_ratio, kernel_1d, mode="same")
    coarse_y = int(np.argmax(smoothed))
    if float(smoothed[coarse_y]) < 0.15:
        raise RuntimeError("画像から巻尺の白い帯を検出できませんでした。")

    # 粗い中心行の上下で、一定間隔の列ごとに帯の上端・下端を探索する
    search_half_h = max(60, int(round(h * 0.16)))
    y_lo = max(0, coarse_y - search_half_h)
    y_hi = min(h, coarse_y + search_half_h + 1)

    col_step = max(16, int(round(w / 32.0)))
    half_col_w = max(4, int(round(w * 0.008)))
    min_band_h = max(8.0, float(h) * 0.015)
    max_band_h = float(h) * 0.16

    gap_fill_k = max(3, int(round(h * 0.006)) | 1)
    kernel_gap = np.ones((gap_fill_k, 1), dtype=np.uint8)

    col_xs: list[float] = []
    col_ymids: list[float] = []
    col_hs: list[float] = []

    for x_c in range(col_step // 2, w - col_step // 2 + 1, col_step):
        x0 = max(0, x_c - half_col_w)
        x1 = min(w, x_c + half_col_w + 1)
        strip = band_mask[y_lo:y_hi, x0:x1] > 0
        col_prof = (np.mean(strip, axis=1) >= 0.45).astype(np.uint8)
        if not np.any(col_prof):
            continue

        col_prof = cv2.morphologyEx(
            col_prof.reshape(-1, 1), cv2.MORPH_CLOSE, kernel_gap
        ).ravel()

        padded = np.zeros(col_prof.size + 2, dtype=np.int8)
        padded[1:-1] = (col_prof > 0).astype(np.int8)
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)

        best_run: tuple[int, int] | None = None
        best_score = -float("inf")
        for s_idx, e_idx in zip(starts, ends):
            run_h = float(e_idx - s_idx)
            if not (min_band_h <= run_h <= max_band_h):
                continue
            mid_y = float(y_lo) + 0.5 * (float(s_idx) + float(e_idx - 1))
            dist = abs(mid_y - float(coarse_y))
            run_score = run_h - 0.15 * dist
            if run_score > best_score:
                best_score = run_score
                best_run = (int(s_idx), int(e_idx))

        if best_run is not None:
            s_idx, e_idx = best_run
            y_top = float(y_lo + s_idx)
            y_bot = float(y_lo + e_idx - 1)
            col_xs.append(float(x_c))
            col_ymids.append(0.5 * (y_top + y_bot))
            col_hs.append(float(e_idx - s_idx))

    if len(col_xs) < 4:
        raise RuntimeError("巻尺の帯を十分な列数で追跡できませんでした。")

    xs_arr = np.asarray(col_xs, dtype=np.float64)
    ymids_arr = np.asarray(col_ymids, dtype=np.float64)
    hs_arr = np.asarray(col_hs, dtype=np.float64)

    # ボルトや反射で異常な幅になった列を除外してから RANSAC で中心線を当てはめる
    med_h = float(np.median(hs_arr))
    valid_h = (hs_arr >= 0.55 * med_h) & (hs_arr <= 1.55 * med_h)
    if int(np.count_nonzero(valid_h)) >= 4:
        xs_fit = xs_arr[valid_h]
        ymids_fit = ymids_arr[valid_h]
        hs_fit = hs_arr[valid_h]
    else:
        xs_fit = xs_arr
        ymids_fit = ymids_arr
        hs_fit = hs_arr

    ransac_thresh = max(3.5, med_h * 0.20)
    try:
        c, d, n_inliers = _robust_fit_line(
            xs_fit,
            ymids_fit,
            thresh_px=ransac_thresh,
            iters=300,
            seed=0,
        )
    except RuntimeError as exc:
        raise RuntimeError("巻尺の帯中心線の直線当てはめに失敗しました。") from exc

    if n_inliers < 4 or abs(c) > 0.35:
        raise RuntimeError("水平に近い巻尺の帯を検出できませんでした。")

    inlier_mask = np.abs(ymids_fit - (c * xs_fit + d)) <= ransac_thresh
    band_h = float(np.median(hs_fit[inlier_mask])) if np.any(inlier_mask) else med_h
    return float(c), float(d), 0.5 * band_h, int(n_inliers), band_mask


def _detect_red_labels(
    img: np.ndarray,
    hsv: np.ndarray,
    c: float,
    d: float,
    band_half_h: float,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int]], np.ndarray]:
    """巻尺の帯内部から 10cm 赤ラベルの候補中心と x 範囲を抽出する。

    Returns:
        ``(candidates, red_boxes, red_mask_roi)`` のタプル。
        ``candidates`` は ``(cx, cy, area)`` のリスト、``red_boxes`` は各成分の
        ``(x_left, x_right)`` リスト。
    """
    h, w = img.shape[:2]
    band_h = 2.0 * band_half_h
    margin_y = max(6.0, band_half_h * 1.15)

    y_at_left = d
    y_at_right = c * float(w - 1) + d
    roi_y0 = max(0, int(math.floor(min(y_at_left, y_at_right) - margin_y)) - 2)
    roi_y1 = min(h, int(math.ceil(max(y_at_left, y_at_right) + margin_y)) + 3)

    roi_bgr = img[roi_y0:roi_y1, :]
    roi_hsv = hsv[roi_y0:roi_y1, :]
    rh = roi_hsv[:, :, 0]
    rs = roi_hsv[:, :, 1]
    rv = roi_hsv[:, :, 2]

    rb = roi_bgr[:, :, 0].astype(np.int16)
    rg = roi_bgr[:, :, 1].astype(np.int16)
    rr = roi_bgr[:, :, 2].astype(np.int16)
    redness = rr - np.maximum(rg, rb)

    ys_roi = np.arange(roi_y0, roi_y1, dtype=np.float64)[:, None]
    xs_roi = np.arange(w, dtype=np.float64)[None, :]
    in_tape_roi = np.abs(ys_roi - (c * xs_roi + d)) <= margin_y

    # 露出オーバーの薄い赤ラベルにも対応するよう、色相と R - max(G, B) を緩めに併用する
    red_hue = (rh <= 14) | (rh >= 160)
    raw_red = (
        in_tape_roi
        & red_hue
        & (rs >= 35)
        & (rv >= 140)
        & (redness >= 18)
    ).astype(np.uint8) * 255

    # 赤ラベル内部の白抜き数字による分断を防ぐためクロージングを行う
    close_k = max(5, int(round(band_h * 0.25)) | 1)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_k, close_k))
    closed_red = cv2.morphologyEx(raw_red, cv2.MORPH_CLOSE, kernel_close)

    n_labels, label_map, stats, centroids = cv2.connectedComponentsWithStats(
        closed_red, connectivity=8
    )

    min_w = max(4.0, band_h * 0.15)
    max_w = min(float(w) * 0.15, band_h * 3.5)
    min_h = max(4.0, band_h * 0.18)
    max_h = band_h * 2.4
    min_area = max(16.0, (band_h * 0.18) ** 2)

    raw_candidates: list[tuple[float, float, float, int, int]] = []
    raw_red_bool = raw_red > 0

    for idx in range(1, n_labels):
        bw = float(stats[idx, cv2.CC_STAT_WIDTH])
        bh = float(stats[idx, cv2.CC_STAT_HEIGHT])
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h and area >= min_area):
            continue

        x_l = int(stats[idx, cv2.CC_STAT_LEFT])
        y_t = int(stats[idx, cv2.CC_STAT_TOP])
        w_i = int(stats[idx, cv2.CC_STAT_WIDTH])
        h_i = int(stats[idx, cv2.CC_STAT_HEIGHT])
        comp_mask = label_map[y_t : y_t + h_i, x_l : x_l + w_i] == idx
        raw_px = int(
            np.count_nonzero(
                raw_red_bool[y_t : y_t + h_i, x_l : x_l + w_i] & comp_mask
            )
        )
        if raw_px < max(10, int(round(area * 0.15))):
            continue

        cx = float(centroids[idx][0])
        cy = float(centroids[idx][1]) + float(roi_y0)
        raw_candidates.append((cx, cy, area, x_l, x_l + w_i))

    # 万一 1 つのラベルが近接する複数成分に分断された場合は統合する
    raw_candidates.sort(key=lambda item: item[0])
    merge_dx = min(band_h * 0.8, float(w) / 40.0)
    merged: list[tuple[float, float, float, int, int]] = []
    for cx, cy, area, xl, xr in raw_candidates:
        if merged and abs(cx - merged[-1][0]) <= merge_dx:
            px, py, pa, pxl, pxr = merged[-1]
            tot = pa + area
            merged[-1] = (
                (px * pa + cx * area) / tot,
                (py * pa + cy * area) / tot,
                tot,
                min(pxl, xl),
                max(pxr, xr),
            )
        else:
            merged.append((cx, cy, area, xl, xr))

    candidates = [(cx, cy, area) for cx, cy, area, _, _ in merged]
    red_boxes = [(xl, xr) for _, _, _, xl, xr in merged]
    return candidates, red_boxes, closed_red


def _estimate_label_spacing(
    candidates: Sequence[tuple[float, float, float]],
    width: int,
    c: float,
    d: float,
) -> dict[str, Any]:
    """赤ラベル候補列から 10cm 間隔 D と整合ラベル集合を推定する。

    帯中心線に沿った座標 ``s`` 上で全ペア差を 1〜8 の整数で割った候補間隔を評価し、
    最も良く整合する格子 ``s = s0 + k * D`` を最小二乗で再フィットして返す。
    """
    m_cnt = len(candidates)
    if m_cnt < 2:
        raise RuntimeError(
            f"巻尺の 10cm 赤ラベルを十分に検出できませんでした（検出候補数: {m_cnt}）。"
        )

    norm = math.hypot(1.0, c)
    cos_t = 1.0 / norm
    sin_t = c / norm
    s_vals = np.array(
        [cx * cos_t + (cy - d) * sin_t for cx, cy, _ in candidates],
        dtype=np.float64,
    )

    d_min = float(width) / 20.0
    d_max = float(width) / 2.0

    d_cands_raw: list[float] = []
    for i in range(m_cnt):
        for j in range(i + 1, m_cnt):
            diff = float(s_vals[j] - s_vals[i])
            if diff <= 0.0:
                continue
            for div in range(1, 9):
                dc = diff / float(div)
                if d_min <= dc <= d_max:
                    d_cands_raw.append(dc)

    if not d_cands_raw:
        raise RuntimeError(
            "赤ラベル候補の間隔が妥当な範囲（画像幅の 1/20〜1/2）に収まりませんでした。"
        )

    d_cands_raw.sort()
    d_cands: list[float] = [d_cands_raw[0]]
    for dc in d_cands_raw[1:]:
        if dc - d_cands[-1] >= 0.5:
            d_cands.append(dc)

    best_key: tuple[int, float, float, float] | None = None
    best_fit: dict[str, Any] | None = None

    for dc in d_cands:
        tol = max(6.0, min(18.0, dc * 0.06))
        for anchor_idx in range(m_cnt):
            s_anchor = float(s_vals[anchor_idx])
            by_k: dict[int, tuple[float, int]] = {}
            for idx in range(m_cnt):
                k_int = int(round((float(s_vals[idx]) - s_anchor) / dc))
                res = abs(float(s_vals[idx]) - (s_anchor + float(k_int) * dc))
                if res <= tol:
                    prev = by_k.get(k_int)
                    if prev is None or res < prev[0]:
                        by_k[k_int] = (res, idx)

            if len(by_k) < 2:
                continue

            sorted_ks = sorted(by_k.keys())
            k_min = sorted_ks[0]
            ks = np.array([k - k_min for k in sorted_ks], dtype=np.float64)
            idxs = [by_k[k][1] for k in sorted_ks]
            s_sel = s_vals[idxs]

            # 割り当てられた格子番号差の最大公約数が 2 以上なら分数周期とみなして除外する
            k_pos = [int(k) for k in ks if int(k) > 0]
            g = math.gcd(*k_pos) if k_pos else 1
            if g > 1 and dc * float(g) <= d_max * 1.02:
                continue

            # 最小二乗で s = s0 + k * D を再フィット
            k_mean = float(np.mean(ks))
            s_mean = float(np.mean(s_sel))
            dk = ks - k_mean
            denom = float(np.dot(dk, dk))
            if denom <= 1e-9:
                continue
            d_fit = float(np.dot(dk, s_sel - s_mean) / denom)
            s0_fit = s_mean - d_fit * k_mean

            if not (d_min <= d_fit <= d_max):
                continue

            residuals = np.abs(s_sel - (s0_fit + ks * d_fit))
            if float(np.max(residuals)) > tol * 1.25:
                continue

            n_inliers = int(len(idxs))
            k_span = int(ks[-1] - ks[0]) + 1
            n_missing = k_span - n_inliers
            mean_res = float(np.mean(residuals))

            # 3 個以上整合する解を 2 個整合より優先し、過度な空白格子を持つ細かすぎる周期を抑制する
            has_3plus = 1 if n_inliers >= 3 else 0
            score = float(n_inliers) - 0.45 * float(n_missing) - 0.20 * (mean_res / tol)
            cand_key = (has_3plus, score, -mean_res, d_fit)

            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_fit = {
                    "D": float(d_fit),
                    "s0": float(s0_fit),
                    "idxs": idxs,
                    "n_inliers": n_inliers,
                    "k_span": k_span,
                    "mean_res": mean_res,
                    "tol": tol,
                }

    if best_fit is None:
        raise RuntimeError(
            "赤ラベル候補から整合する等間隔パターンを推定できませんでした。"
        )

    return best_fit


def _refine_with_ticks(
    gray: np.ndarray,
    c: float,
    d: float,
    band_half_h: float,
    d_10cm: float,
    red_boxes: Sequence[tuple[int, int]],
) -> tuple[float | None, float]:
    """帯中心付近の輝度プロファイルから 1cm 目盛周期を探索して精密化候補を返す。

    探索範囲は ``d_10cm / 10`` の ±10% に限定し、ボルト列および赤ラベル列を除外した
    正規化自己相関のピークから周期を求める。整合しない場合は ``(None, best_corr)`` を返す。
    """
    h, w = gray.shape[:2]
    norm = math.hypot(1.0, c)
    t_est_s = d_10cm / 10.0
    t_est_x = t_est_s / norm
    if t_est_x < 6.0:
        return None, 0.0

    xs = np.arange(w, dtype=np.float64)
    y_center = c * xs + d
    half_rows = max(2, min(5, int(round(band_half_h * 0.20))))
    offsets = np.arange(-half_rows, half_rows + 1, dtype=np.float64)

    ys_sample = np.rint(y_center[None, :] + offsets[:, None]).astype(np.int32)
    in_bounds = (ys_sample >= 0) & (ys_sample < h)
    valid_col = np.all(in_bounds, axis=0)
    if int(np.count_nonzero(valid_col)) < max(80, int(round(t_est_x * 5.0))):
        return None, 0.0

    ys_clipped = np.clip(ys_sample, 0, h - 1)
    profiles = gray[ys_clipped, np.arange(w)[None, :]].astype(np.float64)

    # 帯中心の中央値プロファイルから幅の広い暗部（ボルト）のみを除外し、細い 1cm 目盛は残す
    col_med = np.median(profiles, axis=0)
    white_level = float(np.percentile(col_med[valid_col], 75))
    if white_level < 100.0:
        return None, 0.0

    is_dark = (col_med < white_level * 0.65).astype(np.int8)
    padded = np.zeros(w + 2, dtype=np.int8)
    padded[1:-1] = is_dark
    diff = np.diff(padded)
    dark_starts = np.flatnonzero(diff == 1)
    dark_ends = np.flatnonzero(diff == -1)

    min_bolt_w = max(5, int(round(t_est_x * 0.25)))
    for s_idx, e_idx in zip(dark_starts, dark_ends):
        if int(e_idx - s_idx) >= min_bolt_w:
            valid_col[max(0, int(s_idx) - 2) : min(w, int(e_idx) + 2)] = False

    # 赤ラベル列は白抜き数字の模様を含むため除外する
    for xl, xr in red_boxes:
        valid_col[max(0, int(xl) - 2) : min(w, int(xr) + 2)] = False

    if int(np.count_nonzero(valid_col)) < max(80, int(round(t_est_x * 5.0))):
        return None, 0.0

    # 無効列を白地輝度で埋めてから平滑化し、ボルト端の滲みを防ぐ
    filled = np.where(valid_col[None, :], profiles, white_level)
    sigma = max(0.8, min(1.5, t_est_x * 0.04))
    k_g = max(3, int(round(sigma * 6.0)) | 1)
    smoothed = cv2.GaussianBlur(filled, (k_g, 1), sigmaX=sigma, sigmaY=0.0)

    k_bg = max(11, int(round(t_est_x * 1.5)) | 1)
    local_bg = cv2.blur(smoothed, (k_bg, 1))
    sig = (local_bg - smoothed) * valid_col.astype(np.float64)[None, :]

    t_min = t_est_x * 0.90
    t_max = t_est_x * 1.10
    lags = np.arange(t_min, t_max + 1e-9, 0.05)
    if lags.size < 3:
        return None, 0.0

    min_valid_pairs = max(40, int(round(t_est_x * 3.0)))
    corrs = np.full(lags.size, -1.0, dtype=np.float64)

    for idx_l, lag in enumerate(lags):
        lag_f = float(lag)
        lag_i = int(math.floor(lag_f))
        frac = lag_f - float(lag_i)
        n_ov = w - lag_i - 1
        if n_ov < min_valid_pairs:
            continue

        pair_valid = (
            valid_col[:n_ov]
            & valid_col[lag_i : lag_i + n_ov]
            & valid_col[lag_i + 1 : lag_i + 1 + n_ov]
        )
        if int(np.count_nonzero(pair_valid)) < min_valid_pairs:
            continue

        s1 = sig[:, :n_ov][:, pair_valid]
        s2 = (
            (1.0 - frac) * sig[:, lag_i : lag_i + n_ov][:, pair_valid]
            + frac * sig[:, lag_i + 1 : lag_i + 1 + n_ov][:, pair_valid]
        )
        denom = math.sqrt(float(np.sum(s1 * s1)) * float(np.sum(s2 * s2)))
        if denom > 1e-12:
            corrs[idx_l] = float(np.sum(s1 * s2)) / denom

    best_idx = int(np.argmax(corrs))
    best_corr = float(corrs[best_idx])
    # 相関が十分に高く、かつ探索範囲の端に張り付いていない局所ピークのみ採用する
    if best_corr < 0.25 or best_idx == 0 or best_idx == lags.size - 1:
        return None, max(0.0, best_corr)

    t_tick_s = float(lags[best_idx]) * norm
    if abs(t_tick_s - t_est_s) / t_est_s > 0.05:
        return None, best_corr

    return float(t_tick_s), best_corr


def auto_tape_scale(
    img: np.ndarray,
    *,
    debug: bool = False,
) -> dict[str, Any]:
    """寸法基準画像から巻尺の縮尺 [px/cm] と計測ライン y 座標を自動読み取りする。

    白い巻尺の帯を検出して中心線 ``y = c * x + d`` を当てはめ、帯内部の 10cm ごとの
    赤ラベル間隔から縮尺を求める。帯中心付近の 1cm 目盛周期が整合する場合は平均をとって
    精密化する。

    Args:
        img: 寸法基準の BGR 画像（shape=(H, W, 3), dtype=uint8）。
        debug: True のとき中間解析情報を ``"debug"`` キーに含めて返す。

    Returns:
        以下のキーを持つ辞書:
        - ``px_per_cm``: 推定された縮尺 [px/cm]
        - ``measure_row_y``: 帯中心線の画像中央 x における y 座標 [px]
        - ``tape_line``: 帯中心線 ``y = c * x + d`` の係数 ``[c, d]``
        - ``marks``: 格子に整合した赤ラベル中心 ``[[x, y], ...]`` のリスト
        - ``n_marks``: 整合した赤ラベル数
        - ``confidence``: 検出の信頼度（0.0〜1.0）
        - ``method``: ``"red_labels"`` または ``"red_labels+ticks"``

    Raises:
        ValueError: 入力画像が BGR 配列でない、または空の場合。
        RuntimeError: 巻尺の帯または赤ラベル間隔を検出できなかった場合。
    """
    if img is None or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError("入力画像は空でない BGR 画像（shape=(H, W, 3)）である必要があります。")

    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # a. 巻尺の帯を検出し中心線を当てはめる
    c, d, band_half_h, n_band_inliers, band_mask = _detect_tape_band(hsv)
    measure_row_y = float(c * (0.5 * float(w)) + d)

    # b. 帯内部の赤ラベル候補を検出する
    candidates, red_boxes, red_mask_roi = _detect_red_labels(
        img, hsv, c, d, band_half_h
    )

    # c. 赤ラベル候補から 10cm 間隔を推定する
    fit = _estimate_label_spacing(candidates, w, c, d)
    d_10cm = float(fit["D"])
    idxs: list[int] = fit["idxs"]
    marks = sorted(
        [[float(candidates[i][0]), float(candidates[i][1])] for i in idxs],
        key=lambda pt: pt[0],
    )
    n_marks = len(marks)
    k_span = int(fit["k_span"])
    mean_res = float(fit["mean_res"])
    tol = float(fit["tol"])

    # d. 1cm 目盛周期による精密化（整合する場合のみ平均をとる）
    tick_period, tick_corr = _refine_with_ticks(
        gray, c, d, band_half_h, d_10cm, red_boxes
    )
    px_per_cm_labels = d_10cm / 10.0
    if tick_period is not None:
        px_per_cm = 0.5 * (px_per_cm_labels + tick_period)
        method = "red_labels+ticks"
    else:
        px_per_cm = px_per_cm_labels
        method = "red_labels"

    # 信頼度（0..1）の算出: 整合ラベル数（2 個時は低め）、残差、格子占有率を総合評価
    if n_marks >= 4:
        s_n = 1.0
    elif n_marks == 3:
        s_n = 0.85
    else:
        s_n = 0.45

    if n_marks >= 3:
        s_res = max(0.0, 1.0 - mean_res / max(tol, 1e-6))
    else:
        s_res = 0.70

    s_fill = float(n_marks) / float(max(1, k_span))
    confidence = s_n * (0.55 + 0.30 * s_res + 0.15 * s_fill)
    if method == "red_labels+ticks":
        confidence += 0.05
    confidence = float(np.clip(confidence, 0.0, 1.0))

    result: dict[str, Any] = {
        "px_per_cm": float(px_per_cm),
        "measure_row_y": measure_row_y,
        "tape_line": [float(c), float(d)],
        "marks": marks,
        "n_marks": int(n_marks),
        "confidence": confidence,
        "method": method,
    }
    if debug:
        result["debug"] = {
            "band_half_h": float(band_half_h),
            "n_band_inliers": int(n_band_inliers),
            "n_candidates": len(candidates),
            "all_candidates": [[float(cx), float(cy)] for cx, cy, _ in candidates],
            "px_per_cm_labels": float(px_per_cm_labels),
            "tick_period": tick_period,
            "tick_corr": float(tick_corr),
            "mean_residual_px": float(mean_res),
            "band_mask": band_mask,
            "red_mask_roi": red_mask_roi,
        }
    return result


def scale_point(
    pt: Sequence[float],
    src_size: Sequence[int | float],
    dst_size: Sequence[int | float],
) -> tuple[float, float]:
    """画像座標を解像度比率で別解像度の座標系へ変換する。

    Args:
        pt: 変換前の座標 ``(x, y)``。
        src_size: 変換元の画像サイズ ``(width, height)``。
        dst_size: 変換先の画像サイズ ``(width, height)``。

    Returns:
        変換後の座標 ``(x_dst, y_dst)``。

    Raises:
        ValueError: 画像サイズの幅または高さが 0 以下の場合。
    """
    src_w, src_h = float(src_size[0]), float(src_size[1])
    dst_w, dst_h = float(dst_size[0]), float(dst_size[1])
    if src_w <= 0.0 or src_h <= 0.0 or dst_w <= 0.0 or dst_h <= 0.0:
        raise ValueError(
            f"画像サイズは正の値である必要があります: src={src_size}, dst={dst_size}"
        )

    x = float(pt[0]) * (dst_w / src_w)
    y = float(pt[1]) * (dst_h / src_h)
    return float(x), float(y)


def _extract_body_midpoints_from_frame(
    frame_bgr: np.ndarray,
    *,
    y_start_ratio: float,
    x_min_ratio: float,
    x_max_ratio: float,
    max_v: int,
    max_s: int,
    row_step: int,
    min_run_width_ratio: float,
    max_run_width_ratio: float,
    close_width_px: int,
) -> tuple[list[float], list[float]]:
    """1 枚の BGR 画像から黒い車体領域の各行中点 (y, x) を抽出する。

    横方向のクロージングで車体内部の細い明るい隙間（紐など）を埋めたうえで、
    各行で画像中央 x を含む、または中央に最も近い黒ランを特定する。
    そのラン幅が画像幅の ``min_run_width_ratio``〜``max_run_width_ratio`` 倍の
    範囲にある行のみを有効行として中点を返す。
    """
    h, w = frame_bgr.shape[:2]
    y_start = max(0, min(h - 1, int(round(h * y_start_ratio))))
    x_min = max(0, min(w - 1, int(round(w * x_min_ratio))))
    x_max = max(x_min + 1, min(w, int(round(w * x_max_ratio))))

    roi_bgr = frame_bgr[y_start:h, x_min:x_max]
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # 車体は低明度かつ低彩度。
    mask = ((v_ch <= max_v) & (s_ch <= max_s)).astype(np.uint8) * 255

    # 小さな孤立ノイズを除去したあと、横方向の close で紐などの細い明るい隙間を埋める
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)

    k_w = max(1, int(close_width_px))
    if k_w % 2 == 0:
        k_w += 1
    if k_w > 1:
        kernel_close_h = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close_h)

    roi_h, roi_w = mask.shape
    center_x_roi = 0.5 * float(w) - float(x_min)
    min_run_w = float(w) * float(min_run_width_ratio)
    max_run_w = float(w) * float(max_run_width_ratio)
    step = max(1, int(row_step))

    ys_out: list[float] = []
    xs_out: list[float] = []

    padded = np.empty(roi_w + 2, dtype=np.int8)
    padded[0] = 0
    padded[-1] = 0

    for ry in range(0, roi_h, step):
        row = mask[ry] > 0
        if not np.any(row):
            continue

        padded[1:-1] = row
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)

        chosen_run: tuple[int, int] | None = None
        best_dist = float("inf")
        best_width = -1

        for s_idx, e_idx in zip(starts, ends):
            s = int(s_idx)
            e = int(e_idx)
            run_w = e - s

            # 画面中央 x を含むランがあれば距離 0 として最優先する
            if s <= center_x_roi <= e - 1:
                dist = 0.0
            else:
                dist = min(abs(s - center_x_roi), abs((e - 1) - center_x_roi))

            if dist < best_dist or (dist == best_dist and run_w > best_width):
                best_dist = dist
                best_width = run_w
                chosen_run = (s, e)

        if chosen_run is not None:
            s, e = chosen_run
            run_w = float(e - s)
            if min_run_w <= run_w <= max_run_w:
                mid_x = float(x_min) + 0.5 * (float(s) + float(e - 1))
                ys_out.append(float(y_start + ry))
                xs_out.append(mid_x)

    return ys_out, xs_out


def _fit_least_squares(ys: np.ndarray, xs: np.ndarray) -> tuple[float, float] | None:
    """最小二乗法で直線 ``x = a * y + b`` の係数 (a, b) を求める。"""
    if ys.size < 2:
        return None
    y_mean = float(np.mean(ys))
    x_mean = float(np.mean(xs))
    dy = ys - y_mean
    denom = float(np.dot(dy, dy))
    if denom <= 1e-9:
        return None
    a = float(np.dot(dy, xs - x_mean) / denom)
    b = x_mean - a * y_mean
    return a, b


def _robust_fit_line(
    ys: np.ndarray,
    xs: np.ndarray,
    *,
    thresh_px: float = 12.0,
    iters: int = 300,
    seed: int = 0,
) -> tuple[float, float, int]:
    """RANSAC とインライア最小二乗再フィットにより直線 ``x = a * y + b`` を推定する。

    Returns:
        ``(a, b, n_inliers)`` のタプル。

    Raises:
        RuntimeError: 点数や y 方向スパンが不足し直線を当てはめられない場合。
    """
    n_pts = ys.size
    if n_pts < 2 or np.unique(ys).size < 2:
        raise RuntimeError(
            "車体中心線を推定するための十分なサンプル点が得られませんでした。"
        )

    rng = np.random.default_rng(seed)
    y_span = float(np.max(ys) - np.min(ys))
    # 近接する 2 行の量子化誤差で極端な傾きが出るのを避けるため最小 y 間隔を設ける
    min_dy = min(10.0, y_span * 0.25) if y_span > 1e-6 else 0.0

    best_count = 0
    best_mean_res = float("inf")
    best_params: tuple[float, float] | None = None

    for _ in range(max(1, iters)):
        i1 = int(rng.integers(0, n_pts))
        i2 = int(rng.integers(0, n_pts))
        if i1 == i2:
            continue
        dy = float(ys[i2] - ys[i1])
        if abs(dy) <= max(min_dy, 1e-6):
            continue

        a_cand = float((xs[i2] - xs[i1]) / dy)
        b_cand = float(xs[i1] - a_cand * ys[i1])

        residuals = np.abs(xs - (a_cand * ys + b_cand))
        inliers = residuals <= thresh_px
        cnt = int(np.count_nonzero(inliers))
        if cnt < 2:
            continue
        mean_res = float(np.mean(residuals[inliers]))

        if cnt > best_count or (cnt == best_count and mean_res < best_mean_res):
            best_count = cnt
            best_mean_res = mean_res
            best_params = (a_cand, b_cand)

    if best_params is None:
        # RANSAC 候補が成立しなかった場合は各行中央値への最小二乗へフォールバックする
        unique_ys = np.unique(ys)
        med_xs = np.array([float(np.median(xs[ys == u])) for u in unique_ys], dtype=np.float64)
        fallback = _fit_least_squares(unique_ys, med_xs)
        if fallback is None:
            raise RuntimeError("車体中心線の直線当てはめに失敗しました。")
        a, b = fallback
        residuals = np.abs(xs - (a * ys + b))
        return a, b, int(np.count_nonzero(residuals <= thresh_px))

    # インライアに対して最小二乗で 2 段階再フィットを行う
    a, b = best_params
    for _ in range(2):
        residuals = np.abs(xs - (a * ys + b))
        inliers = residuals <= thresh_px
        if int(np.count_nonzero(inliers)) < 2:
            break
        fitted = _fit_least_squares(ys[inliers], xs[inliers])
        if fitted is None:
            break
        a, b = fitted

    final_residuals = np.abs(xs - (a * ys + b))
    n_inliers = int(np.count_nonzero(final_residuals <= thresh_px))
    return float(a), float(b), n_inliers


def _fit_centerline_from_midpoints(
    ys_arr: np.ndarray,
    xs_arr: np.ndarray,
    *,
    frame_height: int,
    measure_row_y: float,
    allow_tilt: bool,
    ransac_thresh_px: float,
    ransac_iters: int,
    source: str,
    frame_medians: Sequence[float] | None = None,
    min_tilt_y_span_ratio: float = 0.30,
) -> dict[str, Any]:
    """収集した中点群 (y, x) から車体中心線辞書を構築する共通処理。"""
    use_tilt = False
    if allow_tilt and ys_arr.size >= 2 and np.unique(ys_arr).size >= 2:
        y_span = float(np.max(ys_arr) - np.min(ys_arr))
        if y_span >= float(frame_height) * float(min_tilt_y_span_ratio):
            use_tilt = True

    if use_tilt:
        a, b, _ = _robust_fit_line(
            ys_arr,
            xs_arr,
            thresh_px=ransac_thresh_px,
            iters=ransac_iters,
            seed=0,
        )
    else:
        a = 0.0
        b = float(np.median(xs_arr))

    y_bottom = float(frame_height - 1)
    x_bottom = float(a * y_bottom + b)
    ref_x = float(a * measure_row_y + b)

    if frame_medians is not None and len(frame_medians) >= 2:
        med_arr = np.asarray(frame_medians, dtype=np.float64)
        overall_med = float(np.median(med_arr))
        spread_px = float(np.median(np.abs(med_arr - overall_med)))
    else:
        residuals = np.abs(xs_arr - (a * ys_arr + b))
        spread_px = float(np.median(residuals)) if residuals.size > 0 else 0.0

    return {
        "a": float(a),
        "b": float(b),
        "ref_x": ref_x,
        "points": [[x_bottom, y_bottom], [ref_x, float(measure_row_y)]],
        "n_points": int(ys_arr.size),
        "spread_px": spread_px,
        "source": source,
    }


def estimate_body_centerline_from_image(
    img: np.ndarray,
    cfg: dict[str, Any],
    *,
    allow_tilt: bool = False,
    y_start_ratio: float = 0.35,
    x_min_ratio: float = 0.0,
    x_max_ratio: float = 1.0,
    max_v: int = 70,
    max_s: int = 120,
    row_step: int = 2,
    min_run_width_ratio: float = 0.15,
    max_run_width_ratio: float = 0.55,
    close_width_px: int = 25,
    ransac_thresh_px: float = 12.0,
    ransac_iters: int = 300,
) -> dict[str, Any]:
    """寸法基準画像（動画解像度にリサイズ済み）から車体中心線 ``x = a * y + b`` を推定する。

    既定では縦の直線（``a = 0``）を仮定し、有効行の中点の中央値を ``ref_x`` とする。
    ``allow_tilt=True`` の場合のみ RANSAC で傾きを当てはめるが、有効行の y 範囲が
    画像高さの 30% 未満の場合は過学習・外挿誤差を防ぐため傾きを 0 とする。

    Args:
        img: 走行動画の解像度（``calibration.image_size``）にリサイズ済みの BGR 画像。
        cfg: 設定辞書（``calibration.measure_row_y`` を参照）。
        allow_tilt: True のとき傾き付き直線の当てはめを許可する（既定: False）。
        y_start_ratio: 探索開始 y 位置の画像高さに対する比率。
        x_min_ratio: 探索左端 x 位置の画像幅に対する比率。
        x_max_ratio: 探索右端 x 位置の画像幅に対する比率。
        max_v: 黒画素とみなす HSV 明度 V の上限。
        max_s: 黒画素とみなす HSV 彩度 S の上限。
        row_step: 走査する行の間隔 [px]。
        min_run_width_ratio: 有効行とみなす黒ラン幅の最小比率（画像幅比）。
        max_run_width_ratio: 有効行とみなす黒ラン幅の最大比率（画像幅比）。
        close_width_px: 細い明るい隙間を埋める横方向クロージングの幅 [px]。
        ransac_thresh_px: ``allow_tilt=True`` 時の RANSAC インライア判定しきい値 [px]。
        ransac_iters: ``allow_tilt=True`` 時の RANSAC 反復回数。

    Returns:
        以下のキーを持つ辞書:
        - ``a``: 直線 ``x = a * y + b`` の傾き（既定の縦線時は 0.0）
        - ``b``: 直線 ``x = a * y + b`` の切片 [px]
        - ``ref_x``: 計測ライン ``y = measure_row_y`` 上の基準 x 座標 [px]
        - ``points``: ``[[x_bottom, H - 1], [ref_x, measure_row_y]]`` 形式の 2 点
        - ``n_points``: 有効行から収集した中点サンプル数
        - ``spread_px``: 各行中点の中心線からの残差 MAD（中央絶対偏差）[px]
        - ``source``: 推定元を表す文字列（``"image"``）

    Raises:
        ValueError: 入力画像が BGR 配列でない、または空の場合。
        RuntimeError: 画像から車体（黒い領域）を検出できなかった場合。
    """
    if img is None or img.ndim != 3 or img.shape[0] == 0 or img.shape[1] == 0:
        raise ValueError("入力画像は空でない BGR 画像（shape=(H, W, 3)）である必要があります。")

    measure_row_y = float(cfg.get("calibration", {}).get("measure_row_y", 183))
    frame_height = int(img.shape[0])

    ys_f, xs_f = _extract_body_midpoints_from_frame(
        img,
        y_start_ratio=y_start_ratio,
        x_min_ratio=x_min_ratio,
        x_max_ratio=x_max_ratio,
        max_v=max_v,
        max_s=max_s,
        row_step=row_step,
        min_run_width_ratio=min_run_width_ratio,
        max_run_width_ratio=max_run_width_ratio,
        close_width_px=close_width_px,
    )
    if not ys_f:
        raise RuntimeError(
            "寸法基準画像から車体（黒い領域）を検出できませんでした。"
        )

    ys_arr = np.asarray(ys_f, dtype=np.float64)
    xs_arr = np.asarray(xs_f, dtype=np.float64)
    return _fit_centerline_from_midpoints(
        ys_arr,
        xs_arr,
        frame_height=frame_height,
        measure_row_y=measure_row_y,
        allow_tilt=allow_tilt,
        ransac_thresh_px=ransac_thresh_px,
        ransac_iters=ransac_iters,
        source="image",
    )


def estimate_body_centerline(
    video_path: str | os.PathLike[str],
    cfg: dict[str, Any],
    n_samples: int = 40,
    *,
    allow_tilt: bool = False,
    y_start_ratio: float = 0.35,
    x_min_ratio: float = 0.0,
    x_max_ratio: float = 1.0,
    max_v: int = 70,
    max_s: int = 120,
    row_step: int = 2,
    min_run_width_ratio: float = 0.15,
    max_run_width_ratio: float = 0.55,
    close_width_px: int = 25,
    ransac_thresh_px: float = 12.0,
    ransac_iters: int = 300,
) -> dict[str, Any]:
    """走行動画から黒い車体領域を抽出し、中心線 ``x = a * y + b`` を推定する。

    動画全体から等間隔に ``n_samples`` フレームをサンプリングし、各フレームで
    黒画素（HSV で ``V <= max_v`` かつ ``S <= max_s``）を抽出する。
    横方向クロージングと黒ラン幅フィルタにより有効行の中点を集め、既定では縦線
    （``a = 0``、中央値）として推定する。``allow_tilt=True`` かつ有効行の y 範囲が
    画像高さの 30% 以上ある場合のみ RANSAC で傾きを当てはめる。

    Args:
        video_path: 走行動画ファイルのパス。
        cfg: 設定辞書（``calibration.measure_row_y`` を参照）。
        n_samples: 動画全体から等間隔にサンプリングするフレーム数。
        allow_tilt: True のとき傾き付き直線の当てはめを許可する（既定: False）。
        y_start_ratio: 探索開始 y 位置の画面高さに対する比率。
        x_min_ratio: 探索左端 x 位置の画面幅に対する比率。
        x_max_ratio: 探索右端 x 位置の画面幅に対する比率。
        max_v: 黒画素とみなす HSV 明度 V の上限。
        max_s: 黒画素とみなす HSV 彩度 S の上限。
        row_step: 走査する行の間隔 [px]。
        min_run_width_ratio: 有効行とみなす黒ラン幅の最小比率（画像幅比）。
        max_run_width_ratio: 有効行とみなす黒ラン幅の最大比率（画像幅比）。
        close_width_px: 細い明るい隙間を埋める横方向クロージングの幅 [px]。
        ransac_thresh_px: ``allow_tilt=True`` 時の RANSAC インライア判定しきい値 [px]。
        ransac_iters: ``allow_tilt=True`` 時の RANSAC 反復回数。

    Returns:
        以下のキーを持つ辞書:
        - ``a``: 直線 ``x = a * y + b`` の傾き（既定の縦線時は 0.0）
        - ``b``: 直線 ``x = a * y + b`` の切片 [px]
        - ``ref_x``: 計測ライン ``y = measure_row_y`` 上の基準 x 座標 [px]
        - ``points``: ``[[x_bottom, H - 1], [ref_x, measure_row_y]]`` 形式の 2 点
        - ``n_points``: 全フレームから収集した中点サンプル総数
        - ``spread_px``: 各フレーム中点の中央値に対する MAD（中央絶対偏差）[px]
        - ``source``: 推定元を表す文字列（``"video"``）

    Raises:
        FileNotFoundError: 動画ファイルが見つからない場合。
        RuntimeError: 動画読み込みや車体中心線推定に失敗した場合。
    """
    measure_row_y = float(cfg.get("calibration", {}).get("measure_row_y", 183))
    cap = open_video(video_path)

    all_ys: list[float] = []
    all_xs: list[float] = []
    frame_medians: list[float] = []
    frame_height: int | None = None

    try:
        info = video_info(cap)
        frame_count = int(info["frame_count"])
        sample_count = max(1, int(n_samples))

        frames_to_process: list[np.ndarray] = []
        if frame_count > 0:
            n = min(sample_count, frame_count)
            indices = sorted(
                set(np.linspace(0, frame_count - 1, n, dtype=int).tolist())
            )
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if ret and frame is not None:
                    frames_to_process.append(frame)

        # シークや総フレーム数取得に失敗するコンテナ向けの順次読み込みフォールバック
        if not frames_to_process:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            read_frames: list[np.ndarray] = []
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                read_frames.append(frame)
            if read_frames:
                n = min(sample_count, len(read_frames))
                pick = sorted(
                    set(np.linspace(0, len(read_frames) - 1, n, dtype=int).tolist())
                )
                frames_to_process = [read_frames[i] for i in pick]
    finally:
        cap.release()

    if not frames_to_process:
        raise RuntimeError(f"動画からフレームを読み込めませんでした: {video_path}")

    for frame in frames_to_process:
        if frame_height is None:
            frame_height = int(frame.shape[0])

        ys_f, xs_f = _extract_body_midpoints_from_frame(
            frame,
            y_start_ratio=y_start_ratio,
            x_min_ratio=x_min_ratio,
            x_max_ratio=x_max_ratio,
            max_v=max_v,
            max_s=max_s,
            row_step=row_step,
            min_run_width_ratio=min_run_width_ratio,
            max_run_width_ratio=max_run_width_ratio,
            close_width_px=close_width_px,
        )
        if ys_f:
            all_ys.extend(ys_f)
            all_xs.extend(xs_f)
            frame_medians.append(float(np.median(xs_f)))

    if not all_ys or frame_height is None:
        raise RuntimeError(
            "動画の画面下部から車体（黒い領域）を検出できませんでした。"
        )

    ys_arr = np.asarray(all_ys, dtype=np.float64)
    xs_arr = np.asarray(all_xs, dtype=np.float64)
    return _fit_centerline_from_midpoints(
        ys_arr,
        xs_arr,
        frame_height=frame_height,
        measure_row_y=measure_row_y,
        allow_tilt=allow_tilt,
        ransac_thresh_px=ransac_thresh_px,
        ransac_iters=ransac_iters,
        source="video",
        frame_medians=frame_medians,
    )


def _draw_info_box(
    canvas: np.ndarray,
    lines: Sequence[str],
    *,
    origin: tuple[int, int] = (10, 10),
    font_scale: float = 0.65,
    thickness: int = 2,
    text_color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """画像上に半透明の黒背景付きテキストボックス（英語・ASCII 用）を描画する。"""
    if not lines:
        return

    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_step = int(round(28 * (font_scale / 0.65)))
    pad_x = 12
    pad_y = 10

    max_text_w = 0
    for text in lines:
        (tw, _), _ = cv2.getTextSize(text, font, font_scale, thickness)
        max_text_w = max(max_text_w, tw)

    x0, y0 = origin
    x1 = min(w - 1, x0 + max_text_w + pad_x * 2)
    y1 = min(h - 1, y0 + pad_y * 2 + line_step * len(lines))

    bg = canvas.copy()
    cv2.rectangle(bg, (x0, y0), (x1, y1), (0, 0, 0), thickness=-1)
    cv2.addWeighted(bg, 0.55, canvas, 0.45, 0.0, dst=canvas)

    for i, text in enumerate(lines):
        ty = y0 + pad_y + int(round(line_step * (i + 0.75)))
        cv2.putText(
            canvas,
            text,
            (x0 + pad_x, ty),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )


def draw_tape_preview(
    img: np.ndarray,
    p1: Sequence[float],
    p2: Sequence[float],
    cm1: float,
    cm2: float,
    px_per_cm: float,
) -> np.ndarray:
    """巻尺キャリブレーション結果を重ね描画した確認用画像を生成する。

    Args:
        img: 入力 BGR 画像。
        p1: 1 点目の座標 ``(x1, y1)`` [px]。
        p2: 2 点目の座標 ``(x2, y2)`` [px]。
        cm1: 1 点目の目盛値 [cm]。
        cm2: 2 点目の目盛値 [cm]。
        px_per_cm: 算出された縮尺 [px/cm]。

    Returns:
        結果を描画した新しい BGR 画像。
    """
    canvas = img.copy()
    h, w = canvas.shape[:2]

    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    measure_row_y = 0.5 * (y1 + y2)
    measure_y_i = int(round(measure_row_y))

    # 計測ライン（黄色）
    if 0 <= measure_y_i < h:
        cv2.line(canvas, (0, measure_y_i), (w - 1, measure_y_i), (0, 255, 255), 2)

    pt1_i = (int(round(x1)), int(round(y1)))
    pt2_i = (int(round(x2)), int(round(y2)))

    # 2 点を結ぶ線分（緑）
    cv2.line(canvas, pt1_i, pt2_i, (0, 220, 0), 3, cv2.LINE_AA)

    # クリック点マーカーと目盛ラベル
    font = cv2.FONT_HERSHEY_SIMPLEX
    for pt_i, cm_val, color, tag in (
        (pt1_i, cm1, (0, 255, 0), "P1"),
        (pt2_i, cm2, (0, 0, 255), "P2"),
    ):
        cv2.circle(canvas, pt_i, 8, color, -1)
        cv2.circle(canvas, pt_i, 11, (255, 255, 255), 2)
        label = f"{tag}: {cm_val:g} cm"
        lx = max(10, min(w - 160, pt_i[0] - 40))
        ly = max(30, pt_i[1] - 18)
        cv2.putText(canvas, label, (lx, ly), font, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, label, (lx, ly), font, 0.65, color, 2, cv2.LINE_AA)

    lines = [
        f"Tape: {cm1:g} cm - {cm2:g} cm (diff={abs(cm2 - cm1):g} cm)",
        f"Scale: {px_per_cm:.3f} px/cm   measure_row_y: {measure_row_y:.1f} px",
        f"P1=({x1:.1f}, {y1:.1f})   P2=({x2:.1f}, {y2:.1f})",
    ]
    _draw_info_box(canvas, lines)
    return canvas


def draw_auto_tape_preview(
    img: np.ndarray,
    result: dict[str, Any],
) -> np.ndarray:
    """巻尺自動読み取り結果を重ね描画した確認用画像を生成する。

    帯の中心線、検出した赤ラベル中心の印、10cm ごとの格子線、および縮尺・信頼度などの
    情報（英語表記）を描画した新しい BGR 画像を返す。

    Args:
        img: 入力 BGR 画像。
        result: :func:`auto_tape_scale` の戻り値相当の辞書。

    Returns:
        結果を描画した新しい BGR 画像。
    """
    canvas = img.copy()
    h, w = canvas.shape[:2]

    px_per_cm = float(result["px_per_cm"])
    measure_row_y = float(result["measure_row_y"])
    tape_line = result.get("tape_line", [0.0, measure_row_y])
    c = float(tape_line[0])
    d = float(tape_line[1])
    marks = result.get("marks", [])
    n_marks = int(result.get("n_marks", len(marks)))
    confidence = float(result.get("confidence", 0.0))
    method = str(result.get("method", "red_labels"))

    # 水平の計測ライン（細い黄色）
    measure_y_i = int(round(measure_row_y))
    if 0 <= measure_y_i < h:
        cv2.line(canvas, (0, measure_y_i), (w - 1, measure_y_i), (0, 220, 220), 1)

    # 帯の中心線 y = c * x + d（シアン）
    pt_left = (0, int(round(d)))
    pt_right = (w - 1, int(round(c * float(w - 1) + d)))
    cv2.line(canvas, pt_left, pt_right, (255, 255, 0), 2, cv2.LINE_AA)

    # 10cm ごとの格子線（オレンジ）
    d_10cm = px_per_cm * 10.0
    if d_10cm > 1.0:
        norm = math.hypot(1.0, c)
        cos_t = 1.0 / norm
        sin_t = c / norm

        if marks:
            s_marks = np.array(
                [float(mx) * cos_t + (float(my) - d) * sin_t for mx, my in marks],
                dtype=np.float64,
            )
            angles = 2.0 * math.pi * (s_marks / d_10cm)
            phase = math.atan2(
                float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles)))
            )
            s0 = (phase / (2.0 * math.pi)) * d_10cm
            if s0 < 0.0:
                s0 += d_10cm
        else:
            s0 = 0.0

        tick_half = max(24.0, float(h) * 0.045)
        nx = -sin_t
        ny = cos_t
        max_s = float(w - 1) * norm
        s_cur = s0
        while s_cur <= max_s:
            gx = s_cur * cos_t
            gy = d + s_cur * sin_t
            if 0.0 <= gx <= float(w - 1):
                p_top = (
                    int(round(gx - tick_half * nx)),
                    int(round(gy - tick_half * ny)),
                )
                p_bot = (
                    int(round(gx + tick_half * nx)),
                    int(round(gy + tick_half * ny)),
                )
                cv2.line(canvas, p_top, p_bot, (0, 165, 255), 2, cv2.LINE_AA)
            s_cur += d_10cm

    # 整合した赤ラベル中心のマーカー（緑＋白枠）
    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, pt in enumerate(marks):
        mx_i = int(round(float(pt[0])))
        my_i = int(round(float(pt[1])))
        cv2.circle(canvas, (mx_i, my_i), 7, (0, 255, 0), -1)
        cv2.circle(canvas, (mx_i, my_i), 10, (255, 255, 255), 2)
        tag = f"M{idx + 1}"
        tx = max(6, min(w - 60, mx_i - 14))
        ty = max(24, my_i - 16)
        cv2.putText(canvas, tag, (tx, ty), font, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, tag, (tx, ty), font, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

    lines = [
        f"Auto Tape Scale: {px_per_cm:.3f} px/cm   measure_row_y: {measure_row_y:.1f} px",
        f"method: {method}   n_marks: {n_marks}   confidence: {confidence:.2f}",
        f"tape_line: y = {c:+.5f}*x + {d:.1f}",
    ]
    _draw_info_box(canvas, lines)
    return canvas


def draw_body_preview(
    frame: np.ndarray,
    cfg: dict[str, Any],
    est: dict[str, Any],
) -> np.ndarray:
    """車体中心線の推定結果を重ね描画した確認用画像を生成する。

    Args:
        frame: 寸法基準画像または走行動画の BGR フレーム画像。
        cfg: 設定辞書（``calibration.measure_row_y`` を参照）。
        est: :func:`estimate_body_centerline_from_image` または
            :func:`estimate_body_centerline` の戻り値相当の辞書。

    Returns:
        結果を描画した新しい BGR 画像。
    """
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    measure_row_y = float(cfg.get("calibration", {}).get("measure_row_y", 183))
    measure_y_i = int(round(measure_row_y))

    # 車体探索開始 y の目安ラインを控えめに描画
    roi_y = int(round(h * 0.35))
    cv2.line(canvas, (0, roi_y), (w - 1, roi_y), (160, 160, 160), 1)

    # 計測ライン（黄色）
    if 0 <= measure_y_i < h:
        cv2.line(canvas, (0, measure_y_i), (w - 1, measure_y_i), (0, 255, 255), 2)

    ref_x = float(est["ref_x"])
    ref_x_i = int(round(ref_x))

    # 基準 x の垂直ガイド線（シアン）
    if 0 <= ref_x_i < w:
        cv2.line(canvas, (ref_x_i, 0), (ref_x_i, h - 1), (255, 255, 0), 2)

    # 中心線の直線（画面全高へ延長: マゼンタ、端点間: 赤）
    if "a" in est and "b" in est:
        a = float(est["a"])
        b = float(est["b"])
        x_top_full = int(round(a * 0.0 + b))
        x_bot_full = int(round(a * float(h - 1) + b))
        cv2.line(canvas, (x_top_full, 0), (x_bot_full, h - 1), (255, 0, 255), 2, cv2.LINE_AA)

    points = est.get("points")
    if points and len(points) >= 2:
        p_bot = (int(round(float(points[0][0]))), int(round(float(points[0][1]))))
        p_top = (int(round(float(points[1][0]))), int(round(float(points[1][1]))))
        cv2.line(canvas, p_bot, p_top, (0, 0, 255), 3, cv2.LINE_AA)
        cv2.circle(canvas, p_bot, 7, (0, 0, 255), -1)
        cv2.circle(canvas, p_bot, 9, (255, 255, 255), 2)

    # 計測ラインとの交点（ref_x, measure_row_y）
    if -50 <= ref_x_i <= w + 50 and 0 <= measure_y_i < h:
        cv2.circle(canvas, (ref_x_i, measure_y_i), 9, (0, 0, 255), -1)
        cv2.circle(canvas, (ref_x_i, measure_y_i), 12, (255, 255, 255), 2)

    info_lines = [
        f"ref_x: {ref_x:.1f} px   measure_row_y: {measure_row_y:.1f} px",
    ]
    if "a" in est and "b" in est:
        info_lines.append(f"centerline: x = {float(est['a']):+.5f}*y + {float(est['b']):.1f}")
    if "n_points" in est or "spread_px" in est or "source" in est:
        n_pts = est.get("n_points", "-")
        spread = est.get("spread_px")
        spread_str = f"{float(spread):.2f} px" if spread is not None else "-"
        src = est.get("source")
        src_part = f"   source: {src}" if src is not None else ""
        info_lines.append(f"samples: {n_pts}   spread(MAD): {spread_str}{src_part}")

    _draw_info_box(canvas, info_lines)
    return canvas


def _fit_display_scale(width: int, max_display_width: int = 1600) -> float:
    """表示ウィンドウが max_display_width 以内に収まる縮小率を返す。"""
    if width <= 0 or max_display_width <= 0:
        return 1.0
    return min(1.0, float(max_display_width) / float(width))


def interactive_auto_tape_confirm(
    img: np.ndarray,
    result: dict[str, Any],
    max_display_width: int = 1600,
) -> bool:
    """巻尺自動読み取り結果を表示し、採用・手動切り替え・中止を選択させる。

    Enter キーで自動読み取り結果を採用（``True``）、``c`` キーで手動クリックへ
    切り替え（``False``）、Esc キーまたはウィンドウクローズで中止（例外送出）する。

    Args:
        img: 寸法基準の BGR 画像。
        result: :func:`auto_tape_scale` の戻り値辞書。
        max_display_width: 表示ウィンドウの最大幅 [px]。

    Returns:
        採用された場合は ``True``、手動クリックへ切り替える場合は ``False``。

    Raises:
        RuntimeError: Esc キーまたはウィンドウクローズで中止された場合。
    """
    h, w = img.shape[:2]
    scale = _fit_display_scale(w, max_display_width)
    preview_full = draw_auto_tape_preview(img, result)
    if scale < 1.0:
        disp_w = max(1, int(round(w * scale)))
        disp_h = max(1, int(round(h * scale)))
        vis = cv2.resize(preview_full, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        vis = preview_full

    _draw_info_box(
        vis,
        [
            "Auto tape calibration result - review the detected marks and 10cm grid",
            "Enter: accept | c: switch to manual click | Esc: cancel",
        ],
        origin=(10, max(10, vis.shape[0] - 78)),
        font_scale=0.55,
        thickness=1,
        text_color=(0, 255, 255),
    )

    win_name = "kickline - Auto Tape Confirm"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            cv2.imshow(win_name, vis)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                raise RuntimeError("巻尺キャリブレーションがユーザーにより中止されました。")
            if key in (13, 10):
                return True
            if key in (ord("c"), ord("C")):
                return False
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError(
                    "ウィンドウが閉じられたためキャリブレーションを中止しました。"
                )
    finally:
        try:
            cv2.destroyWindow(win_name)
        except cv2.error:
            pass


def interactive_tape(
    img: np.ndarray,
    max_display_width: int = 1600,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """OpenCV ウィンドウ上で巻尺の 2 点を対話クリックして元画像座標を取得する。

    画面に収まるよう最大幅 ``max_display_width`` px に縮小表示し、クリック座標は
    元画像座標系へ逆変換して返す。右クリックでやり直し、Enter で確定、Esc で中止。

    Args:
        img: 寸法基準の BGR 画像。
        max_display_width: 表示ウィンドウの最大幅 [px]。

    Returns:
        元画像座標系での 2 点 ``(p1, p2)``。

    Raises:
        RuntimeError: Esc キーまたはウィンドウクローズで中止された場合。
    """
    h, w = img.shape[:2]
    scale = _fit_display_scale(w, max_display_width)
    if scale < 1.0:
        disp_w = max(1, int(round(w * scale)))
        disp_h = max(1, int(round(h * scale)))
        base_disp = cv2.resize(img, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        base_disp = img.copy()

    selected: list[tuple[float, float]] = []
    win_name = "kickline - Tape Calibration"

    def _on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(selected) < 2:
                orig_x = float(np.clip(x / scale, 0.0, float(w - 1)))
                orig_y = float(np.clip(y / scale, 0.0, float(h - 1)))
                selected.append((orig_x, orig_y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            selected.clear()

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, _on_mouse)

    try:
        while True:
            vis = base_disp.copy()
            disp_pts = [
                (int(round(px * scale)), int(round(py * scale))) for px, py in selected
            ]

            if len(disp_pts) == 2:
                avg_y = int(round(0.5 * (disp_pts[0][1] + disp_pts[1][1])))
                cv2.line(vis, (0, avg_y), (vis.shape[1] - 1, avg_y), (0, 255, 255), 1)
                cv2.line(vis, disp_pts[0], disp_pts[1], (0, 220, 0), 2, cv2.LINE_AA)

            for idx, (dpt, opt) in enumerate(zip(disp_pts, selected)):
                color = (0, 255, 0) if idx == 0 else (0, 0, 255)
                cv2.circle(vis, dpt, 7, color, -1)
                cv2.circle(vis, dpt, 10, (255, 255, 255), 2)
                cv2.putText(
                    vis,
                    f"P{idx + 1} ({opt[0]:.0f}, {opt[1]:.0f})",
                    (dpt[0] + 10, max(24, dpt[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            if len(selected) < 2:
                status = f"Click point {len(selected) + 1}/2 on the tape"
            else:
                status = "2/2 points selected - Press Enter to confirm"

            _draw_info_box(
                vis,
                [
                    "Left-click: select 2 tape marks | Right-click: reset | Enter: confirm | Esc: cancel",
                    status,
                ],
                font_scale=0.58,
                thickness=1,
            )

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(30) & 0xFF

            if key == 27:
                raise RuntimeError("巻尺キャリブレーションがユーザーにより中止されました。")
            if key in (13, 10) and len(selected) == 2:
                return selected[0], selected[1]

            # ウィンドウの × ボタンで閉じられた場合も安全に中止する
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("ウィンドウが閉じられたためキャリブレーションを中止しました。")
    finally:
        try:
            cv2.destroyWindow(win_name)
        except cv2.error:
            pass


def prompt_tape_cm() -> tuple[float, float]:
    """コンソールから巻尺上の 2 点の目盛値 [cm] を日本語案内で入力させる。

    Returns:
        ``(cm1, cm2)`` のタプル。

    Raises:
        RuntimeError: 標準入力が閉じられた場合、または Ctrl+C で中断された場合。
    """
    print("選択した 2 点の巻尺目盛値 [cm] を入力してください（例: 30 と 70）。")
    while True:
        try:
            raw1 = input("1 点目の目盛値 [cm]: ").strip()
            raw2 = input("2 点目の目盛値 [cm]: ").strip()
        except (EOFError, KeyboardInterrupt) as exc:
            raise RuntimeError("目盛値の入力が中止されました。") from exc

        try:
            cm1 = float(raw1)
            cm2 = float(raw2)
        except ValueError:
            print("数値として解釈できませんでした。半角数字で再入力してください。")
            continue

        if not (math.isfinite(cm1) and math.isfinite(cm2)):
            print("有限な数値を入力してください。")
            continue
        if cm1 == cm2:
            print("1 点目と 2 点目には異なる目盛値を入力してください。")
            continue

        return cm1, cm2


def _centerline_from_two_points(
    p1: Sequence[float],
    p2: Sequence[float],
    frame_height: int,
    measure_row_y: float,
) -> dict[str, Any]:
    """手動指定された 2 点から車体中心線辞書（a, b, ref_x, points）を構築する。"""
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dy = y2 - y1
    if abs(dy) < 1e-6:
        raise ValueError("中心線の 2 点は異なる y 座標を指定してください。")

    a = (x2 - x1) / dy
    b = x1 - a * y1
    y_bottom = float(frame_height - 1)
    x_bottom = float(a * y_bottom + b)
    ref_x = float(a * measure_row_y + b)

    return {
        "a": float(a),
        "b": float(b),
        "ref_x": ref_x,
        "points": [[x_bottom, y_bottom], [ref_x, float(measure_row_y)]],
    }


def interactive_body_confirm(
    frame: np.ndarray,
    est: dict[str, Any],
    cfg: dict[str, Any],
    max_display_width: int = 1600,
) -> tuple[float, list[list[float]]]:
    """推定した車体中心線を表示し、Enter で採用または 2 点クリックで手動修正させる。

    Args:
        frame: 確認用の寸法基準画像または走行動画 BGR フレーム。
        est: :func:`estimate_body_centerline_from_image` または
            :func:`estimate_body_centerline` の推定結果辞書。
        cfg: 設定辞書（``calibration.measure_row_y`` を参照）。
        max_display_width: 表示ウィンドウの最大幅 [px]。

    Returns:
        ``(ref_x, points)`` のタプル。``points`` は ``body_centerline`` 形式の 2 点リスト。

    Raises:
        RuntimeError: Esc キーまたはウィンドウクローズで中止された場合。
    """
    h, w = frame.shape[:2]
    measure_row_y = float(cfg.get("calibration", {}).get("measure_row_y", 183))
    scale = _fit_display_scale(w, max_display_width)
    disp_w = max(1, int(round(w * scale)))
    disp_h = max(1, int(round(h * scale)))

    manual_pts: list[tuple[float, float]] = []
    win_name = "kickline - Body Centerline Confirm"

    def _on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(manual_pts) < 2:
                orig_x = float(np.clip(x / scale, 0.0, float(w - 1)))
                orig_y = float(np.clip(y / scale, 0.0, float(h - 1)))
                manual_pts.append((orig_x, orig_y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            manual_pts.clear()

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, _on_mouse)

    try:
        while True:
            manual_est: dict[str, Any] | None = None
            warning_msg: str | None = None

            if len(manual_pts) == 2:
                try:
                    manual_est = _centerline_from_two_points(
                        manual_pts[0], manual_pts[1], h, measure_row_y
                    )
                except ValueError:
                    warning_msg = "Invalid 2 points (same Y) - Right-click to reset"

            active_est = manual_est if manual_est is not None else est
            preview_full = draw_body_preview(frame, cfg, active_est)

            # 手動クリック点を元画像座標で描画
            for idx, mpt in enumerate(manual_pts):
                pt_i = (int(round(mpt[0])), int(round(mpt[1])))
                cv2.circle(preview_full, pt_i, 8, (0, 255, 0), -1)
                cv2.circle(preview_full, pt_i, 11, (255, 255, 255), 2)
                cv2.putText(
                    preview_full,
                    f"M{idx + 1}",
                    (pt_i[0] + 10, max(24, pt_i[1] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            if scale < 1.0:
                vis = cv2.resize(preview_full, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
            else:
                vis = preview_full

            if warning_msg is not None:
                status_line = warning_msg
                status_color = (100, 100, 255)
            elif len(manual_pts) == 0:
                status_line = "Mode: AUTO - Press Enter to accept, or click 2 pts for manual"
                status_color = (255, 255, 255)
            elif len(manual_pts) == 1:
                status_line = "Mode: MANUAL (1/2) - Click 2nd point, or Right-click to reset"
                status_color = (0, 255, 255)
            else:
                status_line = "Mode: MANUAL (2/2) - Press Enter to confirm, or Right-click to reset"
                status_color = (0, 255, 0)

            _draw_info_box(
                vis,
                [
                    "Enter: accept | Left-click 2 pts: manual centerline | Right-click: reset | Esc: cancel",
                    status_line,
                ],
                origin=(10, max(10, vis.shape[0] - 78)),
                font_scale=0.55,
                thickness=1,
                text_color=status_color,
            )

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(30) & 0xFF

            if key == 27:
                raise RuntimeError("車体中心線の確認がユーザーにより中止されました。")
            if key in (13, 10):
                if len(manual_pts) == 0:
                    pts_copy = [
                        [float(est["points"][0][0]), float(est["points"][0][1])],
                        [float(est["points"][1][0]), float(est["points"][1][1])],
                    ]
                    return float(est["ref_x"]), pts_copy
                if manual_est is not None:
                    return float(manual_est["ref_x"]), manual_est["points"]

            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("ウィンドウが閉じられたためキャリブレーションを中止しました。")
    finally:
        try:
            cv2.destroyWindow(win_name)
        except cv2.error:
            pass
