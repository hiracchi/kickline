"""白線検出・直線当てはめ・横ズレ計測・可視化モジュール。"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np


@dataclass
class LineResult:
    """1 フレームあたりの白線検出結果。

    Attributes:
        ok: 検出に成功した場合 True。
        a: 画像上の直線 ``x = a * y + b`` の傾き。
        b: 画像上の直線 ``x = a * y + b`` の切片 [px]。
        x_at_row: 計測ライン（``y = measure_row_y``）上での白線中心 x 座標 [px]。
            検出失敗時は None。
        width_px: インライア行における白線幅の中央値 [px]。検出失敗時は None。
        confidence: 検出の信頼度（0.0〜1.0）。
        n_rows: 白線幅条件を満たす候補が見つかったユニーク行数。
        n_inliers: 当てはめた直線のインライア行数。
        residual_px: インライア点の直線からの平均絶対残差 [px]。
    """

    ok: bool
    a: float
    b: float
    x_at_row: float | None
    width_px: float | None
    confidence: float
    n_rows: int
    n_inliers: int
    residual_px: float


def _make_odd(value: int, minimum: int = 3) -> int:
    """適応しきい値のブロックサイズを minimum 以上の奇数に補正する。"""
    v = max(minimum, int(value))
    return v if v % 2 == 1 else v + 1


def _build_exclusion_mask(shape_hw: tuple[int, int], cfg: dict[str, Any]) -> np.ndarray:
    """ROI 外・マスク多角形・マスク矩形を表す除外マスク（除外領域=True）を作る。"""
    h, w = shape_hw
    roi_cfg = cfg.get("roi", {})
    y_min = max(0, min(h, int(roi_cfg.get("y_min", 0))))
    y_max = max(0, min(h, int(roi_cfg.get("y_max", h))))

    excluded = np.zeros((h, w), dtype=np.uint8)
    if y_min > 0:
        excluded[:y_min, :] = 255
    if y_max < h:
        excluded[y_max:, :] = 255

    for poly in roi_cfg.get("mask_polygons", []):
        pts = np.asarray(poly, dtype=np.int32)
        if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 2:
            cv2.fillPoly(excluded, [pts], 255)

    for rect in roi_cfg.get("mask_rects", []):
        if len(rect) == 4:
            x1, y1, x2, y2 = (int(v) for v in rect)
            cv2.rectangle(excluded, (x1, y1), (x2, y2), 255, thickness=-1)

    return excluded > 0


def _resize_to_calibration(frame_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """フレーム解像度が calibration.image_size と異なる場合にリサイズする。"""
    cal = cfg.get("calibration", {})
    image_size = cal.get("image_size")
    if not image_size or len(image_size) != 2:
        return frame_bgr
    target_w, target_h = int(image_size[0]), int(image_size[1])
    h, w = frame_bgr.shape[:2]
    if w == target_w and h == target_h:
        return frame_bgr
    interp = cv2.INTER_AREA if (w > target_w or h > target_h) else cv2.INTER_LINEAR
    return cv2.resize(frame_bgr, (target_w, target_h), interpolation=interp)


def white_mask(frame_bgr: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    """BGR 画像から白線候補の二値マスク（uint8, 0 または 255）を生成する。

    明るさの指標として ``min(B, G, R)`` チャンネルを用いる（白は全チャンネルが高く、
    赤いトラックは B, G が低いため分離しやすい）。幅 80〜150px 程度の太い白線でも
    中心部が中抜けしないよう、原寸および 1/4 縮小画像に対する適応しきい値の論理和で
    局所的な明るさを判定する。

    さらに、強い影の中で青空の散乱光を反射して青みがかった明るい灰色に見える白線
    （``B > R`` で局所的に十分明るい画素）も取りこぼさないように抽出し、一方で
    日なたの赤いトラック表面の照り返し（``R - B`` が大きい画素）と緑の横線
    （HSV で H=35〜90 かつ S>40）を除外する。

    Args:
        frame_bgr: 入力 BGR 画像（shape=(H, W, 3), dtype=uint8）。
        cfg: 設定辞書（``roi``, ``detection`` セクションを参照）。

    Returns:
        白線候補画素が 255、それ以外が 0 の 2 次元 uint8 配列。
    """
    h, w = frame_bgr.shape[:2]
    det_cfg = cfg.get("detection", {})
    block = _make_odd(int(det_cfg.get("adaptive_block", 51)))
    adaptive_c = float(det_cfg.get("adaptive_c", -15))
    min_brightness = int(det_cfg.get("min_brightness", 120))
    max_saturation = int(det_cfg.get("max_saturation", 90))

    min_ch = np.min(frame_bgr, axis=2)
    b_ch = frame_bgr[:, :, 0]
    r_ch = frame_bgr[:, :, 2]
    b_int = b_ch.astype(np.int16)
    r_int = r_ch.astype(np.int16)

    # 原寸の適応しきい値（エッジや細い白線に有効）
    ad_fine = cv2.adaptiveThreshold(
        min_ch,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        block,
        adaptive_c,
    )

    # 1/4 縮小画像での適応しきい値（実スケールで約 4*block 相当の窓になり、
    # 幅 80〜150px の白線内部でも周囲トラックとの明るさ差を保てる）
    scale = 4
    sw, sh = max(1, w // scale), max(1, h // scale)
    small_min = cv2.resize(min_ch, (sw, sh), interpolation=cv2.INTER_AREA)
    wide_block = _make_odd(min(block, max(3, min(sw, sh) // 2 * 2 - 1)))
    ad_small = cv2.adaptiveThreshold(
        small_min,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        wide_block,
        adaptive_c,
    )
    ad_wide = cv2.resize(ad_small, (w, h), interpolation=cv2.INTER_NEAREST)

    local_bright = (ad_fine > 0) | (ad_wide > 0)

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]

    # 1. 通常（日なた・全体影など）の白線:
    #    局所的に明るく、min(B,G,R) >= min_brightness かつ低彩度。
    #    日なたの赤いトラックの照り返し（R-B が +50〜+100）を弾くため R-B <= 40 を課す。
    normal_white = (
        local_bright
        & (min_ch >= min_brightness)
        & (sat <= max_saturation)
        & ((r_int - b_int) <= 40)
    )

    # 2. 強い影の中の青みがかった白線:
    #    青空光により B が高く（>=120）R より明確に大きい（B-R >= 25）ため、
    #    彩度が max_saturation をやや超える場合でも局所的に明るければ白線として拾う。
    shadow_min_bright = max(60, min_brightness - 55)
    shadow_blue_white = (
        local_bright
        & (min_ch >= shadow_min_bright)
        & (b_ch >= 120)
        & ((b_int - r_int) >= 25)
        & (sat <= min(255, max_saturation + 70))
    )

    # 3. 影の中で青みが弱い灰色の白線（周囲との輝度差が十分大きい低彩度領域）
    ad_small_strong = cv2.adaptiveThreshold(
        small_min,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        wide_block,
        min(adaptive_c, -25.0),
    )
    ad_wide_strong = cv2.resize(ad_small_strong, (w, h), interpolation=cv2.INTER_NEAREST)
    shadow_gray_white = (
        (ad_wide_strong > 0)
        & (min_ch >= max(65, min_brightness - 50))
        & (sat <= max_saturation)
        & ((r_int - b_int) <= 30)
    )

    # 緑の横線・テープ（スタート/POINT 目印）を除外
    green_mask = (hue >= 35) & (hue <= 90) & (sat > 40)

    # ROI 外・マスク領域を除外
    excluded = _build_exclusion_mask((h, w), cfg)

    combined = (normal_white | shadow_blue_white | shadow_gray_white) & (~green_mask) & (~excluded)
    mask = (combined.astype(np.uint8)) * 255

    # モルフォロジー処理: open でトラックの白い斑点を除去し、close で白線内の穴を埋める
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # close によるマスク境界外への滲みを防ぐため再度除外を適用
    mask[excluded] = 0
    return mask


def _extract_row_candidates(
    mask: np.ndarray,
    y_min: int,
    y_max: int,
    row_step: int,
    width_min: float,
    width_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """各走査行から白線幅条件を満たすランの中心座標と幅を抽出する。

    Returns:
        (ys, xs, widths, n_rows) のタプル。
        ys, xs, widths は候補点ごとの 1 次元 float64 配列、n_rows は候補を含むユニーク行数。
    """
    h, w = mask.shape
    y_start = max(0, min(h, y_min))
    y_end = max(0, min(h, y_max))
    step = max(1, row_step)

    ys_list: list[float] = []
    xs_list: list[float] = []
    ws_list: list[float] = []
    n_rows = 0

    for y in range(y_start, y_end, step):
        row = mask[y] > 0
        if not np.any(row):
            continue

        # 連続する True 区間（ラン）の開始・終了インデックスを求める
        padded = np.empty(w + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = row
        padded[-1] = 0
        diff = np.diff(padded)
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1)

        row_has_candidate = False
        for s_idx, e_idx in zip(starts, ends):
            run_w = float(e_idx - s_idx)
            if width_min <= run_w <= width_max:
                center_x = 0.5 * (float(s_idx) + float(e_idx - 1))
                ys_list.append(float(y))
                xs_list.append(center_x)
                ws_list.append(run_w)
                row_has_candidate = True

        if row_has_candidate:
            n_rows += 1

    if not ys_list:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, 0

    return (
        np.asarray(ys_list, dtype=np.float64),
        np.asarray(xs_list, dtype=np.float64),
        np.asarray(ws_list, dtype=np.float64),
        n_rows,
    )


def _select_best_inliers_per_row(
    ys: np.ndarray,
    xs: np.ndarray,
    widths: np.ndarray,
    a: float,
    b: float,
    thresh_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """直線 ``x = a * y + b`` から thresh_px 以内のインライアを各行最大 1 点ずつ抽出する。"""
    residuals = np.abs(xs - (a * ys + b))
    inlier_idx = np.flatnonzero(residuals <= thresh_px)
    if inlier_idx.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty

    # 同一行に複数候補がある場合は残差が最小の候補のみを採用する
    best_by_row: dict[float, int] = {}
    for idx in inlier_idx:
        y_val = float(ys[idx])
        prev_idx = best_by_row.get(y_val)
        if prev_idx is None or residuals[idx] < residuals[prev_idx]:
            best_by_row[y_val] = int(idx)

    chosen = np.asarray(list(best_by_row.values()), dtype=np.int64)
    return ys[chosen], xs[chosen], widths[chosen], residuals[chosen]


def _fit_least_squares(ys: np.ndarray, xs: np.ndarray) -> tuple[float, float] | None:
    """最小二乗法で直線 ``x = a * y + b`` のパラメータ (a, b) を求める。"""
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


def _ransac_fit_line(
    ys: np.ndarray,
    xs: np.ndarray,
    widths: np.ndarray,
    thresh_px: float,
    iters: int,
    min_rows: int,
    seed: int = 0,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """RANSAC とインライアへの最小二乗再フィットで直線 ``x = a * y + b`` を推定する。"""
    n_pts = ys.size
    unique_rows = np.unique(ys)
    if n_pts < 2 or unique_rows.size < min_rows:
        return None

    rng = np.random.default_rng(seed)
    best_count = 0
    best_mean_res = float("inf")
    best_params: tuple[float, float] | None = None

    # ランダムサンプリング（seed 固定で再現性を確保）
    for _ in range(max(1, iters)):
        i1 = int(rng.integers(0, n_pts))
        i2 = int(rng.integers(0, n_pts))
        if i1 == i2:
            continue
        dy = ys[i2] - ys[i1]
        if abs(dy) < 1e-6:
            continue
        a_cand = float((xs[i2] - xs[i1]) / dy)
        b_cand = float(xs[i1] - a_cand * ys[i1])

        in_y, _, _, in_res = _select_best_inliers_per_row(
            ys, xs, widths, a_cand, b_cand, thresh_px
        )
        cnt = in_y.size
        if cnt < 2:
            continue
        mean_res = float(np.mean(in_res))
        if cnt > best_count or (cnt == best_count and mean_res < best_mean_res):
            best_count = cnt
            best_mean_res = mean_res
            best_params = (a_cand, b_cand)

    if best_params is None or best_count < min_rows:
        return None

    # インライアに最小二乗で再フィットし、インライアを再確定する（2 段階）
    a, b = best_params
    for _ in range(2):
        in_y, in_x, in_w, in_res = _select_best_inliers_per_row(
            ys, xs, widths, a, b, thresh_px
        )
        if in_y.size < min_rows:
            return None
        fitted = _fit_least_squares(in_y, in_x)
        if fitted is None:
            return None
        a, b = fitted

    in_y, in_x, in_w, in_res = _select_best_inliers_per_row(
        ys, xs, widths, a, b, thresh_px
    )
    if in_y.size < min_rows:
        return None

    return a, b, in_y, in_x, in_w, in_res


def _count_visible_rows_on_line(
    a: float,
    b: float,
    shape_hw: tuple[int, int],
    excluded: np.ndarray,
    y_min: int,
    y_max: int,
    row_step: int,
) -> int:
    """推定直線上の走査行のうち、画像内かつマスク外である行数を数える。"""
    h, w = shape_hw
    y_start = max(0, min(h, y_min))
    y_end = max(0, min(h, y_max))
    step = max(1, row_step)

    visible = 0
    for y in range(y_start, y_end, step):
        x = int(round(a * y + b))
        if 0 <= x < w and not excluded[y, x]:
            visible += 1
    return visible


def detect_line(
    frame_bgr: np.ndarray,
    cfg: dict[str, Any],
    prev: LineResult | None = None,
) -> LineResult:
    """1 フレームから白線を検出し、直線 ``x = a * y + b`` を当てはめる。

    信頼度 ``confidence``（0.0〜1.0）は以下の 3 要素の重み付き和で算出する:

    - ``inlier_ratio = n_inliers / max(n_rows, 1)``（候補行のうちインライアとなった割合）
    - ``visible_ratio = min(1.0, n_inliers / max(visible_rows, min_rows))``
      （推定直線がマスク外かつ画像内を通る走査行 ``visible_rows`` に対し、実際に白線が
      検出された行の割合）
    - ``width_score = clip(1.0 - (std(inlier_widths) / max(median(inlier_widths), 1.0)) / 0.5, 0.0, 1.0)``
      （インライア行での白線幅の変動係数に基づく一貫性スコア）

    算出式:
        ``confidence = clip(0.35 * inlier_ratio + 0.40 * visible_ratio + 0.25 * width_score, 0.0, 1.0)``

    Args:
        frame_bgr: 入力 BGR 画像。解像度が ``calibration.image_size`` と異なる場合は
            自動的にリサイズしてから処理する。
        cfg: 設定辞書。
        prev: 前フレームの検出結果。``prev.ok`` が True の場合、前フレームの直線から
            60px 以内の候補点だけで先にフィッティングを試し、失敗時に全候補へフォールバックする。

    Returns:
        白線検出結果を格納した :class:`LineResult`。
    """
    frame = _resize_to_calibration(frame_bgr, cfg)
    h, w = frame.shape[:2]

    roi_cfg = cfg.get("roi", {})
    det_cfg = cfg.get("detection", {})
    cal_cfg = cfg.get("calibration", {})

    y_min = int(roi_cfg.get("y_min", 0))
    y_max = int(roi_cfg.get("y_max", h))
    row_step = int(roi_cfg.get("row_step", 4))

    line_width = det_cfg.get("line_width_px", [40, 260])
    width_min = float(line_width[0])
    width_max = float(line_width[1])
    thresh_px = float(det_cfg.get("ransac_thresh_px", 10.0))
    iters = int(det_cfg.get("ransac_iters", 200))
    min_rows = int(det_cfg.get("min_rows", 8))
    measure_row_y = float(cal_cfg.get("measure_row_y", 183))

    mask = white_mask(frame, cfg)
    ys, xs, widths, n_rows = _extract_row_candidates(
        mask, y_min, y_max, row_step, width_min, width_max
    )

    if n_rows < min_rows:
        return LineResult(
            ok=False,
            a=0.0,
            b=0.0,
            x_at_row=None,
            width_px=None,
            confidence=0.0,
            n_rows=n_rows,
            n_inliers=0,
            residual_px=0.0,
        )

    fit_result = None
    # 前フレームが成功している場合、前フレームの直線近傍（60px 以内）の候補を優先する
    if prev is not None and prev.ok:
        dist_prev = np.abs(xs - (prev.a * ys + prev.b))
        near = dist_prev <= 60.0
        if np.any(near):
            fit_result = _ransac_fit_line(
                ys[near],
                xs[near],
                widths[near],
                thresh_px=thresh_px,
                iters=iters,
                min_rows=min_rows,
                seed=0,
            )

    if fit_result is None:
        fit_result = _ransac_fit_line(
            ys,
            xs,
            widths,
            thresh_px=thresh_px,
            iters=iters,
            min_rows=min_rows,
            seed=0,
        )

    if fit_result is None:
        return LineResult(
            ok=False,
            a=0.0,
            b=0.0,
            x_at_row=None,
            width_px=None,
            confidence=0.0,
            n_rows=n_rows,
            n_inliers=0,
            residual_px=0.0,
        )

    a, b, in_y, _, in_w, in_res = fit_result
    n_inliers = int(in_y.size)
    x_at_row = float(a * measure_row_y + b)
    width_median = float(np.median(in_w))
    residual_px = float(np.mean(in_res))

    # 信頼度の算出
    excluded = _build_exclusion_mask((h, w), cfg)
    visible_rows = _count_visible_rows_on_line(
        a, b, (h, w), excluded, y_min, y_max, row_step
    )
    inlier_ratio = float(np.clip(n_inliers / max(n_rows, 1), 0.0, 1.0))
    visible_ratio = float(np.clip(n_inliers / max(visible_rows, min_rows), 0.0, 1.0))
    width_cv = float(np.std(in_w) / max(width_median, 1.0))
    width_score = float(np.clip(1.0 - width_cv / 0.5, 0.0, 1.0))
    confidence = float(
        np.clip(
            0.35 * inlier_ratio + 0.40 * visible_ratio + 0.25 * width_score,
            0.0,
            1.0,
        )
    )

    return LineResult(
        ok=True,
        a=float(a),
        b=float(b),
        x_at_row=x_at_row,
        width_px=width_median,
        confidence=confidence,
        n_rows=n_rows,
        n_inliers=n_inliers,
        residual_px=residual_px,
    )


def measure(result: LineResult, cfg: dict[str, Any]) -> dict[str, float | None]:
    """白線検出結果から横ズレ量 [cm]・タイヤ個数換算・角度概算 [deg] を算出する。

    符号定義（docs/spec.md §3）:
        - ``offset_cm = (ref_x - x_at_row) / px_per_cm``
          車体が白線より右にあるとき正（画像上では白線が基準より左に見える）。
        - ``offset_tire = offset_cm / tire_width_cm``
        - ``angle_deg = degrees(atan(a))``
          車体が白線に対して右を向いているとき正。なお、本値は画像上の直線傾きからの
          概算値であり、カメラ俯角などによる透視変換の影響は未補正である。

    Args:
        result: :func:`detect_line` の検出結果。
        cfg: 設定辞書（``calibration.ref_x``, ``calibration.px_per_cm``,
            ``tire_width_cm`` を参照）。

    Returns:
        ``offset_cm``, ``offset_tire``, ``angle_deg`` をキーに持つ辞書。
        ``result.ok`` が False の場合はすべての値が None。
    """
    if not result.ok or result.x_at_row is None:
        return {
            "offset_cm": None,
            "offset_tire": None,
            "angle_deg": None,
        }

    cal = cfg["calibration"]
    ref_x = float(cal["ref_x"])
    px_per_cm = float(cal["px_per_cm"])
    tire_width_cm = float(cfg.get("tire_width_cm", 10.0))

    offset_cm = (ref_x - result.x_at_row) / px_per_cm
    offset_tire = offset_cm / tire_width_cm if tire_width_cm != 0.0 else None
    angle_deg = math.degrees(math.atan(result.a))

    return {
        "offset_cm": float(offset_cm),
        "offset_tire": float(offset_tire) if offset_tire is not None else None,
        "angle_deg": float(angle_deg),
    }


def draw_overlay(
    frame_bgr: np.ndarray,
    result: LineResult,
    cfg: dict[str, Any],
    info: dict[str, Any] | None = None,
) -> np.ndarray:
    """検出結果・計測ライン・基準線・マスク領域を重ね描画した確認用画像を生成する。

    Args:
        frame_bgr: 入力 BGR 画像。
        result: :func:`detect_line` の検出結果。
        cfg: 設定辞書。
        info: 追加表示用の計測情報辞書（省略時は内部で :func:`measure` を呼び出す）。

    Returns:
        オーバーレイを描画した新しい BGR 画像。
    """
    canvas = _resize_to_calibration(frame_bgr, cfg).copy()
    h, w = canvas.shape[:2]

    roi_cfg = cfg.get("roi", {})
    cal_cfg = cfg.get("calibration", {})
    measure_row_y = int(round(float(cal_cfg.get("measure_row_y", 183))))
    ref_x = int(round(float(cal_cfg.get("ref_x", 590.0))))

    # マスク多角形およびマスク矩形を半透明で重ね描画
    overlay = canvas.copy()
    has_mask = False
    for poly in roi_cfg.get("mask_polygons", []):
        pts = np.asarray(poly, dtype=np.int32)
        if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 2:
            cv2.fillPoly(overlay, [pts], (80, 60, 40))
            has_mask = True
    for rect in roi_cfg.get("mask_rects", []):
        if len(rect) == 4:
            x1, y1, x2, y2 = (int(v) for v in rect)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (80, 60, 40), thickness=-1)
            has_mask = True
    if has_mask:
        cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0.0, dst=canvas)
        for poly in roi_cfg.get("mask_polygons", []):
            pts = np.asarray(poly, dtype=np.int32)
            if pts.ndim == 2 and pts.shape[0] >= 3 and pts.shape[1] == 2:
                cv2.polylines(canvas, [pts], isClosed=True, color=(160, 140, 120), thickness=1)

    # 計測ライン（黄）
    if 0 <= measure_row_y < h:
        cv2.line(canvas, (0, measure_row_y), (w - 1, measure_row_y), (0, 255, 255), 2)

    # 基準 x 縦線（シアン）
    if 0 <= ref_x < w:
        cv2.line(canvas, (ref_x, 0), (ref_x, h - 1), (255, 255, 0), 2)

    # 検出直線（赤、画像全高に延長）と計測ライン上の交点
    if result.ok and result.x_at_row is not None:
        x_top = int(round(result.a * 0.0 + result.b))
        x_bot = int(round(result.a * float(h - 1) + result.b))
        cv2.line(canvas, (x_top, 0), (x_bot, h - 1), (0, 0, 255), 3)

        x_pt = int(round(result.x_at_row))
        if -50 <= x_pt <= w + 50 and 0 <= measure_row_y < h:
            cv2.circle(canvas, (x_pt, measure_row_y), 8, (0, 0, 255), -1)
            cv2.circle(canvas, (x_pt, measure_row_y), 10, (255, 255, 255), 2)

    # 計測テキスト描画
    m = measure(result, cfg)
    if info is not None:
        merged_info = {**m, **info}
    else:
        merged_info = m

    lines: list[str] = []
    if "frame" in merged_info and merged_info["frame"] is not None:
        lines.append(f"frame: {merged_info['frame']}")

    if result.ok and merged_info.get("offset_cm") is not None:
        offset_cm = float(merged_info["offset_cm"])
        angle_deg = float(merged_info["angle_deg"])
        lines.append(f"offset: {offset_cm:+.2f} cm  angle: {angle_deg:+.2f} deg")
        lines.append(
            f"conf: {result.confidence:.2f}  inliers: {result.n_inliers}/{result.n_rows}"
            f"  w: {result.width_px:.1f}px  res: {result.residual_px:.1f}px"
        )
    else:
        lines.append("DETECT FAILED (ok=False)")
        lines.append(
            f"conf: {result.confidence:.2f}  rows: {result.n_rows}"
        )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    box_h = 16 + 28 * len(lines)
    box_w = 560
    bg = canvas.copy()
    cv2.rectangle(bg, (10, 10), (min(w - 1, 10 + box_w), min(h - 1, 10 + box_h)), (0, 0, 0), -1)
    cv2.addWeighted(bg, 0.55, canvas, 0.45, 0.0, dst=canvas)

    for i, text in enumerate(lines):
        y_text = 36 + i * 28
        color = (255, 255, 255) if result.ok else (100, 100, 255)
        cv2.putText(canvas, text, (20, y_text), font, font_scale, color, thickness, cv2.LINE_AA)

    return canvas
