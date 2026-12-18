"""解析結果を走行動画に重畳する HUD 描画モジュール。

映像上の文字は OpenCV の ``FONT_HERSHEY_SIMPLEX`` で確実に描画できるよう英語
（ASCII 文字のみ）とし、黒い縁取り付きで視認性を確保する。
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import cv2
import numpy as np

from kickline.detect import LineResult

# HUD で使用する基本色（BGR）
_COLOR_GREEN: tuple[int, int, int] = (70, 220, 70)
_COLOR_YELLOW: tuple[int, int, int] = (0, 220, 255)
_COLOR_RED: tuple[int, int, int] = (60, 60, 255)
_COLOR_CYAN: tuple[int, int, int] = (255, 255, 0)
_COLOR_MAGENTA: tuple[int, int, int] = (255, 0, 255)
_COLOR_MAGENTA_EDGE: tuple[int, int, int] = (255, 145, 255)
_COLOR_WHITE: tuple[int, int, int] = (255, 255, 255)
_COLOR_LIGHT_GRAY: tuple[int, int, int] = (210, 210, 210)
_COLOR_MUTED_GRAY: tuple[int, int, int] = (165, 165, 165)
_COLOR_BLACK: tuple[int, int, int] = (0, 0, 0)

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def offset_cm_to_x(offset_cm: float, ref_x: float, px_per_cm: float) -> float:
    """横ズレ値 ``v`` [cm] に対応する計測ライン上の画像 x 座標 [px] を返す。

    ``offset_cm = (ref_x - x) / px_per_cm`` の逆算であり、
    ``x = ref_x - offset_cm * px_per_cm`` を計算する。
    車体が白線より右にあるとき（``offset_cm > 0``）、白線は画像上で基準より左に見える。

    Args:
        offset_cm: 横ズレ値 [cm]。
        ref_x: 基準線（ズレ 0）の x 座標 [px]。
        px_per_cm: 縮尺 [px/cm]。

    Returns:
        計測ライン上の画像 x 座標 [px]。
    """
    return float(ref_x) - float(offset_cm) * float(px_per_cm)


def x_to_offset_cm(x: float, ref_x: float, px_per_cm: float) -> float:
    """計測ライン上の画像 x 座標 [px] に対応する横ズレ値 [cm] を返す。

    Args:
        x: 画像 x 座標 [px]。
        ref_x: 基準線（ズレ 0）の x 座標 [px]。
        px_per_cm: 縮尺 [px/cm]。

    Returns:
        横ズレ値 ``(ref_x - x) / px_per_cm`` [cm]。
    """
    return (float(ref_x) - float(x)) / float(px_per_cm)


def _to_finite_float(value: Any) -> float | None:
    """値を有限な float に変換する。None・NaN・無限大・変換不可は None を返す。"""
    if value is None:
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _format_signed_number(value: float) -> str:
    """数値を符号付きで簡潔に整形する（例: 1.0 -> '+1', -1.5 -> '-1.5', 0.0 -> '0'）。"""
    v = 0.0 if abs(value) < 1e-12 else float(value)
    if v.is_integer():
        iv = int(v)
        return f"+{iv}" if iv > 0 else str(iv)
    body = f"{abs(v):f}".rstrip("0").rstrip(".")
    return f"+{body}" if v > 0 else f"-{body}"


def _is_printable_ascii(text: str) -> bool:
    """文字列が印字可能な ASCII 文字のみで構成されているか判定する。"""
    return bool(text) and text.isascii() and all(32 <= ord(ch) <= 126 for ch in text)


def _put_text_outlined(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
    outline_color: tuple[int, int, int] = _COLOR_BLACK,
    outline_extra: int = 2,
) -> None:
    """黒い縁取り付きで ASCII テキストを描画する。"""
    cv2.putText(
        img,
        text,
        org,
        _FONT,
        font_scale,
        outline_color,
        thickness + outline_extra,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        text,
        org,
        _FONT,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def _blend_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """指定矩形領域に半透明の塗りつぶしを合成する。"""
    h, w = img.shape[:2]
    rx1 = max(0, min(w, x1))
    ry1 = max(0, min(h, y1))
    rx2 = max(0, min(w, x2))
    ry2 = max(0, min(h, y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return

    roi = img[ry1:ry2, rx1:rx2]
    overlay = np.empty_like(roi)
    overlay[:, :] = color
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _blend_rounded_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
    radius: int = 6,
) -> None:
    """指定角丸矩形領域に半透明の塗りつぶしを合成する。"""
    h, w = img.shape[:2]
    rx1 = max(0, min(w, x1))
    ry1 = max(0, min(h, y1))
    rx2 = max(0, min(w, x2))
    ry2 = max(0, min(h, y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return

    box_w = x2 - x1
    box_h = y2 - y1
    r = max(0, min(radius, (box_w - 1) // 2, (box_h - 1) // 2))
    if r <= 0:
        _blend_rect(img, rx1, ry1, rx2, ry2, color, alpha)
        return

    roi = img[ry1:ry2, rx1:rx2]
    rw = rx2 - rx1
    rh = ry2 - ry1
    mask = np.zeros((rh, rw), dtype=np.uint8)

    lx1 = x1 - rx1
    ly1 = y1 - ry1
    lx2 = x2 - rx1 - 1
    ly2 = y2 - ry1 - 1

    cv2.rectangle(mask, (lx1 + r, ly1), (lx2 - r, ly2), 255, -1)
    cv2.rectangle(mask, (lx1, ly1 + r), (lx2, ly2 - r), 255, -1)
    for cx, cy in (
        (lx1 + r, ly1 + r),
        (lx2 - r, ly1 + r),
        (lx1 + r, ly2 - r),
        (lx2 - r, ly2 - r),
    ):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)

    alpha_map = (mask.astype(np.float32) * (float(alpha) / 255.0))[..., None]
    bg = roi.astype(np.float32)
    fg = np.array(color, dtype=np.float32)
    blended = bg * (1.0 - alpha_map) + fg * alpha_map
    roi[:, :] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def _scale_color(color: tuple[int, int, int], factor: float) -> tuple[int, int, int]:
    """BGR 色の輝度を factor 倍に調整する。"""
    return (
        int(max(0, min(255, round(color[0] * factor)))),
        int(max(0, min(255, round(color[1] * factor)))),
        int(max(0, min(255, round(color[2] * factor)))),
    )


def _draw_line_x_of_y(
    img: np.ndarray,
    a: float,
    b: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """直線 ``x = a * y + b`` を画像矩形内にクリップして描画する。"""
    h, w = img.shape[:2]
    if not (math.isfinite(a) and math.isfinite(b)) or w <= 0 or h <= 0:
        return

    pts: list[tuple[float, float]] = []
    # 上端 y=0・下端 y=h-1 との交点
    for y_edge in (0.0, float(h - 1)):
        x_val = a * y_edge + b
        if 0.0 <= x_val <= float(w - 1):
            pts.append((x_val, y_edge))
    # 左端 x=0・右端 x=w-1 との交点
    if abs(a) > 1e-9:
        for x_edge in (0.0, float(w - 1)):
            y_val = (x_edge - b) / a
            if 0.0 <= y_val <= float(h - 1):
                pts.append((x_edge, y_val))

    if len(pts) < 2:
        return

    # 最も離れた 2 点を端点として描画する
    best_pair = (pts[0], pts[1])
    best_dist2 = -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            dx = pts[j][0] - pts[i][0]
            dy = pts[j][1] - pts[i][1]
            d2 = dx * dx + dy * dy
            if d2 > best_dist2:
                best_dist2 = d2
                best_pair = (pts[i], pts[j])

    p1 = (int(round(best_pair[0][0])), int(round(best_pair[0][1])))
    p2 = (int(round(best_pair[1][0])), int(round(best_pair[1][1])))
    cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)


class HudRenderer:
    """解析結果を走行動画フレームに重畳描画する HUD レンダラー。

    以下の要素を元のキャリブレーション解像度（``calibration.image_size``）で描画する:

    - 定規（計測ライン沿いの 1cm / 5cm 目盛、0 強調、半透明帯）
    - ``bins_tire`` に基づくタイヤ幅区分マーカー（緑/黄/赤の境界と ``+1T``, ``-2T`` 等のラベル）
    - 車体中心線（シアン）と検出白線の中心線・左右端（マゼンタ系）
    - 基準 x から白線中心 x へのズレ矢印と数値ラベル（区分色）
    - 左上の状態パネル（時刻・フレーム番号・区間・角度・信頼度・未検出時 LOST / 除去時 REJECTED）
    - 右下のミニグラフ（直近 5 秒の平滑化横ズレ推移）

    Note:
        2 パス処理などで ``row["offset_cm_smooth"]`` に確定済みの平滑化値が渡された場合は
        その値をミニグラフの履歴に使用する。未設定（None または NaN）の場合は、
        ``detection.smooth_window`` と同じ窓幅による「過去のみの移動中央値」を
        内部バッファで計算してミニグラフの値を近似する（未来フレームは参照しない）。
    """

    def __init__(self, cfg: dict[str, Any], fps: float) -> None:
        """HudRenderer を初期化する。

        Args:
            cfg: 設定辞書（``calibration``, ``tire_width_cm``, ``bins_tire``,
                ``detection``, ``section`` を参照）。
            fps: 動画のフレームレート [fps]。

        Raises:
            ValueError: ``calibration.px_per_cm`` が正でない場合。
        """
        self.cfg = cfg
        cal = cfg.get("calibration", {})

        px_per_cm = float(cal.get("px_per_cm", 24.6))
        if not math.isfinite(px_per_cm) or px_per_cm <= 0.0:
            raise ValueError(f"px_per_cm は正の値である必要があります: {px_per_cm}")
        self.px_per_cm = px_per_cm

        self.measure_row_y = float(cal.get("measure_row_y", 183.0))
        self.ref_x = float(cal.get("ref_x", 590.0))
        self.body_centerline = cal.get("body_centerline")

        image_size = cal.get("image_size")
        if image_size and len(image_size) == 2:
            self._image_size: tuple[int, int] | None = (
                int(image_size[0]),
                int(image_size[1]),
            )
        else:
            self._image_size = None

        tire_w = float(cfg.get("tire_width_cm", 10.0))
        self.tire_width_cm = tire_w if (math.isfinite(tire_w) and tire_w > 0.0) else 10.0

        fps_val = float(fps)
        self.fps = fps_val if (math.isfinite(fps_val) and fps_val > 0.0) else 30.0

        raw_bins = cfg.get("bins_tire", [-2, -1, 0, 1, 2])
        self.bins_tire: list[float] = sorted(
            {float(b) for b in raw_bins if _to_finite_float(b) is not None}
        )
        self._pos_bins: list[float] = sorted(b for b in self.bins_tire if b > 0.0)
        self._neg_bins: list[float] = sorted(abs(b) for b in self.bins_tire if b < 0.0)

        det_cfg = cfg.get("detection", {})
        self._smooth_window = max(1, int(det_cfg.get("smooth_window", 5)))
        self._smooth_buf: deque[float | None] = deque(maxlen=self._smooth_window)

        self._graph_window_s = 5.0
        self._history: deque[tuple[float, float | None]] = deque()

        self._last_valid_offset_cm: float | None = None
        self._last_valid_offset_tire: float | None = None

        # 非 ASCII 区間名に対する安定した番号割り当てマップを事前構築する
        self._section_labels: dict[str, str] = {}
        self._next_section_num = 1
        self._init_section_labels(cfg.get("section", {}))

    def _init_section_labels(self, section_cfg: dict[str, Any]) -> None:
        """設定ファイルの区間定義から英語表示用の区間ラベル対応表を初期化する。"""
        mode = section_cfg.get("mode", "whole")
        if mode == "whole":
            self._section_labels["全体"] = "section 1"
            self._next_section_num = 2
        elif mode == "manual":
            manual = section_cfg.get("manual", [])
            if isinstance(manual, list):
                for item in manual:
                    if isinstance(item, dict) and "name" in item:
                        name = str(item["name"])
                        if not name or name in self._section_labels:
                            continue
                        if _is_printable_ascii(name):
                            self._section_labels[name] = name
                        else:
                            self._section_labels[name] = (
                                f"section {self._next_section_num}"
                            )
                            self._next_section_num += 1

    def _format_section_label(self, section_name: Any) -> str:
        """区間名を HUD 上に表示できる ASCII ラベルへ変換する。"""
        if section_name is None:
            return "-"
        name = str(section_name).strip()
        if not name:
            return "-"
        if name in self._section_labels:
            return self._section_labels[name]
        if _is_printable_ascii(name):
            self._section_labels[name] = name
            return name
        label = f"section {self._next_section_num}"
        self._next_section_num += 1
        self._section_labels[name] = label
        return label

    def offset_to_x(self, offset_cm: float) -> float:
        """横ズレ値 [cm] に対応する計測ライン上の画像 x 座標 [px] を返す。"""
        return offset_cm_to_x(offset_cm, self.ref_x, self.px_per_cm)

    def _thresholds_for_sign(self, value: float) -> list[float]:
        """値の符号に応じた正の区分閾値リスト（昇順）を返す。"""
        if value >= 0.0:
            return self._pos_bins if self._pos_bins else self._neg_bins
        return self._neg_bins if self._neg_bins else self._pos_bins

    def _zone_color(self, offset_tire: float) -> tuple[int, int, int]:
        """タイヤ本数換算の横ズレ値に応じた区分色（緑/黄/赤、BGR）を返す。"""
        thresholds = self._thresholds_for_sign(offset_tire)
        abs_t = abs(offset_tire)
        if not thresholds:
            return _COLOR_GREEN
        if len(thresholds) == 1:
            return _COLOR_GREEN if abs_t < thresholds[0] else _COLOR_RED
        if abs_t < thresholds[0]:
            return _COLOR_GREEN
        if abs_t < thresholds[-1]:
            return _COLOR_YELLOW
        return _COLOR_RED

    def _boundary_color(self, bin_tire: float) -> tuple[int, int, int]:
        """区分境界値（非ゼロ）に対応するマーカー色（BGR）を返す。"""
        thresholds = self._thresholds_for_sign(bin_tire)
        abs_b = abs(bin_tire)
        if len(thresholds) <= 1:
            return _COLOR_RED
        if abs_b >= thresholds[-1] - 1e-9:
            return _COLOR_RED
        return _COLOR_YELLOW

    def _prepare_canvas(self, frame_bgr: np.ndarray) -> np.ndarray:
        """入力フレームを calibration.image_size に合わせた新しいコピーとして返す。"""
        if self._image_size is not None:
            target_w, target_h = self._image_size
            h, w = frame_bgr.shape[:2]
            if w != target_w or h != target_h:
                interp = (
                    cv2.INTER_AREA
                    if (w > target_w or h > target_h)
                    else cv2.INTER_LINEAR
                )
                return cv2.resize(
                    frame_bgr, (target_w, target_h), interpolation=interp
                )
        return frame_bgr.copy()

    def _draw_centerlines(
        self,
        canvas: np.ndarray,
        result: LineResult,
        is_detected: bool,
    ) -> None:
        """車体中心線（シアン）および検出白線の中心線・左右端（マゼンタ系）を描画する。"""
        # 1. 車体中心線（body_centerline の 2 点を通る直線を画面全高へ延長）
        a_body = 0.0
        b_body = self.ref_x
        if (
            isinstance(self.body_centerline, (list, tuple))
            and len(self.body_centerline) >= 2
            and len(self.body_centerline[0]) >= 2
            and len(self.body_centerline[1]) >= 2
        ):
            x1, y1 = float(self.body_centerline[0][0]), float(self.body_centerline[0][1])
            x2, y2 = float(self.body_centerline[1][0]), float(self.body_centerline[1][1])
            dy = y2 - y1
            if abs(dy) >= 1e-6:
                a_body = (x2 - x1) / dy
                b_body = x1 - a_body * y1

        _draw_line_x_of_y(canvas, a_body, b_body, _COLOR_CYAN, 2)

        # 2. 検出白線（中心線と ±width_px/2 の左右端）
        if is_detected and result.ok:
            if (
                result.width_px is not None
                and math.isfinite(result.width_px)
                and result.width_px > 0.0
            ):
                half_w = 0.5 * float(result.width_px)
                for sign in (-1.0, 1.0):
                    _draw_line_x_of_y(
                        canvas,
                        result.a,
                        result.b + sign * half_w,
                        _COLOR_MAGENTA_EDGE,
                        1,
                    )

            _draw_line_x_of_y(canvas, result.a, result.b, _COLOR_MAGENTA, 2)

    def _draw_ruler_and_markers(self, canvas: np.ndarray) -> None:
        """計測ラインに沿った定規（1cm/5cm 目盛・0 強調）と区分マーカーを描画する。"""
        h, w = canvas.shape[:2]
        row_y = int(round(self.measure_row_y))
        if row_y < 0 or row_y >= h:
            return

        # 半透明の暗い帯を計測ラインの背後に敷く
        band_y1 = max(0, row_y - 24)
        band_y2 = min(h, row_y + 28)
        _blend_rect(canvas, 0, band_y1, w, band_y2, _COLOR_BLACK, alpha=0.45)

        # 帯上辺に bins_tire に連動した区分カラーバー（緑/黄/赤）を描画
        bar_y1 = band_y1
        bar_y2 = min(h, band_y1 + 4)
        split_xs: list[float] = [0.0, float(w)]
        for b in self.bins_tire:
            if abs(b) < 1e-12:
                continue
            bx = self.offset_to_x(b * self.tire_width_cm)
            if 0.0 < bx < float(w):
                split_xs.append(bx)
        split_xs = sorted(set(split_xs))
        for xa, xb in zip(split_xs[:-1], split_xs[1:]):
            ix1 = int(round(xa))
            ix2 = int(round(xb))
            if ix2 <= ix1:
                continue
            mid_cm = x_to_offset_cm(0.5 * (xa + xb), self.ref_x, self.px_per_cm)
            bar_color = self._zone_color(mid_cm / self.tire_width_cm)
            _blend_rect(canvas, ix1, bar_y1, ix2, bar_y2, bar_color, alpha=0.75)

        # 計測ラインの基準水平線
        cv2.line(canvas, (0, row_y), (w - 1, row_y), _COLOR_LIGHT_GRAY, 1, cv2.LINE_AA)

        # 画面内に収まる全範囲の整数 cm 目盛を描画
        v_left = x_to_offset_cm(0.0, self.ref_x, self.px_per_cm)
        v_right = x_to_offset_cm(float(w - 1), self.ref_x, self.px_per_cm)
        cm_min = math.ceil(min(v_left, v_right))
        cm_max = math.floor(max(v_left, v_right))

        # 5cm ラベルが密集して重なる極小縮尺のみラベル間隔を自動で間引く
        label_step = 5
        while label_step * self.px_per_cm < 36.0 and label_step < 100:
            label_step *= 2

        label_y = row_y + 23
        can_draw_label_y = label_y <= h - 4
        for cm in range(cm_min, cm_max + 1):
            x = int(round(self.offset_to_x(float(cm))))
            if x < 0 or x >= w:
                continue

            if cm == 0:
                # 0 目盛を強調
                cv2.line(
                    canvas,
                    (x, max(0, row_y - 14)),
                    (x, min(h - 1, row_y + 12)),
                    _COLOR_CYAN,
                    2,
                    cv2.LINE_AA,
                )
                txt = "0"
                (tw, _), _ = cv2.getTextSize(txt, _FONT, 0.48, 2)
                tx = x - tw // 2
                if can_draw_label_y and 4 <= tx and tx + tw <= w - 4:
                    _put_text_outlined(
                        canvas, txt, (tx, label_y), 0.48, _COLOR_CYAN, thickness=2
                    )
            elif cm % 5 == 0:
                # 5cm ごとの長い目盛と数値ラベル
                cv2.line(
                    canvas,
                    (x, max(0, row_y - 10)),
                    (x, min(h - 1, row_y + 10)),
                    _COLOR_WHITE,
                    2,
                    cv2.LINE_AA,
                )
                if cm % label_step == 0:
                    txt = f"{cm:+d}"
                    (tw, _), _ = cv2.getTextSize(txt, _FONT, 0.42, 1)
                    tx = x - tw // 2
                    if can_draw_label_y and 4 <= tx and tx + tw <= w - 4:
                        _put_text_outlined(
                            canvas,
                            txt,
                            (tx, label_y),
                            0.42,
                            _COLOR_WHITE,
                            thickness=1,
                        )
            else:
                # 1cm ごとの短い目盛
                if self.px_per_cm >= 4.0:
                    cv2.line(
                        canvas,
                        (x, max(0, row_y - 5)),
                        (x, min(h - 1, row_y + 5)),
                        _COLOR_LIGHT_GRAY,
                        1,
                        cv2.LINE_AA,
                    )

        # bins_tire の非ゼロ境界値に対応する区分マーカーとラベル（"+1T", "-2T" 等）
        # 縦線は帯の上側（目盛より上）のみに描き、下側の数値ラベル領域には描かない
        marker_top = max(0, row_y - 34)
        marker_bot = min(h - 1, row_y - 12)
        marker_label_y = max(14, marker_top - 4)
        for b in self.bins_tire:
            if abs(b) < 1e-12:
                continue
            bx = int(round(self.offset_to_x(b * self.tire_width_cm)))
            if bx < 0 or bx >= w:
                continue
            m_color = self._boundary_color(b)
            if marker_bot > marker_top:
                cv2.line(
                    canvas,
                    (bx, marker_top),
                    (bx, marker_bot),
                    _COLOR_BLACK,
                    4,
                    cv2.LINE_AA,
                )
                cv2.line(
                    canvas,
                    (bx, marker_top),
                    (bx, marker_bot),
                    m_color,
                    2,
                    cv2.LINE_AA,
                )

            tag = f"{_format_signed_number(b)}T"
            (tw, _), _ = cv2.getTextSize(tag, _FONT, 0.48, 2)
            tx = max(2, min(w - tw - 2, bx - tw // 2))
            _put_text_outlined(
                canvas, tag, (tx, marker_label_y), 0.48, m_color, thickness=2
            )

    def _draw_offset_label(
        self,
        canvas: np.ndarray,
        label: str,
        anchor_x: int,
        row_y: int,
        font_scale: float,
        thickness: int,
        color: tuple[int, int, int],
        alpha: float,
        pad_x: int,
        pad_y: int,
    ) -> None:
        """角丸の半透明黒背景付きでズレ量ラベルを描画する（画面端クリップあり）。"""
        h, w = canvas.shape[:2]
        (tw, th), baseline = cv2.getTextSize(label, _FONT, font_scale, thickness)
        margin = 8
        min_tx = margin + pad_x
        max_tx = max(min_tx, w - margin - pad_x - tw)
        tx = max(min_tx, min(max_tx, anchor_x - tw // 2))

        bot_pad = max(pad_y, baseline + 2)
        if row_y + 54 + bot_pad < h:
            label_y = row_y + 54
        else:
            label_y = max(th + pad_y + 4, row_y - 60)

        _blend_rounded_rect(
            canvas,
            tx - pad_x,
            label_y - th - pad_y,
            tx + tw + pad_x,
            label_y + bot_pad,
            _COLOR_BLACK,
            alpha=alpha,
            radius=6,
        )
        _put_text_outlined(
            canvas,
            label,
            (tx, label_y),
            font_scale,
            color,
            thickness=thickness,
        )

    def _draw_offset_arrow(
        self,
        canvas: np.ndarray,
        is_detected: bool,
        x_line: float | None,
        offset_cm: float | None,
        offset_tire: float | None,
    ) -> None:
        """計測ライン上のズレ矢印と数値ラベル（または LOST 時の直前値薄表示）を描画する。"""
        h, w = canvas.shape[:2]
        row_y = int(round(self.measure_row_y))
        if row_y < 0 or row_y >= h:
            return

        if is_detected and x_line is not None and offset_cm is not None and offset_tire is not None:
            zone_color = self._zone_color(offset_tire)
            x0 = int(max(2, min(w - 3, round(self.ref_x))))
            x1 = int(max(2, min(w - 3, round(x_line))))
            dist = abs(x1 - x0)

            if dist >= 6:
                tip_len = min(0.42, 14.0 / float(dist))
                cv2.arrowedLine(
                    canvas,
                    (x0, row_y),
                    (x1, row_y),
                    _COLOR_BLACK,
                    5,
                    cv2.LINE_AA,
                    tipLength=tip_len,
                )
                cv2.arrowedLine(
                    canvas,
                    (x0, row_y),
                    (x1, row_y),
                    zone_color,
                    3,
                    cv2.LINE_AA,
                    tipLength=tip_len,
                )

            # 計測ライン上の白線中心マーカー
            cv2.circle(canvas, (x1, row_y), 7, _COLOR_BLACK, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x1, row_y), 5, zone_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (x1, row_y), 7, _COLOR_WHITE, 1, cv2.LINE_AA)

            # ズレ量ラベル（例: "+3.2 cm / +0.32 T"）を矢印先端（白線側）付近に描画
            label = f"{offset_cm:+.1f} cm / {offset_tire:+.2f} T"
            self._draw_offset_label(
                canvas,
                label=label,
                anchor_x=x1,
                row_y=row_y,
                font_scale=0.75,
                thickness=3,
                color=zone_color,
                alpha=0.68,
                pad_x=10,
                pad_y=7,
            )
            return

        # 未検出フレーム: 直前の有効値がある場合のみ控えめに薄く表示
        if (
            self._last_valid_offset_cm is not None
            and self._last_valid_offset_tire is not None
        ):
            label = (
                f"last: {self._last_valid_offset_cm:+.1f} cm / "
                f"{self._last_valid_offset_tire:+.2f} T"
            )
            self._draw_offset_label(
                canvas,
                label=label,
                anchor_x=int(round(self.ref_x)),
                row_y=row_y,
                font_scale=0.56,
                thickness=2,
                color=_COLOR_MUTED_GRAY,
                alpha=0.55,
                pad_x=8,
                pad_y=5,
            )

    def _draw_status_panel(
        self,
        canvas: np.ndarray,
        time_s: float,
        frame_idx: int,
        section_label: str,
        angle_deg: float | None,
        confidence: float,
        is_detected: bool,
        reject_reason: str = "",
    ) -> None:
        """左上の状態パネル（時刻・フレーム・区間・角度・信頼度・LOST / REJECTED 表示）を描画する。"""
        h, w = canvas.shape[:2]

        angle_str = (
            f"{angle_deg:+.1f} deg (approx)"
            if (is_detected and angle_deg is not None)
            else "-- deg (approx)"
        )
        lines = [
            f"t={time_s:.2f} s  frame={frame_idx}",
            f"section: {section_label}",
            f"angle: {angle_str}",
            f"conf: {confidence:.2f}",
        ]

        font_scale = 0.55
        line_step = 24
        pad_x = 12
        pad_y = 10

        max_tw = 0
        for txt in lines:
            (tw, _), _ = cv2.getTextSize(txt, _FONT, font_scale, 1)
            if tw > max_tw:
                max_tw = tw

        status_text = ""
        status_scale = 1.25
        status_thickness = 3
        status_outline = 3
        status_color = _COLOR_RED
        if not is_detected:
            if reject_reason:
                status_text = f"REJECTED ({reject_reason})"
                status_scale = 0.80
                status_thickness = 2
                status_outline = 2
                status_color = _COLOR_YELLOW
            else:
                status_text = "LOST"
            (stw, _), _ = cv2.getTextSize(
                status_text, _FONT, status_scale, status_thickness
            )
            if stw > max_tw:
                max_tw = stw

        x1, y1 = 12, 12
        box_w = min(w - 24, max(280, max_tw + pad_x * 2))
        box_h = pad_y * 2 + line_step * len(lines)
        if not is_detected:
            box_h += 44
        x2 = min(w - 1, x1 + box_w)
        y2 = min(h - 1, y1 + box_h)

        _blend_rect(canvas, x1, y1, x2, y2, _COLOR_BLACK, alpha=0.58)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (110, 110, 110), 1)

        for idx, txt in enumerate(lines):
            ty = y1 + pad_y + 16 + idx * line_step
            if ty < h - 2:
                _put_text_outlined(
                    canvas, txt, (x1 + pad_x, ty), font_scale, _COLOR_WHITE, thickness=1
                )

        if not is_detected and status_text:
            lost_y = y1 + pad_y + line_step * len(lines) + 32
            if lost_y < h - 4:
                _put_text_outlined(
                    canvas,
                    status_text,
                    (x1 + pad_x, lost_y),
                    status_scale,
                    status_color,
                    thickness=status_thickness,
                    outline_extra=status_outline,
                )

    def _update_history(
        self,
        time_s: float,
        is_detected: bool,
        offset_cm: float | None,
        offset_cm_smooth: float | None,
    ) -> float | None:
        """ミニグラフ用の履歴を更新し、現在フレームのプロット値 [cm] を返す。"""
        raw_val = offset_cm if (is_detected and offset_cm is not None) else None
        self._smooth_buf.append(raw_val)

        if not is_detected or raw_val is None:
            plot_val: float | None = None
        elif offset_cm_smooth is not None:
            plot_val = offset_cm_smooth
        else:
            # 単一パス時の近似: 過去のみの中央値（窓幅 = detection.smooth_window）
            valid_vals = [v for v in self._smooth_buf if v is not None]
            plot_val = float(np.median(valid_vals)) if valid_vals else None

        self._history.append((time_s, plot_val))

        cutoff = time_s - (self._graph_window_s + 1.0)
        while len(self._history) > 2 and self._history[0][0] < cutoff:
            self._history.popleft()

        return plot_val

    def _draw_minigraph(
        self,
        canvas: np.ndarray,
        time_s: float,
        current_val: float | None,
        reject_reason: str = "",
    ) -> None:
        """右下に直近 5 秒の横ズレ推移ミニグラフ（約 360x140px）を描画する。"""
        h, w = canvas.shape[:2]
        graph_w = min(360, max(140, w - 28))
        graph_h = min(140, max(70, h - 28))

        x2 = w - 14
        y2 = h - 14
        x1 = max(14, x2 - graph_w)
        y1 = max(14, y2 - graph_h)
        if x2 - x1 < 80 or y2 - y1 < 50:
            return

        _blend_rect(canvas, x1, y1, x2, y2, _COLOR_BLACK, alpha=0.60)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (120, 120, 120), 1)

        # ヘッダ文字列
        header_y = y1 + 15
        _put_text_outlined(
            canvas,
            "offset (last 5s)",
            (x1 + 8, header_y),
            0.40,
            _COLOR_LIGHT_GRAY,
            thickness=1,
        )
        if current_val is not None:
            val_txt = f"{current_val:+.1f} cm"
            val_color = self._zone_color(current_val / self.tire_width_cm)
        elif reject_reason:
            val_txt = f"REJECTED ({reject_reason})"
            val_color = _COLOR_YELLOW
        else:
            val_txt = "LOST"
            val_color = _COLOR_RED
        (vtw, _), _ = cv2.getTextSize(val_txt, _FONT, 0.42, 1)
        _put_text_outlined(
            canvas,
            val_txt,
            (x2 - vtw - 8, header_y),
            0.42,
            val_color,
            thickness=1,
        )

        # プロット領域
        px1 = x1 + 38
        py1 = y1 + 22
        px2 = x2 - 10
        py2 = y2 - 10
        pw = px2 - px1
        ph = py2 - py1
        if pw <= 10 or ph <= 10:
            return

        max_abs_bin = max((abs(b) for b in self.bins_tire if abs(b) > 1e-12), default=2.0)
        y_limit_cm = (max_abs_bin + 0.5) * self.tire_width_cm
        py_mid = 0.5 * (py1 + py2)
        half_ph = 0.5 * ph

        def _val_to_gy(val_cm: float) -> int:
            clamped = max(-y_limit_cm, min(y_limit_cm, val_cm))
            return int(round(py_mid - (clamped / y_limit_cm) * half_ph))

        # 0 ラインと bins_tire 各境界（デフォルト ±1T, ±2T）の横線
        gy0 = _val_to_gy(0.0)
        cv2.line(canvas, (px1, gy0), (px2, gy0), (170, 210, 210), 1)
        _put_text_outlined(
            canvas, "0", (x1 + 20, gy0 + 4), 0.36, _COLOR_LIGHT_GRAY, thickness=1
        )

        last_label_y_pos: list[int] = [gy0]
        for b in self.bins_tire:
            if abs(b) < 1e-12:
                continue
            gy = _val_to_gy(b * self.tire_width_cm)
            line_col = _scale_color(self._boundary_color(b), 0.65)
            cv2.line(canvas, (px1, gy), (px2, gy), line_col, 1)

            # ラベル同士が重ならない場合のみ軸ラベルを描画
            if all(abs(gy - ly) >= 12 for ly in last_label_y_pos):
                tag = f"{_format_signed_number(b)}T"
                _put_text_outlined(
                    canvas,
                    tag,
                    (x1 + 5, gy + 4),
                    0.35,
                    self._boundary_color(b),
                    thickness=1,
                )
                last_label_y_pos.append(gy)

        # 時系列の折れ線（未検出区間は線が途切れる）
        t_min = time_s - self._graph_window_s
        t_span = self._graph_window_s

        def _t_to_gx(t_val: float) -> int:
            ratio = (t_val - t_min) / t_span
            return int(round(px1 + max(0.0, min(1.0, ratio)) * pw))

        hist = list(self._history)
        for i in range(1, len(hist)):
            t0, v0 = hist[i - 1]
            t1, v1 = hist[i]
            if v0 is None or v1 is None:
                continue
            if t1 < t_min or t0 > time_s:
                continue

            # 左端（t_min）を跨ぐ線分は境界で線形補間してクリップする
            draw_t0, draw_v0 = t0, v0
            if draw_t0 < t_min and t1 > draw_t0:
                alpha = (t_min - draw_t0) / (t1 - draw_t0)
                draw_t0 = t_min
                draw_v0 = v0 + alpha * (v1 - v0)

            p0 = (_t_to_gx(draw_t0), _val_to_gy(draw_v0))
            p1 = (_t_to_gx(t1), _val_to_gy(v1))
            seg_color = self._zone_color(v1 / self.tire_width_cm)
            cv2.line(canvas, p0, p1, seg_color, 2, cv2.LINE_AA)

        # 現在値の強調点
        if current_val is not None:
            now_pt = (_t_to_gx(time_s), _val_to_gy(current_val))
            dot_color = self._zone_color(current_val / self.tire_width_cm)
            cv2.circle(canvas, now_pt, 5, _COLOR_WHITE, -1, cv2.LINE_AA)
            cv2.circle(canvas, now_pt, 4, dot_color, -1, cv2.LINE_AA)

    def render(
        self,
        frame_bgr: np.ndarray,
        result: LineResult,
        meas: dict[str, float | None],
        row: dict[str, Any],
    ) -> np.ndarray:
        """1 フレーム分の HUD を合成して返す。

        元の ``frame_bgr`` は変更せず、新しい BGR 画像を返す。

        Args:
            frame_bgr: 入力 BGR フレーム。
            result: :func:`kickline.detect.detect_line` の検出結果。
            meas: :func:`kickline.detect.measure` の計測辞書。
            row: ``frames_df`` の 1 行相当の辞書（``time_s``, ``frame``, ``section``,
                ``offset_cm``, ``offset_cm_smooth``, ``confidence``, ``detected``,
                および任意の ``reject_reason``）。

        Returns:
            HUD を重畳した BGR 画像（``calibration.image_size`` 解像度）。
        """
        canvas = self._prepare_canvas(frame_bgr)

        frame_idx = int(row.get("frame", 0))
        time_s = _to_finite_float(row.get("time_s"))
        if time_s is None:
            time_s = frame_idx / self.fps

        row_detected = row.get("detected")
        if row_detected is not None:
            is_detected = bool(row_detected) and bool(result.ok)
        else:
            is_detected = bool(result.ok)

        offset_cm = _to_finite_float(row.get("offset_cm"))
        if offset_cm is None and is_detected:
            offset_cm = _to_finite_float(meas.get("offset_cm"))

        offset_tire = _to_finite_float(row.get("offset_tire"))
        if offset_tire is None and is_detected:
            offset_tire = _to_finite_float(meas.get("offset_tire"))
        if offset_tire is None and offset_cm is not None:
            offset_tire = offset_cm / self.tire_width_cm

        angle_deg = _to_finite_float(row.get("angle_deg"))
        if angle_deg is None and is_detected:
            angle_deg = _to_finite_float(meas.get("angle_deg"))

        confidence = _to_finite_float(row.get("confidence"))
        if confidence is None:
            confidence = float(result.confidence)

        offset_cm_smooth = _to_finite_float(row.get("offset_cm_smooth"))

        x_line = result.x_at_row
        if x_line is None and offset_cm is not None:
            x_line = self.offset_to_x(offset_cm)

        if offset_cm is None or offset_tire is None:
            is_detected = False

        if is_detected:
            self._last_valid_offset_cm = offset_cm
            self._last_valid_offset_tire = offset_tire

        section_label = self._format_section_label(row.get("section", ""))

        raw_reason = row.get("reject_reason", "")
        if raw_reason is None or (
            isinstance(raw_reason, float) and not math.isfinite(raw_reason)
        ):
            reject_reason = ""
        else:
            reason_str = str(raw_reason).strip()
            reject_reason = reason_str if _is_printable_ascii(reason_str) else ""
        active_reject_reason = reject_reason if not is_detected else ""

        # レイヤー順に描画（基準線・白線 → 定規・区分マーカー → ズレ矢印 → 状態パネル → ミニグラフ）
        self._draw_centerlines(canvas, result, is_detected)
        self._draw_ruler_and_markers(canvas)
        self._draw_offset_arrow(canvas, is_detected, x_line, offset_cm, offset_tire)
        self._draw_status_panel(
            canvas,
            time_s=time_s,
            frame_idx=frame_idx,
            section_label=section_label,
            angle_deg=angle_deg,
            confidence=confidence,
            is_detected=is_detected,
            reject_reason=active_reject_reason,
        )
        current_plot_val = self._update_history(
            time_s=time_s,
            is_detected=is_detected,
            offset_cm=offset_cm,
            offset_cm_smooth=offset_cm_smooth,
        )
        self._draw_minigraph(
            canvas,
            time_s=time_s,
            current_val=current_plot_val,
            reject_reason=active_reject_reason,
        )

        return canvas
