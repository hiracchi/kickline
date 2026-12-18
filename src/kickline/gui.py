"""kickline デスクトップ GUI（Tkinter / ttk）モジュール。"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
import copy
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any

import cv2
import numpy as np
import pandas as pd

from kickline.api import AnalysisCancelled, run_analyze, run_calibration
from kickline.config import DEFAULT_CONFIG, load_config, save_config
from kickline.io_utils import resolve_path
from kickline.report import bin_labels

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD  # type: ignore[import-not-found]
except Exception:
    DND_FILES = None
    TkinterDnD = None

__all__ = [
    "CalibrationResultDialog",
    "KicklineApp",
    "apply_gui_settings_to_config",
    "bgr_to_photoimage",
    "find_default_companion_files",
    "format_sections_text",
    "launch_gui",
    "open_path_with_os",
    "parse_sections_text",
]

_IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
)
_VIDEO_EXTENSIONS: frozenset[str] = frozenset(
    {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".webm"}
)
_GENERATED_IMAGE_NAMES: frozenset[str] = frozenset(
    {
        "calib_tape.png",
        "calib_body.png",
        "offset_timeseries.png",
        "offset_histogram.png",
    }
)
_REF_KEYWORDS: tuple[str, ...] = ("寸法", "基準", "calib", "scale", "tape")


def _hide_console_if_launched_standalone() -> None:
    """Windows で exe のダブルクリック等により単独起動されたコンソールを隠す。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        process_ids = (ctypes.c_uint32 * 4)()
        count = kernel32.GetConsoleProcessList(process_ids, len(process_ids))
        if count == 1:
            kernel32.FreeConsole()
    except Exception:
        pass


def parse_sections_text(text: str) -> list[dict[str, Any]]:
    """複数行の区間指定テキストを ``section.manual`` 形式の辞書リストへ変換する。

    1 行 1 区間で ``名前,開始秒,終了秒`` の形式を想定する（空行は無視）。

    Args:
        text: GUI の区間テキスト欄の文字列。

    Returns:
        ``[{"name": str, "start_s": float, "end_s": float}, ...]`` のリスト。

    Raises:
        ValueError: 区間が 1 件もない、書式が不正、時刻が有限な非負数値でない、
            または ``start_s >= end_s`` の場合。
    """
    sections: list[dict[str, Any]] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue

        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 3:
            raise ValueError(
                f"{lineno} 行目の書式が不正です（名前,開始秒,終了秒 の形式で入力してください）: {line}"
            )

        name, start_raw, end_raw = parts
        if not name:
            raise ValueError(f"{lineno} 行目の区間名が空です。")

        try:
            start_s = float(start_raw)
            end_s = float(end_raw)
        except ValueError as exc:
            raise ValueError(
                f"{lineno} 行目の開始秒・終了秒を数値として解釈できませんでした: {line}"
            ) from exc

        if not (math.isfinite(start_s) and math.isfinite(end_s)):
            raise ValueError(f"{lineno} 行目の時刻には有限な数値を指定してください。")
        if start_s < 0.0 or end_s < 0.0:
            raise ValueError(f"{lineno} 行目の時刻には 0 以上の数値を指定してください。")
        if start_s >= end_s:
            raise ValueError(
                f"{lineno} 行目の開始秒は終了秒より小さくしてください"
                f"（開始={start_s}, 終了={end_s}）。"
            )

        sections.append(
            {
                "name": name,
                "start_s": float(start_s),
                "end_s": float(end_s),
            }
        )

    if not sections:
        raise ValueError("区間を 1 行以上入力してください（例: スタート〜POINT1,3.0,20.5）。")

    return sections


def format_sections_text(manual_sections: Sequence[dict[str, Any]]) -> str:
    """``section.manual`` の辞書リストを GUI の区間テキスト欄用文字列へ整形する。"""
    lines: list[str] = []
    for item in manual_sections:
        if not isinstance(item, dict):
            continue
        if "name" not in item or "start_s" not in item or "end_s" not in item:
            continue
        lines.append(f"{item['name']},{item['start_s']},{item['end_s']}")
    return "\n".join(lines)


def apply_gui_settings_to_config(
    cfg: dict[str, Any],
    *,
    tire_width_cm: float,
    section_mode: str,
    manual_sections: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """GUI のタイヤ幅と区間設定を既存設定辞書へ書き戻した新しい辞書を返す。

    入力辞書 ``cfg`` は変更せず、``calibration`` など他のキーをすべて保持する。

    Args:
        cfg: 元の設定辞書。
        tire_width_cm: タイヤ幅 [cm]（正の有限値）。
        section_mode: 区間モード（``"whole"`` または ``"manual"``）。
        manual_sections: ``section_mode == "manual"`` のときに設定する区間リスト。

    Returns:
        設定を反映した新しい設定辞書。

    Raises:
        ValueError: ``tire_width_cm`` または ``section_mode`` が不正な場合。
    """
    tire_val = float(tire_width_cm)
    if not math.isfinite(tire_val) or tire_val <= 0.0:
        raise ValueError("タイヤ幅 [cm] には 0 より大きい数値を指定してください。")

    if section_mode not in ("whole", "manual"):
        raise ValueError(
            f"区間モードは 'whole' または 'manual' である必要があります: {section_mode!r}"
        )

    updated = copy.deepcopy(cfg)
    updated["tire_width_cm"] = tire_val

    sec_cfg = updated.get("section")
    if not isinstance(sec_cfg, dict):
        sec_cfg = {}
        updated["section"] = sec_cfg

    sec_cfg["mode"] = section_mode
    if section_mode == "manual":
        sec_cfg["manual"] = copy.deepcopy(list(manual_sections or []))
    elif manual_sections is not None:
        sec_cfg["manual"] = copy.deepcopy(list(manual_sections))
    else:
        sec_cfg.setdefault("manual", [])

    return updated


def find_default_companion_files(
    video_path: str | os.PathLike[str],
) -> tuple[Path | None, Path]:
    """走行動画と同じフォルダから寸法基準ファイル（動画または画像）と config.json の候補を探す。

    スクリーンショット画像は動画プレーヤー画面のキャプチャによりカメラの実フレームより縮尺が
    約 0.5% ずれるため、実フレームを取得できるキーワード付き動画（走行動画自身は除く）→
    キーワード付き画像 → その他の画像 の順で優先する。
    """
    vpath = Path(video_path)
    parent = vpath.parent
    config_candidate = parent / "config.json"

    if not parent.is_dir():
        return None, config_candidate

    preferred_images: list[Path] = []
    other_images: list[Path] = []
    preferred_videos: list[Path] = []

    try:
        entries = sorted(parent.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return None, config_candidate

    for entry in entries:
        if not entry.is_file():
            continue
        lower_name = entry.name.lower()
        if lower_name in _GENERATED_IMAGE_NAMES:
            continue

        suffix = entry.suffix.lower()
        has_kw = any(kw in lower_name for kw in _REF_KEYWORDS)
        if suffix in _IMAGE_EXTENSIONS:
            if has_kw:
                preferred_images.append(entry)
            else:
                other_images.append(entry)
        elif suffix in _VIDEO_EXTENSIONS and entry.name != vpath.name and has_kw:
            preferred_videos.append(entry)

    image_candidate: Path | None = None
    if preferred_videos:
        image_candidate = preferred_videos[0]
    elif preferred_images:
        image_candidate = preferred_images[0]
    elif other_images:
        image_candidate = other_images[0]

    return image_candidate, config_candidate


def open_path_with_os(path: str | os.PathLike[str]) -> None:
    """OS の既定アプリまたはファイルマネージャでファイル・フォルダを開く。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"開く対象が見つかりません: {p}")

    if sys.platform == "win32":
        os.startfile(str(p))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


def bgr_to_photoimage(
    img_bgr: np.ndarray,
    *,
    master: tk.Misc | None = None,
    max_width: int = 860,
    max_height: int = 460,
) -> tuple[tk.PhotoImage, float]:
    """OpenCV の BGR 画像を縮小し Pillow を使わず ``tk.PhotoImage`` へ変換する。

    Returns:
        ``(photo_image, scale)`` のタプル。``scale`` は表示サイズ / 元画像サイズ。
    """
    h, w = img_bgr.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("空の画像は表示できません。")

    scale = min(1.0, float(max_width) / float(w), float(max_height) / float(h))
    if scale < 1.0:
        disp_w = max(1, int(round(w * scale)))
        disp_h = max(1, int(round(h * scale)))
        resized = cv2.resize(img_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    else:
        resized = img_bgr

    ok, buf = cv2.imencode(".png", resized)
    if not ok:
        raise RuntimeError("プレビュー画像の PNG エンコードに失敗しました。")

    b64_data = base64.b64encode(buf.tobytes()).decode("ascii")
    photo = tk.PhotoImage(master=master, data=b64_data)
    return photo, scale


class CalibrationResultDialog(tk.Toplevel):
    """キャリブレーション結果の確認および手動修正を行うサブウィンドウ。"""

    def __init__(
        self,
        master: tk.Misc,
        result: dict[str, Any],
        *,
        image_path: Path,
        video_path: Path,
        config_path: Path,
        on_accepted: Callable[[dict[str, Any]], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title("キャリブレーション結果の確認")
        self.resizable(True, True)

        self._result = result
        self._image_path = image_path
        self._video_path = video_path
        self._config_path = config_path
        self._on_accepted = on_accepted
        self._on_log = on_log

        self._edit_mode = False
        self._recalculating = False
        self._recalc_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._poll_after_id: str | None = None

        self._tape_photo: tk.PhotoImage | None = None
        self._body_photo: tk.PhotoImage | None = None
        self._tape_disp_scale = 1.0
        self._body_disp_scale = 1.0

        # 手動修正用の状態
        self._tape_points: list[tuple[float, float]] = []
        self._last_manual_tape: tuple[float, float, float, float, float, float] | None = None
        self._manual_ref_x: float | None = None
        self._last_manual_ref_x: float | None = None
        self._body_modified = False

        self.summary_var = tk.StringVar(self)
        self.status_var = tk.StringVar(self, value="")
        self.tape_pts_var = tk.StringVar(self, value="選択点: 未選択（画像上の 2 点をクリック）")
        self.cm1_var = tk.StringVar(self, value="30")
        self.cm2_var = tk.StringVar(self, value="70")
        self.body_ref_var = tk.StringVar(self, value="車体基準 x: 自動推定")

        self._build_ui()
        self._refresh_display()

        self.transient(master)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        container = ttk.Frame(self, padding=10)
        container.pack(fill="both", expand=True)

        # 数値サマリー
        info_frame = ttk.LabelFrame(container, text="計測値", padding=8)
        info_frame.pack(fill="x", pady=(0, 8))
        ttk.Label(info_frame, textvariable=self.summary_var, justify="left").pack(
            anchor="w"
        )

        # 画像プレビュー（タブ）
        self.notebook = ttk.Notebook(container)
        self.notebook.pack(fill="both", expand=True)

        # タブ 1: 巻尺
        tape_tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tape_tab, text="巻尺")

        self.tape_canvas = tk.Canvas(
            tape_tab,
            background="#222222",
            highlightthickness=0,
        )
        self.tape_canvas.pack(anchor="center")
        self.tape_canvas.bind("<Button-1>", self._on_tape_canvas_click)

        self.tape_edit_frame = ttk.Frame(tape_tab, padding=(0, 6, 0, 0))
        self.tape_edit_frame.pack(fill="x")
        ttk.Label(
            self.tape_edit_frame,
            text="手動修正: 巻尺画像上を 2 回クリックし、各点の目盛値 [cm] を入力してください。",
        ).grid(row=0, column=0, columnspan=6, sticky="w")
        ttk.Label(self.tape_edit_frame, textvariable=self.tape_pts_var).grid(
            row=1, column=0, columnspan=6, sticky="w", pady=(2, 4)
        )
        ttk.Label(self.tape_edit_frame, text="点1 [cm]:").grid(
            row=2, column=0, sticky="w", padx=(0, 4)
        )
        self.cm1_entry = ttk.Entry(
            self.tape_edit_frame, textvariable=self.cm1_var, width=8, state="disabled"
        )
        self.cm1_entry.grid(row=2, column=1, sticky="w", padx=(0, 12))
        ttk.Label(self.tape_edit_frame, text="点2 [cm]:").grid(
            row=2, column=2, sticky="w", padx=(0, 4)
        )
        self.cm2_entry = ttk.Entry(
            self.tape_edit_frame, textvariable=self.cm2_var, width=8, state="disabled"
        )
        self.cm2_entry.grid(row=2, column=3, sticky="w", padx=(0, 12))
        self.clear_pts_button = ttk.Button(
            self.tape_edit_frame,
            text="選択クリア",
            command=self._clear_tape_points,
            state="disabled",
        )
        self.clear_pts_button.grid(row=2, column=4, sticky="w")

        # タブ 2: 車体中心線
        body_tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(body_tab, text="車体中心線")

        self.body_canvas = tk.Canvas(
            body_tab,
            background="#222222",
            highlightthickness=0,
        )
        self.body_canvas.pack(anchor="center")
        self.body_canvas.bind("<Button-1>", self._on_body_canvas_click)

        self.body_edit_frame = ttk.Frame(body_tab, padding=(0, 6, 0, 0))
        self.body_edit_frame.pack(fill="x")
        ttk.Label(
            self.body_edit_frame,
            text="手動修正: 車体の中心位置をクリックすると基準 x（縦線）を設定できます。",
        ).pack(anchor="w")
        ttk.Label(self.body_edit_frame, textvariable=self.body_ref_var).pack(
            anchor="w", pady=(2, 0)
        )

        # 下部ボタン行
        bottom_frame = ttk.Frame(container, padding=(0, 8, 0, 0))
        bottom_frame.pack(fill="x")

        ttk.Label(bottom_frame, textvariable=self.status_var).pack(side="left")

        self.recalc_button = ttk.Button(
            bottom_frame,
            text="再計算",
            command=self._start_recalculate,
            state="disabled",
        )
        self.recalc_button.pack(side="right", padx=(6, 0))

        self.edit_button = ttk.Button(
            bottom_frame,
            text="手動で修正",
            command=self._enter_edit_mode,
        )
        self.edit_button.pack(side="right", padx=(6, 0))

        self.accept_button = ttk.Button(
            bottom_frame,
            text="この結果を採用",
            command=self._accept_and_close,
        )
        self.accept_button.pack(side="right")

    def _refresh_display(self) -> None:
        """現在のキャリブレーション結果を数値欄と両タブのキャンバスへ反映する。"""
        res = self._result
        tape_info = res["tape"]
        if tape_info["method"] == "manual" or tape_info["confidence"] is None:
            tape_str = "手動指定"
        else:
            tape_str = (
                f"{tape_info['method']}（ラベル数: {tape_info['n_marks']}、"
                f"信頼度: {float(tape_info['confidence']):.2f}）"
            )

        spread = res.get("spread_px")
        spread_str = f"{float(spread):.2f} px" if spread is not None else "なし"
        self.summary_var.set(
            f"縮尺: {res['px_per_cm']:.3f} px/cm    "
            f"計測ライン (y): {res['measure_row_y']:.1f} px    "
            f"車体基準 (ref_x): {res['ref_x']:.1f} px\n"
            f"巻尺検出: {tape_str}    車体中点のばらつき: {spread_str}"
        )

        tape_img = res["ref_image"] if self._edit_mode else res["tape_preview_image"]
        body_img = (
            res["body_base_image"] if self._edit_mode else res["body_preview_image"]
        )

        self._tape_photo, self._tape_disp_scale = bgr_to_photoimage(
            tape_img, master=self
        )
        self.tape_canvas.config(
            width=self._tape_photo.width(), height=self._tape_photo.height()
        )
        self.tape_canvas.delete("all")
        self.tape_canvas.create_image(
            0, 0, anchor="nw", image=self._tape_photo, tags="bg"
        )
        if self._edit_mode:
            self._redraw_tape_markers()

        self._body_photo, self._body_disp_scale = bgr_to_photoimage(
            body_img, master=self
        )
        self.body_canvas.config(
            width=self._body_photo.width(), height=self._body_photo.height()
        )
        self.body_canvas.delete("all")
        self.body_canvas.create_image(
            0, 0, anchor="nw", image=self._body_photo, tags="bg"
        )
        if self._edit_mode:
            self._redraw_body_overlay()

    def _enter_edit_mode(self) -> None:
        """手動修正モードに切り替え、キャンバスクリックと入力欄を有効化する。"""
        if self._recalculating:
            return
        self._edit_mode = True
        self._tape_points.clear()
        self._manual_ref_x = float(self._result["ref_x"])
        self._body_modified = False

        self.tape_pts_var.set("選択点: 未選択（画像上の 2 点をクリック）")
        self.body_ref_var.set(f"現在の基準 x: {self._manual_ref_x:.1f} px（クリックで変更）")
        self.cm1_entry.config(state="normal")
        self.cm2_entry.config(state="normal")
        self.clear_pts_button.config(state="normal")
        self.recalc_button.config(state="normal")
        self.edit_button.config(state="disabled")
        self.status_var.set("手動修正モード: 画像をクリックして調整し「再計算」を押してください")
        self._refresh_display()

    def _clear_tape_points(self) -> None:
        """巻尺タブでクリックした 2 点をリセットする。"""
        self._tape_points.clear()
        self.tape_pts_var.set("選択点: 未選択（画像上の 2 点をクリック）")
        self._redraw_tape_markers()

    def _on_tape_canvas_click(self, event: tk.Event[Any]) -> None:
        """巻尺タブのクリック座標を元画像座標へ変換して記録する。"""
        if not self._edit_mode or self._recalculating:
            return
        img_w, img_h = self._result["ref_image_size"]
        orig_x = float(
            np.clip(float(event.x) / self._tape_disp_scale, 0.0, float(img_w - 1))
        )
        orig_y = float(
            np.clip(float(event.y) / self._tape_disp_scale, 0.0, float(img_h - 1))
        )

        if len(self._tape_points) >= 2:
            self._tape_points.clear()
        self._tape_points.append((orig_x, orig_y))

        if len(self._tape_points) == 1:
            p1 = self._tape_points[0]
            self.tape_pts_var.set(
                f"選択点: P1=({p1[0]:.1f}, {p1[1]:.1f})（2 点目をクリック）"
            )
        else:
            p1, p2 = self._tape_points
            self.tape_pts_var.set(
                f"選択点: P1=({p1[0]:.1f}, {p1[1]:.1f}), P2=({p2[0]:.1f}, {p2[1]:.1f})"
            )
        self._redraw_tape_markers()

    def _redraw_tape_markers(self) -> None:
        """巻尺キャンバス上に選択済み 2 点と補助線を描画する。"""
        self.tape_canvas.delete("overlay")
        scale = self._tape_disp_scale
        disp_pts = [(x * scale, y * scale) for x, y in self._tape_points]
        if len(disp_pts) == 2:
            self.tape_canvas.create_line(
                disp_pts[0][0],
                disp_pts[0][1],
                disp_pts[1][0],
                disp_pts[1][1],
                fill="#00FF00",
                width=2,
                tags="overlay",
            )
        for idx, (dx, dy) in enumerate(disp_pts):
            color = "#00FF00" if idx == 0 else "#FF4444"
            r = 6
            self.tape_canvas.create_oval(
                dx - r,
                dy - r,
                dx + r,
                dy + r,
                fill=color,
                outline="#FFFFFF",
                width=2,
                tags="overlay",
            )
            self.tape_canvas.create_text(
                dx + 12,
                max(14.0, dy - 12),
                text=f"P{idx + 1}",
                fill=color,
                anchor="w",
                font=("TkDefaultFont", 10, "bold"),
                tags="overlay",
            )

    def _on_body_canvas_click(self, event: tk.Event[Any]) -> None:
        """車体タブのクリック x 座標を動画解像度座標の ref_x として設定する。"""
        if not self._edit_mode or self._recalculating:
            return
        vid_w = int(self._result["image_size"][0])
        new_ref_x = float(
            np.clip(float(event.x) / self._body_disp_scale, 0.0, float(vid_w - 1))
        )
        self._manual_ref_x = new_ref_x
        self._body_modified = True
        self.body_ref_var.set(f"手動指定 ref_x: {new_ref_x:.1f} px")
        self._redraw_body_overlay()

    def _redraw_body_overlay(self) -> None:
        """車体キャンバス上に計測ラインと基準 x の縦線を描画する。"""
        self.body_canvas.delete("overlay")
        if self._body_photo is None:
            return
        w_disp = self._body_photo.width()
        h_disp = self._body_photo.height()
        scale = self._body_disp_scale

        # 計測ライン（黄の破線）
        y_disp = float(self._result["measure_row_y"]) * scale
        self.body_canvas.create_line(
            0, y_disp, w_disp, y_disp, fill="#FFFF00", width=2, dash=(6, 4), tags="overlay"
        )

        # 基準 x 縦線
        ref_x = (
            self._manual_ref_x
            if self._manual_ref_x is not None
            else float(self._result["ref_x"])
        )
        x_disp = ref_x * scale
        color = "#FF4444" if self._body_modified else "#00FFFF"
        self.body_canvas.create_line(
            x_disp, 0, x_disp, h_disp, fill=color, width=2, tags="overlay"
        )

    def _start_recalculate(self) -> None:
        """手動入力を検証し、バックグラウンドスレッドで再キャリブレーションを実行する。"""
        if self._recalculating:
            return

        tape_param: str | tuple[float, float, float, float, float, float]
        if len(self._tape_points) == 1:
            messagebox.showerror(
                "入力エラー",
                "巻尺の 2 点目もクリックしてください（変更しない場合は「選択クリア」を押してください）。",
                parent=self,
            )
            return
        if len(self._tape_points) == 2:
            try:
                cm1 = float(self.cm1_var.get().strip())
                cm2 = float(self.cm2_var.get().strip())
            except ValueError:
                messagebox.showerror(
                    "入力エラー",
                    "巻尺の目盛値 [cm] には数値を入力してください。",
                    parent=self,
                )
                return
            if not (math.isfinite(cm1) and math.isfinite(cm2)) or cm1 == cm2:
                messagebox.showerror(
                    "入力エラー",
                    "点1 と 点2 には異なる有限な目盛値 [cm] を入力してください。",
                    parent=self,
                )
                return
            (x1, y1), (x2, y2) = self._tape_points
            if math.hypot(x2 - x1, y2 - y1) <= 0.0:
                messagebox.showerror(
                    "入力エラー",
                    "巻尺上の 2 点には異なる位置を指定してください。",
                    parent=self,
                )
                return
            tape_param = (x1, y1, cm1, x2, y2, cm2)
        elif self._last_manual_tape is not None:
            tape_param = self._last_manual_tape
        else:
            tape_param = "auto"

        ref_x_param: float | None = (
            self._manual_ref_x if self._body_modified else self._last_manual_ref_x
        )

        self._recalculating = True
        self.accept_button.config(state="disabled")
        self.edit_button.config(state="disabled")
        self.recalc_button.config(state="disabled")
        self.cm1_entry.config(state="disabled")
        self.cm2_entry.config(state="disabled")
        self.clear_pts_button.config(state="disabled")
        self.status_var.set("再計算中...")

        def _worker() -> None:
            try:
                res = run_calibration(
                    image_path=self._image_path,
                    video_path=self._video_path,
                    config_path=self._config_path,
                    tape=tape_param,
                    ref_x=ref_x_param,
                    body_source=str(self._result.get("body_source", "image")),
                )
                self._recalc_queue.put(("ok", (res, tape_param, ref_x_param)))
            except Exception as exc:
                self._recalc_queue.put(("error", exc))

        threading.Thread(target=_worker, daemon=True).start()
        self._poll_after_id = self.after(100, self._poll_recalc)

    def _poll_recalc(self) -> None:
        self._poll_after_id = None
        try:
            if not self.winfo_exists():
                return
        except tk.TclError:
            return
        try:
            kind, payload = self._recalc_queue.get_nowait()
        except queue.Empty:
            if self._recalculating:
                self._poll_after_id = self.after(100, self._poll_recalc)
            return

        self._recalculating = False
        if kind == "ok":
            res, tape_param, ref_x_param = payload
            self._result = res
            if isinstance(tape_param, tuple):
                self._last_manual_tape = tape_param
            if ref_x_param is not None:
                self._last_manual_ref_x = float(ref_x_param)
            self._edit_mode = False
            self._tape_points.clear()
            self._body_modified = False

            self.accept_button.config(state="normal")
            self.edit_button.config(state="normal")
            self.recalc_button.config(state="disabled")
            self.status_var.set("再計算が完了しました")
            self._refresh_display()
            if self._on_log is not None:
                self._on_log(
                    f"キャリブレーション再計算完了: 縮尺={res['px_per_cm']:.3f} px/cm, "
                    f"計測ライン={res['measure_row_y']:.1f} px, ref_x={res['ref_x']:.1f} px"
                )
        else:
            self.accept_button.config(state="normal")
            self.cm1_entry.config(state="normal")
            self.cm2_entry.config(state="normal")
            self.clear_pts_button.config(state="normal")
            self.recalc_button.config(state="normal")
            self.status_var.set("再計算エラー")
            if self._on_log is not None:
                self._on_log(f"キャリブレーション再計算エラー: {payload}")
            messagebox.showerror("再計算エラー", str(payload), parent=self)

    def _accept_and_close(self) -> None:
        if self._recalculating:
            return
        if self._on_accepted is not None:
            self._on_accepted(self._result)
        self._close()

    def _on_close(self) -> None:
        if self._recalculating:
            return
        self._close()

    def _close(self) -> None:
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()


class KicklineApp:
    """kickline のメインデスクトップ GUI アプリケーション。"""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("kickline 白線ズレ解析")
        self.root.minsize(820, 680)

        # 状態管理
        self._event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._poll_after_id: str | None = None
        self._worker_thread: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._is_analyzing = False
        self._is_calibrating = False
        self._last_out_dir: Path | None = None
        self._last_video_value = ""
        self._last_config_value = ""
        self._current_bin_labels: list[str] = bin_labels(DEFAULT_CONFIG["bins_tire"])

        # Tk 変数
        self.video_var = tk.StringVar(self.root)
        self.image_var = tk.StringVar(self.root)
        self.config_var = tk.StringVar(self.root)
        self.tire_width_var = tk.StringVar(
            self.root, value=str(DEFAULT_CONFIG["tire_width_cm"])
        )
        self.section_mode_var = tk.StringVar(self.root, value="whole")

        self.csv_graph_var = tk.BooleanVar(self.root, value=True)
        self.hud_var = tk.BooleanVar(self.root, value=True)
        self.debug_video_var = tk.BooleanVar(self.root, value=False)
        self.postfilter_var = tk.BooleanVar(self.root, value=True)

        self.progress_var = tk.DoubleVar(self.root, value=0.0)
        self.status_var = tk.StringVar(self.root, value="待機中")
        self.result_summary_var = tk.StringVar(self.root, value="解析結果はまだありません")

        self._build_ui()
        self._setup_dnd()
        self._update_section_text_state()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._poll_after_id = self.root.after(100, self._poll_queue)

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(3, weight=1)
        main.rowconfigure(4, weight=1)

        # --- 1. ファイル入力 ---
        files_frame = ttk.LabelFrame(main, text="入力ファイル", padding=8)
        files_frame.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        files_frame.columnconfigure(1, weight=1)

        ttk.Label(files_frame, text="走行動画").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.video_entry = ttk.Entry(files_frame, textvariable=self.video_var)
        self.video_entry.grid(row=0, column=1, sticky="ew", pady=3)
        self.video_entry.bind("<FocusOut>", lambda _e: self._on_video_changed())
        self.video_entry.bind("<Return>", lambda _e: self._on_video_changed())
        self.video_browse_button = ttk.Button(
            files_frame, text="参照", command=self._browse_video, width=8
        )
        self.video_browse_button.grid(row=0, column=2, padx=(6, 0), pady=3)

        ttk.Label(files_frame, text="寸法基準").grid(
            row=1, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.image_entry = ttk.Entry(files_frame, textvariable=self.image_var)
        self.image_entry.grid(row=1, column=1, sticky="ew", pady=3)
        self.image_browse_button = ttk.Button(
            files_frame, text="参照", command=self._browse_image, width=8
        )
        self.image_browse_button.grid(row=1, column=2, padx=(6, 0), pady=3)

        ttk.Label(files_frame, text="設定").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=3
        )
        self.config_entry = ttk.Entry(files_frame, textvariable=self.config_var)
        self.config_entry.grid(row=2, column=1, sticky="ew", pady=3)
        self.config_entry.bind("<FocusOut>", lambda _e: self._on_config_changed())
        self.config_entry.bind("<Return>", lambda _e: self._on_config_changed())
        self.config_browse_button = ttk.Button(
            files_frame, text="参照", command=self._browse_config, width=8
        )
        self.config_browse_button.grid(row=2, column=2, padx=(6, 0), pady=3)

        # --- 2. 解析パラメータ・出力オプション ---
        params_frame = ttk.LabelFrame(main, text="解析設定・出力オプション", padding=8)
        params_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        params_frame.columnconfigure(0, weight=1)

        top_param_row = ttk.Frame(params_frame)
        top_param_row.grid(row=0, column=0, sticky="ew")

        ttk.Label(top_param_row, text="タイヤ幅").pack(side="left")
        self.tire_width_entry = ttk.Entry(
            top_param_row, textvariable=self.tire_width_var, width=8
        )
        self.tire_width_entry.pack(side="left", padx=(6, 4))
        ttk.Label(top_param_row, text="cm").pack(side="left", padx=(0, 20))

        ttk.Label(top_param_row, text="区間:").pack(side="left", padx=(0, 6))
        self.section_whole_radio = ttk.Radiobutton(
            top_param_row,
            text="動画全体",
            variable=self.section_mode_var,
            value="whole",
            command=self._update_section_text_state,
        )
        self.section_whole_radio.pack(side="left", padx=(0, 10))

        self.section_manual_radio = ttk.Radiobutton(
            top_param_row,
            text="時刻で指定",
            variable=self.section_mode_var,
            value="manual",
            command=self._update_section_text_state,
        )
        self.section_manual_radio.pack(side="left")

        sec_box_frame = ttk.Frame(params_frame)
        sec_box_frame.grid(row=1, column=0, sticky="ew", pady=(6, 4))
        sec_box_frame.columnconfigure(0, weight=1)

        ttk.Label(
            sec_box_frame,
            text="1 行 1 区間で「名前,開始秒,終了秒」（例: スタート〜POINT1,3.0,20.5）",
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 2))

        self.sections_text = tk.Text(sec_box_frame, height=3, width=50, wrap="none")
        self.sections_text.grid(row=1, column=0, sticky="ew")
        sec_scroll = ttk.Scrollbar(
            sec_box_frame, orient="vertical", command=self.sections_text.yview
        )
        sec_scroll.grid(row=1, column=1, sticky="ns")
        self.sections_text.config(yscrollcommand=sec_scroll.set)

        output_row = ttk.Frame(params_frame)
        output_row.grid(row=2, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(output_row, text="出力:").pack(side="left", padx=(0, 8))

        self.csv_graph_check = ttk.Checkbutton(
            output_row,
            text="CSV・グラフ",
            variable=self.csv_graph_var,
            state="disabled",
        )
        self.csv_graph_check.pack(side="left", padx=(0, 12))

        self.hud_check = ttk.Checkbutton(
            output_row,
            text="HUD動画",
            variable=self.hud_var,
        )
        self.hud_check.pack(side="left", padx=(0, 12))

        self.debug_video_check = ttk.Checkbutton(
            output_row,
            text="確認用動画(debug)",
            variable=self.debug_video_var,
        )
        self.debug_video_check.pack(side="left", padx=(0, 12))

        self.postfilter_check = ttk.Checkbutton(
            output_row,
            text="誤検出の除去",
            variable=self.postfilter_var,
        )
        self.postfilter_check.pack(side="left")

        # --- 3. 実行ボタンと進捗 ---
        action_frame = ttk.Frame(main)
        action_frame.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        action_frame.columnconfigure(0, weight=1)

        btn_row = ttk.Frame(action_frame)
        btn_row.grid(row=0, column=0, sticky="w")

        self.calibrate_button = ttk.Button(
            btn_row,
            text="キャリブレーション",
            command=self._start_calibration,
            width=18,
        )
        self.calibrate_button.pack(side="left", padx=(0, 8))

        self.analyze_button = ttk.Button(
            btn_row,
            text="解析開始",
            command=self._start_analyze,
            width=14,
        )
        self.analyze_button.pack(side="left", padx=(0, 8))

        self.cancel_button = ttk.Button(
            btn_row,
            text="中止",
            command=self._request_cancel,
            width=10,
            state="disabled",
        )
        self.cancel_button.pack(side="left")

        prog_row = ttk.Frame(action_frame)
        prog_row.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        prog_row.columnconfigure(0, weight=1)

        self.progress_bar = ttk.Progressbar(
            prog_row,
            orient="horizontal",
            mode="determinate",
            maximum=100.0,
            variable=self.progress_var,
        )
        self.progress_bar.grid(row=0, column=0, sticky="ew", padx=(0, 10))

        self.status_label = ttk.Label(
            prog_row, textvariable=self.status_var, width=28, anchor="w"
        )
        self.status_label.grid(row=0, column=1, sticky="e")

        # --- 4. 結果表示 ---
        result_frame = ttk.LabelFrame(main, text="結果", padding=8)
        result_frame.grid(row=3, column=0, sticky="nsew", pady=(0, 8))
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(1, weight=1)

        self.result_summary_label = ttk.Label(
            result_frame, textvariable=self.result_summary_var
        )
        self.result_summary_label.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))

        self.result_tree = ttk.Treeview(result_frame, show="headings", height=5)
        self.result_tree.grid(row=1, column=0, sticky="nsew")
        tree_scroll_y = ttk.Scrollbar(
            result_frame, orient="vertical", command=self.result_tree.yview
        )
        tree_scroll_y.grid(row=1, column=1, sticky="ns")
        self.result_tree.config(yscrollcommand=tree_scroll_y.set)
        self._configure_result_columns(self._current_bin_labels)

        open_btn_row = ttk.Frame(result_frame)
        open_btn_row.grid(row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))

        self.open_graph_button = ttk.Button(
            open_btn_row,
            text="グラフを開く",
            command=self._open_graph,
            state="disabled",
        )
        self.open_graph_button.pack(side="left", padx=(0, 8))

        self.open_hud_button = ttk.Button(
            open_btn_row,
            text="HUD動画を開く",
            command=self._open_hud_video,
            state="disabled",
        )
        self.open_hud_button.pack(side="left", padx=(0, 8))

        self.open_folder_button = ttk.Button(
            open_btn_row,
            text="出力フォルダを開く",
            command=self._open_output_folder,
            state="disabled",
        )
        self.open_folder_button.pack(side="left")

        # --- 5. ログ欄 ---
        log_frame = ttk.LabelFrame(main, text="ログ", padding=6)
        log_frame.grid(row=4, column=0, sticky="nsew")
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        self.log_text = scrolledtext.ScrolledText(
            log_frame, height=5, state="disabled", wrap="word"
        )
        self.log_text.grid(row=0, column=0, sticky="nsew")

    def _configure_result_columns(self, labels: Sequence[str]) -> None:
        """結果テーブル（Treeview）の列定義を bin ラベルに合わせて構築する。"""
        self._current_bin_labels = list(labels)
        bin_col_ids = [f"bin_{idx}" for idx in range(len(self._current_bin_labels))]
        cols = ["section", "detection_rate", "offset_mean", *bin_col_ids]
        self.result_tree["columns"] = cols

        self.result_tree.heading("section", text="区間")
        self.result_tree.column("section", width=130, minwidth=80, anchor="w")

        self.result_tree.heading("detection_rate", text="検出率")
        self.result_tree.column("detection_rate", width=80, minwidth=60, anchor="e")

        self.result_tree.heading("offset_mean", text="平均ズレ")
        self.result_tree.column("offset_mean", width=85, minwidth=65, anchor="e")

        for col_id, lbl in zip(bin_col_ids, self._current_bin_labels, strict=True):
            self.result_tree.heading(col_id, text=lbl)
            self.result_tree.column(col_id, width=68, minwidth=50, anchor="e")

    def _setup_dnd(self) -> None:
        """tkinterdnd2 が利用可能な場合、走行動画・寸法基準エントリにドロップを設定する。"""
        if DND_FILES is None:
            return

        def _extract_first_path(raw_data: str) -> str:
            try:
                items = self.root.tk.splitlist(raw_data)
                if items:
                    return str(items[0]).strip()
            except Exception:
                pass
            return raw_data.strip().strip("{}")

        for entry, var, callback in (
            (self.video_entry, self.video_var, self._on_video_changed),
            (self.image_entry, self.image_var, None),
        ):
            try:
                if hasattr(entry, "drop_target_register") and hasattr(entry, "dnd_bind"):
                    entry.drop_target_register(DND_FILES)  # type: ignore[attr-defined]

                    def _make_handler(
                        target_var: tk.StringVar,
                        after_cb: Callable[[], None] | None,
                    ) -> Callable[[Any], None]:
                        def _on_drop(event: Any) -> None:
                            if self._is_analyzing or self._is_calibrating:
                                return
                            path_str = _extract_first_path(str(event.data))
                            if path_str:
                                target_var.set(path_str)
                                if after_cb is not None:
                                    after_cb()

                        return _on_drop

                    entry.dnd_bind("<<Drop>>", _make_handler(var, callback))  # type: ignore[attr-defined]
            except Exception:
                # ドラッグ＆ドロップ初期化失敗時は黙って無効化
                pass

    def _append_log(self, message: str) -> None:
        """ログ欄にメッセージを追記する（メインスレッドから呼び出す）。"""
        self.log_text.config(state="normal")
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state="disabled")

    def _update_section_text_state(self) -> None:
        """区間モードの選択に応じて複数行テキスト欄の有効／無効を切り替える。"""
        if self._is_analyzing or self._is_calibrating:
            self.sections_text.config(state="disabled")
            return
        if self.section_mode_var.get() == "manual":
            self.sections_text.config(state="normal")
        else:
            self.sections_text.config(state="disabled")

    def _browse_video(self) -> None:
        initial_dir = self._initial_dir_from_var(self.video_var)
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="走行動画を選択",
            initialdir=initial_dir,
            filetypes=[
                ("動画ファイル", "*.mp4 *.MP4 *.mov *.MOV *.avi *.mkv *.m4v *.wmv *.webm"),
                ("すべてのファイル", "*.*"),
            ],
        )
        if selected:
            self.video_var.set(selected)
            self._on_video_changed()

    def _browse_image(self) -> None:
        initial_dir = self._initial_dir_from_var(self.image_var, fallback=self.video_var)
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="寸法基準画像（または動画）を選択",
            initialdir=initial_dir,
            filetypes=[
                (
                    "画像・動画ファイル",
                    "*.png *.PNG *.jpg *.jpeg *.JPG *.bmp *.tif *.tiff *.mp4 *.MP4 *.mov *.MOV",
                ),
                ("すべてのファイル", "*.*"),
            ],
        )
        if selected:
            self.image_var.set(selected)

    def _browse_config(self) -> None:
        initial_dir = self._initial_dir_from_var(self.config_var, fallback=self.video_var)
        selected = filedialog.askopenfilename(
            parent=self.root,
            title="設定ファイル（config.json）を選択",
            initialdir=initial_dir,
            filetypes=[("JSON ファイル", "*.json"), ("すべてのファイル", "*.*")],
        )
        if selected:
            self.config_var.set(selected)
            self._on_config_changed(force=True)

    @staticmethod
    def _initial_dir_from_var(
        var: tk.StringVar, fallback: tk.StringVar | None = None
    ) -> str | None:
        for candidate in (var, fallback):
            if candidate is None:
                continue
            raw = candidate.get().strip()
            if not raw:
                continue
            p = Path(raw)
            if p.is_dir():
                return str(p)
            if p.parent.is_dir():
                return str(p.parent)
        return None

    def _on_video_changed(self) -> None:
        """走行動画が指定されたとき、空の寸法基準・設定パスへ同フォルダの候補を補完する。"""
        video_str = self.video_var.get().strip()
        if not video_str or video_str == self._last_video_value:
            return
        self._last_video_value = video_str

        image_cand, config_cand = find_default_companion_files(video_str)
        if not self.image_var.get().strip() and image_cand is not None:
            self.image_var.set(str(image_cand))
        if not self.config_var.get().strip():
            self.config_var.set(str(config_cand))
            self._on_config_changed(force=True)

    def _on_config_changed(self, *, force: bool = False) -> None:
        """設定ファイルから tire_width_cm と section を読み込んで画面に反映する。"""
        config_str = self.config_var.get().strip()
        if not config_str:
            return
        if not force and config_str == self._last_config_value:
            return
        self._last_config_value = config_str

        try:
            cfg = load_config(config_str)
        except (ValueError, OSError) as exc:
            self._append_log(f"設定ファイルの読み込みに失敗しました: {exc}")
            messagebox.showerror(
                "設定読み込みエラー",
                f"設定ファイルを読み込めませんでした:\n{exc}",
                parent=self.root,
            )
            return

        tire_w = float(cfg.get("tire_width_cm", DEFAULT_CONFIG["tire_width_cm"]))
        self.tire_width_var.set(str(tire_w))

        sec_cfg = cfg.get("section", {})
        mode = sec_cfg.get("mode", "whole") if isinstance(sec_cfg, dict) else "whole"
        manual_list = sec_cfg.get("manual", []) if isinstance(sec_cfg, dict) else []

        if mode not in ("whole", "manual"):
            self._append_log(
                f"設定の区間モード '{mode}' は GUI 未対応のため「動画全体」として扱います。"
            )
            mode = "whole"

        self.section_mode_var.set(mode)

        formatted_sections = (
            format_sections_text(manual_list) if isinstance(manual_list, list) else ""
        )
        self.sections_text.config(state="normal")
        self.sections_text.delete("1.0", tk.END)
        if formatted_sections:
            self.sections_text.insert("1.0", formatted_sections)
        self._update_section_text_state()

        try:
            labels = bin_labels(cfg.get("bins_tire", DEFAULT_CONFIG["bins_tire"]))
            self._configure_result_columns(labels)
        except ValueError:
            pass

    def _validate_and_save_settings(
        self, *, require_image: bool
    ) -> tuple[Path, Path | None, Path]:
        """画面入力を検証し、tire_width_cm と section を config.json へ書き戻す。"""
        video_raw = self.video_var.get().strip()
        if not video_raw:
            raise ValueError("走行動画ファイルを指定してください。")
        video_path = resolve_path(video_raw)
        if not video_path.is_file():
            raise FileNotFoundError(f"走行動画ファイルが見つかりません: {video_raw}")

        image_path: Path | None = None
        if require_image:
            image_raw = self.image_var.get().strip()
            if not image_raw:
                raise ValueError("寸法基準画像（または動画）を指定してください。")
            image_path = resolve_path(image_raw)
            if not image_path.is_file():
                raise FileNotFoundError(
                    f"寸法基準ファイルが見つかりません: {image_raw}"
                )

        config_raw = self.config_var.get().strip()
        if not config_raw:
            raise ValueError("設定ファイル（config.json）のパスを指定してください。")
        config_path = Path(config_raw)
        if config_path.exists() and config_path.is_dir():
            raise ValueError(f"設定ファイルパスにフォルダが指定されています: {config_raw}")

        tire_raw = self.tire_width_var.get().strip()
        try:
            tire_width_cm = float(tire_raw)
        except ValueError as exc:
            raise ValueError(
                f"タイヤ幅 [cm] を数値として解釈できませんでした: {tire_raw!r}"
            ) from exc

        section_mode = self.section_mode_var.get()
        manual_sections: list[dict[str, Any]] | None = None
        if section_mode == "manual":
            manual_sections = parse_sections_text(
                self.sections_text.get("1.0", tk.END)
            )

        existing_cfg = load_config(config_path)
        updated_cfg = apply_gui_settings_to_config(
            existing_cfg,
            tire_width_cm=tire_width_cm,
            section_mode=section_mode,
            manual_sections=manual_sections,
        )
        save_config(config_path, updated_cfg)
        self._last_config_value = str(config_path)
        return video_path, image_path, config_path

    def _set_busy(self, busy: bool, *, cancellable: bool = False) -> None:
        """処理中のウィジェット有効／無効状態を一括で切り替える。"""
        state = "disabled" if busy else "normal"
        for widget in (
            self.video_entry,
            self.image_entry,
            self.config_entry,
            self.video_browse_button,
            self.image_browse_button,
            self.config_browse_button,
            self.tire_width_entry,
            self.section_whole_radio,
            self.section_manual_radio,
            self.hud_check,
            self.debug_video_check,
            self.postfilter_check,
            self.calibrate_button,
            self.analyze_button,
        ):
            widget.config(state=state)

        self.csv_graph_check.config(state="disabled")
        self.cancel_button.config(
            state="normal" if (busy and cancellable) else "disabled"
        )
        self._update_section_text_state()

    def _start_calibration(self) -> None:
        """自動キャリブレーションをバックグラウンドスレッドで開始する。"""
        if self._is_analyzing or self._is_calibrating:
            return
        try:
            video_path, image_path, config_path = self._validate_and_save_settings(
                require_image=True
            )
            assert image_path is not None
        except (ValueError, FileNotFoundError, OSError) as exc:
            self._append_log(f"入力エラー: {exc}")
            messagebox.showerror("入力エラー", str(exc), parent=self.root)
            return

        self._is_calibrating = True
        self._set_busy(True, cancellable=False)
        self.progress_bar.config(mode="indeterminate")
        self.progress_bar.start(15)
        self.status_var.set("キャリブレーション実行中...")
        self._append_log("自動キャリブレーションを開始しました。")

        def _worker() -> None:
            try:
                result = run_calibration(
                    image_path=image_path,
                    video_path=video_path,
                    config_path=config_path,
                    tape="auto",
                )
                self._event_queue.put(
                    ("calib_done", (result, image_path, video_path, config_path))
                )
            except Exception as exc:
                self._event_queue.put(("calib_error", exc))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _start_analyze(self) -> None:
        """動画解析をバックグラウンドスレッドで開始する。"""
        if self._is_analyzing or self._is_calibrating:
            return
        try:
            video_path, _, config_path = self._validate_and_save_settings(
                require_image=False
            )
        except (ValueError, FileNotFoundError, OSError) as exc:
            self._append_log(f"入力エラー: {exc}")
            messagebox.showerror("入力エラー", str(exc), parent=self.root)
            return

        hud = bool(self.hud_var.get())
        debug_video = bool(self.debug_video_var.get())
        postfilter = bool(self.postfilter_var.get())

        self._is_analyzing = True
        self._cancel_event = threading.Event()
        self._set_busy(True, cancellable=True)
        self.open_graph_button.config(state="disabled")
        self.open_hud_button.config(state="disabled")
        self.open_folder_button.config(state="disabled")

        self.progress_bar.stop()
        self.progress_bar.config(mode="determinate")
        self.progress_var.set(0.0)
        self.status_var.set("解析を開始しています...")
        self._append_log(f"解析を開始しました: {video_path.name}")

        cancel_event = self._cancel_event

        def _progress_cb(stage: str, done: int, total: int) -> None:
            self._event_queue.put(("progress", (stage, done, total)))

        def _worker() -> None:
            try:
                result = run_analyze(
                    video_path=video_path,
                    config_path=config_path,
                    hud=hud,
                    debug_video=debug_video,
                    postfilter=postfilter,
                    progress=_progress_cb,
                    cancel_event=cancel_event,
                )
                self._event_queue.put(("analyze_done", result))
            except AnalysisCancelled:
                self._event_queue.put(("analyze_cancelled", None))
            except Exception as exc:
                self._event_queue.put(("analyze_error", exc))

        self._worker_thread = threading.Thread(target=_worker, daemon=True)
        self._worker_thread.start()

    def _request_cancel(self) -> None:
        """実行中の解析に対して中止イベントをセットする。"""
        if self._is_analyzing and self._cancel_event is not None:
            self._cancel_event.set()
            self.cancel_button.config(state="disabled")
            self.status_var.set("中止処理中...")
            self._append_log("解析の中止を要求しました。")

    def _poll_queue(self) -> None:
        """バックグラウンドスレッドからの通知をポーリングして UI へ反映する。"""
        self._poll_after_id = None
        try:
            if not self.root.winfo_exists():
                return
        except tk.TclError:
            return

        while True:
            try:
                kind, payload = self._event_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "progress":
                stage, done, total = payload
                pct = (100.0 * float(done) / float(total)) if total > 0 else 0.0
                self.progress_var.set(min(100.0, max(0.0, pct)))
                self.status_var.set(f"{stage} {done}/{total}")

            elif kind == "analyze_done":
                self._is_analyzing = False
                self._cancel_event = None
                self._set_busy(False)
                self.progress_var.set(100.0)
                self.status_var.set("解析完了")
                self._update_results(payload)
                self._append_log(f"解析が完了しました。出力先: {payload['out_dir']}")

            elif kind == "analyze_cancelled":
                self._is_analyzing = False
                self._cancel_event = None
                self._set_busy(False)
                self.progress_var.set(0.0)
                self.status_var.set("中止しました")
                self._append_log("解析を中止しました。")

            elif kind == "analyze_error":
                self._is_analyzing = False
                self._cancel_event = None
                self._set_busy(False)
                self.status_var.set("エラー")
                self._append_log(f"解析エラー: {payload}")
                messagebox.showerror("解析エラー", str(payload), parent=self.root)

            elif kind == "calib_done":
                result, image_path, video_path, config_path = payload
                self._is_calibrating = False
                self.progress_bar.stop()
                self.progress_bar.config(mode="determinate")
                self.progress_var.set(0.0)
                self._set_busy(False)
                self.status_var.set("キャリブレーション完了")
                self._append_log(
                    f"キャリブレーション完了: 縮尺={result['px_per_cm']:.3f} px/cm, "
                    f"計測ライン={result['measure_row_y']:.1f} px, ref_x={result['ref_x']:.1f} px"
                )
                CalibrationResultDialog(
                    self.root,
                    result,
                    image_path=image_path,
                    video_path=video_path,
                    config_path=config_path,
                    on_accepted=lambda r: self._append_log(
                        f"キャリブレーション結果を採用しました（保存先: {r['config_path']}）"
                    ),
                    on_log=self._append_log,
                )

            elif kind == "calib_error":
                self._is_calibrating = False
                self.progress_bar.stop()
                self.progress_bar.config(mode="determinate")
                self.progress_var.set(0.0)
                self._set_busy(False)
                self.status_var.set("キャリブレーションエラー")
                self._append_log(f"キャリブレーションエラー: {payload}")
                messagebox.showerror(
                    "キャリブレーションエラー", str(payload), parent=self.root
                )

        try:
            if self.root.winfo_exists():
                self._poll_after_id = self.root.after(100, self._poll_queue)
        except tk.TclError:
            pass

    def _update_results(self, result: dict[str, Any]) -> None:
        """解析結果を結果サマリー・Treeview・出力ボタンへ反映する。"""
        frames_df: pd.DataFrame = result["frames_df"]
        summary_df: pd.DataFrame = result["summary_df"]
        rejected: dict[str, int] = result["rejected"]
        out_dir: Path = result["out_dir"]
        labels = bin_labels(result["bins_tire"])

        self._last_out_dir = out_dir

        n_total = int(len(frames_df))
        n_det = int((frames_df["detected"] == 1).sum()) if n_total > 0 else 0
        det_rate = (100.0 * n_det / n_total) if n_total > 0 else 0.0
        self.result_summary_var.set(
            f"検出率: {det_rate:.1f}% ({n_det}/{n_total})   "
            f"後処理の除去数: {rejected['total']} フレーム"
            f"（jump {rejected['jump']}, width {rejected['width']}, isolated {rejected['isolated']}）"
        )

        self._configure_result_columns(labels)
        for item_id in self.result_tree.get_children():
            self.result_tree.delete(item_id)

        for _, row in summary_df.iterrows():
            sec_name = str(row["section"])
            rate_str = f"{float(row['detection_rate_pct']):.1f}%"
            mean_val = row["offset_cm_mean"]
            mean_str = "-" if pd.isna(mean_val) else f"{float(mean_val):+.2f} cm"
            bin_vals = [
                "-" if pd.isna(row[lbl]) else f"{float(row[lbl]):.1f}%"
                for lbl in labels
            ]
            self.result_tree.insert(
                "", tk.END, values=(sec_name, rate_str, mean_str, *bin_vals)
            )

        has_graph = (out_dir / "offset_timeseries.png").exists() or (
            out_dir / "offset_histogram.png"
        ).exists()
        self.open_graph_button.config(state="normal" if has_graph else "disabled")
        self.open_hud_button.config(
            state="normal" if (out_dir / "hud.mp4").exists() else "disabled"
        )
        self.open_folder_button.config(
            state="normal" if out_dir.exists() else "disabled"
        )

    def _open_graph(self) -> None:
        if self._last_out_dir is None:
            return
        target = self._last_out_dir / "offset_timeseries.png"
        if not target.exists():
            target = self._last_out_dir / "offset_histogram.png"
        self._open_path_safe(target)

    def _open_hud_video(self) -> None:
        if self._last_out_dir is None:
            return
        self._open_path_safe(self._last_out_dir / "hud.mp4")

    def _open_output_folder(self) -> None:
        if self._last_out_dir is None:
            return
        self._open_path_safe(self._last_out_dir)

    def _open_path_safe(self, path: Path) -> None:
        try:
            open_path_with_os(path)
        except Exception as exc:
            self._append_log(f"ファイルを開けませんでした: {exc}")
            messagebox.showerror(
                "エラー", f"ファイルを開けませんでした:\n{exc}", parent=self.root
            )

    def _on_close(self) -> None:
        """ウィンドウクローズ時に解析中であれば確認し、中止してから終了する。"""
        if self._is_analyzing:
            should_close = messagebox.askyesno(
                "終了の確認",
                "解析を実行中です。解析を中止して終了しますか？",
                parent=self.root,
            )
            if not should_close:
                return
            if self._cancel_event is not None:
                self._cancel_event.set()
            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=2.0)
        elif self._is_calibrating:
            should_close = messagebox.askyesno(
                "終了の確認",
                "キャリブレーションを実行中です。終了しますか？",
                parent=self.root,
            )
            if not should_close:
                return

        self.cleanup()
        self.root.destroy()

    def cleanup(self) -> None:
        """定期ポーリングなどのタイマーを解放する。"""
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None


def _create_root() -> tk.Tk:
    """ルートウィンドウを作成する（tkinterdnd2 が利用可能なら DnD 対応 Tk を使用）。"""
    if TkinterDnD is not None:
        try:
            return TkinterDnD.Tk()  # type: ignore[no-any-return]
        except Exception:
            pass
    return tk.Tk()


def launch_gui() -> None:
    """kickline デスクトップ GUI を起動しメインループを実行する。"""
    _hide_console_if_launched_standalone()
    root = _create_root()
    app = KicklineApp(root)
    try:
        root.mainloop()
    finally:
        app.cleanup()
