"""H.264 形式の MP4 動画書き出しモジュール。"""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import tempfile
from types import TracebackType
from typing import Any
import warnings

import cv2
import numpy as np


class H264Writer:
    """H.264 (libx264) 形式で音声なし MP4 動画を書き出すライター。

    Windows の非 ASCII パス問題（日本語フォルダ名・ファイル名で ffmpeg や OpenCV が
    出力先を開けない問題）を避けるため、一時ディレクトリ内の ASCII ファイル名に
    書き出してから :meth:`close` 時に目的パスへ移動する。

    ``imageio-ffmpeg`` を優先して使用し、利用できない場合（未インストールや
    ffmpeg バイナリの起動失敗など）は警告を表示したうえで
    ``cv2.VideoWriter`` (``mp4v``) にフォールバックする。
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        fps: float,
        size: tuple[int, int],
    ) -> None:
        """H264Writer を初期化する。

        Args:
            path: 出力先の MP4 ファイルパス。
            fps: フレームレート [fps]。0 以下の場合は 30.0 にフォールバックする。
            size: 動画解像度 ``(width, height)`` [px]。

        Raises:
            ValueError: 解像度の幅または高さが 1 未満の場合。
            RuntimeError: imageio-ffmpeg と OpenCV フォールバックのいずれも開けなかった場合。
        """
        width, height = int(size[0]), int(size[1])
        if width <= 0 or height <= 0:
            raise ValueError(
                f"動画サイズは正の整数である必要があります: ({width}, {height})"
            )

        fps_val = float(fps)
        if not math.isfinite(fps_val) or fps_val <= 0.0:
            fps_val = 30.0

        self._dest_path = Path(path)
        self._fps = fps_val
        self._width = width
        self._height = height
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="kickline_vid_"))
        self._tmp_path = self._tmp_dir / "output.mp4"

        self._ffmpeg_gen: Any = None
        self._cv_writer: cv2.VideoWriter | None = None
        self._backend: str = ""
        self._frames_written = 0
        self._closed = False

        try:
            self._open_ffmpeg()
        except Exception as exc:
            warnings.warn(
                "imageio-ffmpeg による H.264 書き出しを利用できないため、"
                f"OpenCV (mp4v) にフォールバックします: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            try:
                self._open_opencv_fallback()
            except Exception:
                shutil.rmtree(self._tmp_dir, ignore_errors=True)
                self._closed = True
                raise

    def _open_ffmpeg(self) -> None:
        """imageio-ffmpeg の write_frames ジェネレータを開く。"""
        import imageio_ffmpeg

        gen = imageio_ffmpeg.write_frames(
            str(self._tmp_path),
            (self._width, self._height),
            pix_fmt_in="bgr24",
            pix_fmt_out="yuv420p",
            fps=self._fps,
            quality=None,
            codec="libx264",
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=[
                "-crf",
                "20",
                "-preset",
                "veryfast",
                "-movflags",
                "+faststart",
            ],
        )
        gen.send(None)
        self._ffmpeg_gen = gen
        self._backend = "ffmpeg"

    def _open_opencv_fallback(self) -> None:
        """フォールバックとして OpenCV の VideoWriter (mp4v) を開く。"""
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(self._tmp_path),
            fourcc,
            self._fps,
            (self._width, self._height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(
                f"動画ライターを開けませんでした（OpenCV フォールバック失敗）: {self._dest_path}"
            )
        self._cv_writer = writer
        self._backend = "opencv"

    @property
    def backend(self) -> str:
        """使用中の書き出しバックエンド名（``'ffmpeg'`` または ``'opencv'``）。"""
        return self._backend

    @property
    def frames_written(self) -> int:
        """これまでに書き込んだフレーム数。"""
        return self._frames_written

    @property
    def path(self) -> Path:
        """最終出力先のファイルパス。"""
        return self._dest_path

    def write(self, frame: np.ndarray) -> None:
        """1 フレーム（BGR 画像）を動画へ書き込む。

        フレーム解像度が初期化時の ``size`` と異なる場合は自動でリサイズする。

        Args:
            frame: 入力画像（BGR, shape=(H, W, 3), dtype=uint8 を推奨）。

        Raises:
            RuntimeError: 既に close 済みのライターに書き込もうとした場合。
            ValueError: 入力配列の次元数・チャンネル数が不正な場合。
        """
        if self._closed:
            raise RuntimeError("既に閉じられた H264Writer には書き込みできません。")

        img = np.asarray(frame)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        elif img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(
                f"フレームは 3 チャンネル BGR 画像である必要があります: shape={img.shape}"
            )

        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        h, w = img.shape[:2]
        if w != self._width or h != self._height:
            interp = (
                cv2.INTER_AREA
                if (w > self._width or h > self._height)
                else cv2.INTER_LINEAR
            )
            img = cv2.resize(img, (self._width, self._height), interpolation=interp)

        img = np.ascontiguousarray(img)

        if self._ffmpeg_gen is not None:
            self._ffmpeg_gen.send(img)
        elif self._cv_writer is not None:
            self._cv_writer.write(img)

        self._frames_written += 1

    def close(self, *, commit: bool = True) -> None:
        """動画の書き出しを終了し、一時ファイルを出力先へ移動して後片付けする。

        複数回呼び出しても安全に無視される。

        Args:
            commit: True かつ 1 フレーム以上書き込まれている場合に出力先へ移動する。
                処理途中の例外などで出力を破棄したい場合は False を指定する。
        """
        if self._closed:
            return
        self._closed = True

        try:
            if self._ffmpeg_gen is not None:
                try:
                    self._ffmpeg_gen.close()
                finally:
                    self._ffmpeg_gen = None
            if self._cv_writer is not None:
                try:
                    self._cv_writer.release()
                finally:
                    self._cv_writer = None

            if commit and self._frames_written > 0 and self._tmp_path.exists():
                self._dest_path.parent.mkdir(parents=True, exist_ok=True)
                # Windows で既存ファイルへの move が失敗するのを防ぐため事前に削除する
                if self._dest_path.exists() and self._dest_path.is_file():
                    self._dest_path.unlink()
                shutil.move(str(self._tmp_path), str(self._dest_path))
        finally:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def __enter__(self) -> H264Writer:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close(commit=exc_type is None)
