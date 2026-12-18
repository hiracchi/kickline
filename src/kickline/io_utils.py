"""動画・画像の入出力および Unicode パス解決ユーティリティ。"""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import shutil
import tempfile
import unicodedata

import cv2
import numpy as np


def resolve_path(path: str | os.PathLike[str]) -> Path:
    """NFD/NFC の違いを吸収して実ファイルのパスを解決する。

    macOS などで作成されたファイル名（NFD 正規化）を NFC 正規化のパスで
    指定した場合でも開けるよう、親ディレクトリ内を NFC 正規化で比較する。

    Args:
        path: 解決対象のファイルまたはディレクトリパス。

    Returns:
        存在する実パスの Path オブジェクト。

    Raises:
        FileNotFoundError: 一致するパスが見つからない場合。
    """
    p = Path(path)
    if p.exists():
        return p

    parent = p.parent
    if parent == p:
        raise FileNotFoundError(f"パスが見つかりません: {path}")

    if not parent.exists():
        parent = resolve_path(parent)

    target_name = unicodedata.normalize("NFC", p.name)
    if not target_name:
        raise FileNotFoundError(f"パスが見つかりません: {path}")

    for entry in parent.iterdir():
        if unicodedata.normalize("NFC", entry.name) == target_name:
            return entry

    raise FileNotFoundError(f"ファイルが見つかりません: {path}")


def open_video(path: str | os.PathLike[str]) -> cv2.VideoCapture:
    """非 ASCII パスや NFD/NFC 差異に対応して動画を開く。

    まず通常の方法で開き、開けない場合（Windows で OpenCV が非 ASCII パスを
    扱えない場合など）は一時ディレクトリに ASCII 名のハードリンクまたはコピーを
    作成して開き直す。作成した一時ファイルはプロセス終了時に削除する。

    Args:
        path: 動画ファイルのパス。

    Returns:
        開かれた cv2.VideoCapture インスタンス。

    Raises:
        FileNotFoundError: 動画ファイルが見つからない場合。
        RuntimeError: 動画を開けなかった場合。
    """
    resolved = resolve_path(path)
    cap = cv2.VideoCapture(str(resolved))
    if cap.isOpened():
        return cap
    cap.release()

    tmp_dir = Path(tempfile.mkdtemp(prefix="kickline_"))
    suffix = resolved.suffix if resolved.suffix.isascii() else ""
    tmp_path = tmp_dir / f"video{suffix}"

    try:
        try:
            # コピーの負荷とディスク消費を避けるため、まずハードリンクを試みる
            os.link(resolved, tmp_path)
        except OSError:
            shutil.copy2(resolved, tmp_path)

        cap = cv2.VideoCapture(str(tmp_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"動画を開けませんでした: {resolved}")
    except Exception as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(f"動画の一時ファイル作成に失敗しました: {resolved}") from exc

    atexit.register(shutil.rmtree, tmp_dir, ignore_errors=True)
    return cap


def video_info(cap: cv2.VideoCapture) -> dict[str, int | float]:
    """開かれた動画の基本メタ情報を取得する。

    Args:
        cap: 開かれた cv2.VideoCapture インスタンス。

    Returns:
        frame_count, fps, width, height, duration_s を含む辞書。

    Raises:
        RuntimeError: VideoCapture が開かれていない場合。
    """
    if not cap.isOpened():
        raise RuntimeError("動画が開かれていません。")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = frame_count / fps if fps > 0 else 0.0

    return {
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_s": duration_s,
    }


def imread_unicode(
    path: str | os.PathLike[str],
    flags: int = cv2.IMREAD_COLOR,
) -> np.ndarray:
    """非 ASCII パスに対応して画像を読み込む。

    Args:
        path: 画像ファイルのパス。
        flags: cv2.imdecode に渡すフラグ（既定は cv2.IMREAD_COLOR）。

    Returns:
        読み込んだ画像配列（np.ndarray）。

    Raises:
        FileNotFoundError: 画像ファイルが見つからない場合。
        RuntimeError: 画像の読み込みまたはデコードに失敗した場合。
    """
    resolved = resolve_path(path)
    data = np.fromfile(str(resolved), dtype=np.uint8)
    if data.size == 0:
        raise RuntimeError(f"画像ファイルが空、または読み込めません: {resolved}")

    img = cv2.imdecode(data, flags)
    if img is None:
        raise RuntimeError(f"画像をデコードできませんでした: {resolved}")
    return img


def imwrite_unicode(path: str | os.PathLike[str], img: np.ndarray) -> bool:
    """非 ASCII パスに対応して画像を書き出す。

    Args:
        path: 出力先の画像ファイルパス。
        img: 書き出す画像配列（np.ndarray）。

    Returns:
        書き出しに成功した場合 True。

    Raises:
        ValueError: ファイルパスに拡張子が含まれていない場合。
        RuntimeError: 画像のエンコードに失敗した場合。
    """
    p = Path(path)
    ext = p.suffix
    if not ext:
        raise ValueError(f"出力画像パスに拡張子がありません: {p}")

    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"画像をエンコードできませんでした: {p}")

    buf.tofile(str(p))
    return True
