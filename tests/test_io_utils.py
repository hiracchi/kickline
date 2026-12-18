"""io_utils モジュールの単体テスト。"""

from __future__ import annotations

from pathlib import Path
import unicodedata

import cv2
import numpy as np
import pytest

from kickline.io_utils import (
    imread_unicode,
    imwrite_unicode,
    open_video,
    resolve_path,
    video_info,
)


def test_resolve_path_existing(tmp_path: Path) -> None:
    """存在する通常パスがそのまま解決されることを確認する。"""
    target = tmp_path / "sample.txt"
    target.write_text("ok", encoding="utf-8")

    resolved = resolve_path(target)
    assert resolved == target
    assert resolved.read_text(encoding="utf-8") == "ok"


def test_resolve_path_nfd_to_nfc(tmp_path: Path) -> None:
    """NFD 名で作成されたファイルを NFC 名のパスで解決できることを確認する。"""
    base_name = "テスト動画_がぎぐげご_パピプペポ.txt"
    nfd_name = unicodedata.normalize("NFD", base_name)
    nfc_name = unicodedata.normalize("NFC", base_name)
    assert nfd_name != nfc_name

    nfd_file = tmp_path / nfd_name
    nfd_file.write_text("nfd content", encoding="utf-8")

    nfc_query = tmp_path / nfc_name
    resolved = resolve_path(nfc_query)

    assert resolved.exists()
    assert unicodedata.normalize("NFC", resolved.name) == nfc_name
    assert resolved.read_text(encoding="utf-8") == "nfd content"


def test_resolve_path_nfd_parent_dir(tmp_path: Path) -> None:
    """親ディレクトリも NFD 名のケースで NFC パスから解決できることを確認する。"""
    dir_base = "データ_ガギ"
    file_base = "動画_バビ.txt"

    nfd_dir = tmp_path / unicodedata.normalize("NFD", dir_base)
    nfd_dir.mkdir()
    nfd_file = nfd_dir / unicodedata.normalize("NFD", file_base)
    nfd_file.write_text("nested", encoding="utf-8")

    nfc_query = (
        tmp_path
        / unicodedata.normalize("NFC", dir_base)
        / unicodedata.normalize("NFC", file_base)
    )
    resolved = resolve_path(nfc_query)
    assert resolved.exists()
    assert resolved.read_text(encoding="utf-8") == "nested"


def test_resolve_path_not_found(tmp_path: Path) -> None:
    """存在しないパスで FileNotFoundError が送出されることを確認する。"""
    with pytest.raises(FileNotFoundError):
        resolve_path(tmp_path / "存在しないファイル.mp4")


def test_imread_imwrite_unicode_roundtrip(tmp_path: Path) -> None:
    """日本語パスでの画像書き出しと読み込みの往復が一致することを確認する。"""
    img_path = tmp_path / "日本語ディレクトリ" / "寸法基準_テスト画像_だぢづでど.png"
    original = np.zeros((24, 32, 3), dtype=np.uint8)
    original[:, :, 0] = 50
    original[4:12, 8:20, 1] = 200
    original[:, :, 2] = 120

    ok = imwrite_unicode(img_path, original)
    assert ok is True
    assert img_path.exists()

    loaded = imread_unicode(img_path)
    assert loaded.shape == original.shape
    assert loaded.dtype == original.dtype
    assert np.array_equal(loaded, original)


def test_imread_unicode_nfd_filename(tmp_path: Path) -> None:
    """NFD 名で保存された画像を NFC パスで読み込めることを確認する。"""
    name = "基準画像_ガギグ.png"
    nfd_path = tmp_path / unicodedata.normalize("NFD", name)
    nfc_path = tmp_path / unicodedata.normalize("NFC", name)

    original = np.full((10, 16, 3), 128, dtype=np.uint8)
    imwrite_unicode(nfd_path, original)

    loaded = imread_unicode(nfc_path)
    assert np.array_equal(loaded, original)


def test_open_video_fallback_and_video_info(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VideoCapture が元パスを開けない場合に一時ファイル経由で開き直せることを確認する。"""
    video_path = tmp_path / "走行動画_テスト.mp4"
    video_path.write_bytes(b"dummy-video-bytes")

    opened_paths: list[str] = []

    class FakeCapture:
        """テスト用のダミー VideoCapture。"""

        def __init__(self, path_str: str, opened: bool) -> None:
            self.path_str = path_str
            self._opened = opened

        def isOpened(self) -> bool:  # noqa: N802
            return self._opened

        def release(self) -> None:
            self._opened = False

        def get(self, prop_id: int) -> float:
            props = {
                cv2.CAP_PROP_FRAME_COUNT: 300.0,
                cv2.CAP_PROP_FPS: 30.0,
                cv2.CAP_PROP_FRAME_WIDTH: 1280.0,
                cv2.CAP_PROP_FRAME_HEIGHT: 720.0,
            }
            return props.get(prop_id, 0.0)

    def fake_video_capture(path_str: str) -> FakeCapture:
        opened_paths.append(path_str)
        # 1回目（元の日本語パス）は失敗し、2回目（ASCII 一時パス）で成功する想定
        is_ascii_fallback = len(opened_paths) > 1 and Path(path_str).name.isascii()
        return FakeCapture(path_str, opened=is_ascii_fallback)

    monkeypatch.setattr(cv2, "VideoCapture", fake_video_capture)

    cap = open_video(video_path)
    try:
        assert len(opened_paths) == 2
        assert Path(opened_paths[1]).exists()
        info = video_info(cap)
        assert info == {
            "frame_count": 300,
            "fps": 30.0,
            "width": 1280,
            "height": 720,
            "duration_s": 10.0,
        }
    finally:
        cap.release()


def test_open_video_raises_when_all_attempts_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """元パス・一時ファイルともに開けない場合に RuntimeError となることを確認する。"""
    video_path = tmp_path / "破損動画.mp4"
    video_path.write_bytes(b"broken")

    class ClosedCapture:
        """常に未オープン状態を返すダミー VideoCapture。"""

        def isOpened(self) -> bool:  # noqa: N802
            return False

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: ClosedCapture())

    with pytest.raises(RuntimeError):
        open_video(video_path)
