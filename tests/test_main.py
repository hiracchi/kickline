"""__main__ モジュールの単体テスト。"""

from __future__ import annotations

from pathlib import Path
import unicodedata

from kickline.__main__ import default_out_dir


def test_default_out_dir_normalizes_nfd_stem_to_nfc(tmp_path: Path) -> None:
    """NFD 名の動画パスから生成される既定出力先フォルダ名が NFC に正規化されることを確認する。"""
    base_stem = "テスト動画_データ_バビブベボ"
    nfd_stem = unicodedata.normalize("NFD", base_stem)
    nfc_stem = unicodedata.normalize("NFC", base_stem)
    assert nfd_stem != nfc_stem

    video_path = tmp_path / f"{nfd_stem}.mp4"
    out_dir = default_out_dir(video_path)

    assert out_dir.parent == tmp_path
    assert out_dir.name == f"{nfc_stem}_result"
    assert unicodedata.is_normalized("NFC", out_dir.name)


def test_default_out_dir_preserves_parent_path(tmp_path: Path) -> None:
    """親ディレクトリが NFD 名であっても親パス自体は変更されないことを確認する。"""
    nfd_parent = tmp_path / unicodedata.normalize("NFD", "データフォルダ")
    nfd_video = nfd_parent / unicodedata.normalize("NFD", "動画_デ.mp4")

    out_dir = default_out_dir(nfd_video)

    assert out_dir.parent == nfd_parent
    assert out_dir.name == unicodedata.normalize("NFC", "動画_デ_result")
    assert unicodedata.is_normalized("NFC", out_dir.name)
