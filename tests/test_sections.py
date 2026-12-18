"""sections モジュールの単体テスト。"""

from __future__ import annotations

import pytest

from kickline.sections import Section, compute_sections, section_of


def test_compute_sections_whole() -> None:
    """whole モードで動画全体が 1 区間になること。"""
    cfg = {"section": {"mode": "whole", "manual": []}}
    sections = compute_sections(cfg, frame_count=1500, fps=30.0)
    assert sections == [Section(name="全体", start_frame=0, end_frame=1500)]


def test_compute_sections_manual_basic() -> None:
    """manual モードで秒がフレーム番号（round(s * fps)）に変換されること。"""
    cfg = {
        "section": {
            "mode": "manual",
            "manual": [
                {"name": "スタート〜POINT1", "start_s": 3.0, "end_s": 20.5},
                {"name": "POINT1〜POINT2", "start_s": 20.5, "end_s": 35.0},
            ],
        }
    }
    sections = compute_sections(cfg, frame_count=1200, fps=30.0)
    assert sections == [
        Section(name="スタート〜POINT1", start_frame=90, end_frame=615),
        Section(name="POINT1〜POINT2", start_frame=615, end_frame=1050),
    ]


def test_compute_sections_manual_clip() -> None:
    """manual モードで範囲外の秒が 0..frame_count にクリップされること。"""
    cfg = {
        "section": {
            "mode": "manual",
            "manual": [
                {"name": "クリップ区間", "start_s": -5.0, "end_s": 999.0},
            ],
        }
    }
    sections = compute_sections(cfg, frame_count=300, fps=30.0)
    assert sections == [Section(name="クリップ区間", start_frame=0, end_frame=300)]


def test_compute_sections_green_not_implemented() -> None:
    """green モードは NotImplementedError を送出すること。"""
    cfg = {"section": {"mode": "green", "manual": []}}
    with pytest.raises(NotImplementedError, match="緑線による自動判定は未実装です"):
        compute_sections(cfg, frame_count=100, fps=30.0)


def test_compute_sections_invalid_mode() -> None:
    """未対応のモードは ValueError を送出すること。"""
    cfg = {"section": {"mode": "unknown", "manual": []}}
    with pytest.raises(ValueError):
        compute_sections(cfg, frame_count=100, fps=30.0)


@pytest.mark.parametrize(
    "start_s,end_s",
    [
        (10.0, 10.0),
        (15.0, 10.0),
        (20.0, 30.0),   # どちらも frame_count=300 (10s) にクリップされて start == end
        (-10.0, -1.0),  # どちらも 0 にクリップされて start == end
    ],
)
def test_compute_sections_manual_start_ge_end(start_s: float, end_s: float) -> None:
    """manual モードで start_frame >= end_frame のとき ValueError を送出すること。"""
    cfg = {
        "section": {
            "mode": "manual",
            "manual": [{"name": "不正区間", "start_s": start_s, "end_s": end_s}],
        }
    }
    with pytest.raises(ValueError):
        compute_sections(cfg, frame_count=300, fps=30.0)


def test_compute_sections_invalid_frame_count_and_fps() -> None:
    """負の frame_count や非正の fps（manual モード）で ValueError を送出すること。"""
    with pytest.raises(ValueError):
        compute_sections({"section": {"mode": "whole"}}, frame_count=-1, fps=30.0)

    cfg_manual = {
        "section": {
            "mode": "manual",
            "manual": [{"name": "区間1", "start_s": 0.0, "end_s": 1.0}],
        }
    }
    with pytest.raises(ValueError):
        compute_sections(cfg_manual, frame_count=100, fps=0.0)


def test_section_of() -> None:
    """section_of が半開区間 [start_frame, end_frame) で最初の区間名を返すこと。"""
    sections = [
        Section(name="区間A", start_frame=10, end_frame=20),
        Section(name="区間B", start_frame=15, end_frame=30),
    ]
    assert section_of(9, sections) == ""
    assert section_of(10, sections) == "区間A"
    assert section_of(15, sections) == "区間A"  # 重複時は最初の区間
    assert section_of(19, sections) == "区間A"
    assert section_of(20, sections) == "区間B"  # end_frame は含まない
    assert section_of(29, sections) == "区間B"
    assert section_of(30, sections) == ""
