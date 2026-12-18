"""解析区間（セクション）の定義と判定モジュール。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass
class Section:
    """動画内の 1 解析区間を表すデータクラス。

    半開区間 ``[start_frame, end_frame)`` として扱う。

    Attributes:
        name: 区間名（例: ``"全体"``, ``"スタート〜POINT1"``）。
        start_frame: 開始フレーム番号（この値を含む）。
        end_frame: 終了フレーム番号（この値を含まない）。
    """

    name: str
    start_frame: int
    end_frame: int


def compute_sections(
    cfg: dict[str, Any],
    frame_count: int,
    fps: float,
) -> list[Section]:
    """設定辞書から解析区間のリストを生成する。

    Args:
        cfg: 設定辞書（``section.mode`` および ``section.manual`` を参照）。
        frame_count: 動画の総フレーム数。
        fps: 動画のフレームレート [fps]。

    Returns:
        :class:`Section` のリスト。

    Raises:
        NotImplementedError: ``mode == "green"`` が指定された場合。
        ValueError: 不正なモード、不正なフレーム数・FPS、または
            クリップ後に ``start_frame >= end_frame`` となる区間がある場合。
    """
    if frame_count < 0:
        raise ValueError(f"frame_count は 0 以上である必要があります: {frame_count}")

    section_cfg = cfg.get("section", {})
    if not isinstance(section_cfg, dict):
        raise ValueError("設定の section 項目が辞書ではありません。")

    mode = section_cfg.get("mode", "whole")

    if mode == "whole":
        return [Section(name="全体", start_frame=0, end_frame=int(frame_count))]

    if mode == "manual":
        if fps <= 0:
            raise ValueError(f"manual モードでは fps が正の値である必要があります: {fps}")

        manual_list = section_cfg.get("manual", [])
        if not isinstance(manual_list, list):
            raise ValueError("設定の section.manual はリストである必要があります。")

        sections: list[Section] = []
        for idx, item in enumerate(manual_list):
            if not isinstance(item, dict):
                raise ValueError(f"section.manual[{idx}] は辞書である必要があります。")
            if "name" not in item or "start_s" not in item or "end_s" not in item:
                raise ValueError(
                    f"section.manual[{idx}] には name, start_s, end_s が必要です。"
                )

            name = str(item["name"])
            start_s = float(item["start_s"])
            end_s = float(item["end_s"])

            start_frame = max(0, min(int(frame_count), int(round(start_s * fps))))
            end_frame = max(0, min(int(frame_count), int(round(end_s * fps))))

            if start_frame >= end_frame:
                raise ValueError(
                    f"区間 {name!r} の範囲が不正です"
                    f"（start_frame={start_frame} >= end_frame={end_frame}）。"
                )

            sections.append(
                Section(name=name, start_frame=start_frame, end_frame=end_frame)
            )
        return sections

    if mode == "green":
        raise NotImplementedError("緑線による自動判定は未実装です")

    raise ValueError(f"未対応の区間モードです: {mode!r}")


def section_of(frame: int, sections: Sequence[Section]) -> str:
    """指定フレームが属する最初の区間名を返す。

    Args:
        frame: フレーム番号。
        sections: 判定対象となる :class:`Section` の列。

    Returns:
        該当する最初の区間名。いずれの区間にも属さない場合は空文字 ``""``。
    """
    for sec in sections:
        if sec.start_frame <= frame < sec.end_frame:
            return sec.name
    return ""
