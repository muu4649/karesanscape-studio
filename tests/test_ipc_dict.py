"""patentmap.ipc_dict（IPC の説明の辞書）と scripts/build_ipc_dict.py のテスト。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from patentmap.ipc_dict import describe, describe_many, load_titles, short_title
from patentmap.stats import ipc_counts, prepare

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_ipc_dict import normalize_code, normalize_title  # noqa: E402


def test_dictionary_has_all_levels():
    t = load_titles()
    assert len(t) > 80000
    assert t["H"] == "電気"
    assert t["H04"] == "電気通信技術"
    assert describe("H04M") == "電話通信"
    assert describe("H04W") == "無線通信ネットワーク"       # 括弧の注記は短い説明から除く
    assert "H04H" in t["H04W"]                              # 原文には残る
    assert describe("H04B 7/00").startswith("無線伝送方式")
    assert describe("H04L 12/437") == "リングの故障分離または再構成"
    assert describe("Z99Z") == ""


def test_short_title_and_limit():
    assert short_title("選択(スイッチ、リレー、セレクタH01H；無線通信ネットワークH04W)") == "選択"
    assert short_title("A(B(C)D)E") == "AE"
    assert short_title("あいうえおかきくけこ", 5) == "あいうえ…"
    assert set(describe_many(["H04M", "Z99Z"])) == {"H04M"}


def test_build_helpers():
    assert normalize_code("Ｈ０４Ｍ") == ("H04M", "subclass")
    assert normalize_code("H01B   1/00") == ("H01B 1/00", "maingroup")
    assert normalize_code("H01B   1/02") == ("H01B 1/02", "group")
    assert normalize_code("＜注＞") is None
    assert normalize_title("選択（Ｈ０１Ｈ；Ｈ０４Ｗ）［１，２００９．０１］") == "選択(H01H；H04W)"


def test_ipc_counts_has_title():
    docs = prepare(pd.DataFrame({"id": ["a", "b"], "title": ["x", "y"], "abstract": ["", ""], "claims": ["", ""],
                                 "applicant": ["A", "B"], "year": [2020, 2021], "ipc": ["H04M 1/00", "H04W 4/00"],
                                 "status": ["", ""]}))
    df = ipc_counts(docs, "subclass")
    assert dict(zip(df["code"], df["title"])) == {"H04M": "電話通信", "H04W": "無線通信ネットワーク"}
