"""scripts/summaria_json_to_csv.py のテスト。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from summaria_json_to_csv import clean_snippet, fi_codes, ipc_codes, main  # noqa: E402


def doc(app_no: str, pub: str, ipc, date: str = "2020-01-01") -> dict:
    return {"publication_no": [pub, "特開2020-000001"], "application_no": app_no, "title": "通信装置",
            "applicants": ["A社", "B大学"], "application_date": date, "publication_date": "2021-07-01",
            "ipc": ipc, "fi": ["H", "H04", "H04L", "H04L12", "H04L12/42", "H04L12/42@Z", "H04L12/42,100"],
            "snippet": "<SDO ABJ>(57)【要約】<BR>【課題】  基地局Ｘ<SUB>k</SUB>を制御する。", "legal_status": "登録"}


def test_ipc_codes_keeps_groups_only():
    tokens = ["H", "H04", "H04L", "H04L12", "H04L12/42", "H04L12/437", "G06F", "G06F17", "G06F17/60"]
    assert ipc_codes(tokens) == ["H04L 12/42", "H04L 12/437", "G06F 17/60"]
    assert ipc_codes(["H", "H04", "H04W"]) == ["H04W"]
    assert ipc_codes(None) == []


def test_fi_codes_drop_extensions():
    assert fi_codes(["H04L12/42", "H04L12/42@Z", "H04L12/42,100", "H04L"]) == ["H04L12/42"]


def test_clean_snippet():
    assert clean_snippet("<SDO ABJ>(57)【要約】<BR>【課題】  基地局Ｘ<SUB>k</SUB>を制御") == "【課題】 基地局Ｘkを制御"
    assert clean_snippet(None) == ""


def test_main_merges_and_dedupes(tmp_path):
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    a.write_text(json.dumps({"docs": [doc("特願1", "特許1", ["H04L12/42"], "2019-05-01"),
                                      doc("特願2", "特許2", ["H04W"])]}, ensure_ascii=False), encoding="utf-8")
    b.write_text(json.dumps({"docs": [doc("特願2", "特許2", ["H04W"])]}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "out.csv"
    assert main([str(out), str(a), str(b)]) == 0
    df = pd.read_csv(out, encoding="utf-8-sig")
    assert list(df["公報番号"]) == ["特許1", "特許2"]       # 出願日の順、重複は 1 件
    assert df.loc[0, "IPC"] == "H04L 12/42"
    assert df.loc[0, "出願人"] == "A社;B大学"
    assert df.loc[0, "全公報番号"] == "特許1;特開2020-000001"
    assert df.loc[1, "IPC"] == "H04W"


def test_main_rejects_empty(tmp_path):
    p = tmp_path / "e.json"
    p.write_text('{"docs": []}', encoding="utf-8")
    assert main([str(tmp_path / "o.csv"), str(p)]) == 1


def test_clean_snippet_drops_granted_header_and_cut_fragment():
    assert clean_snippet("【要約】 （修正有）<BR>【課題】位置を取得する。") == "【課題】位置を取得する。"
    assert clean_snippet("57)【要約】<BR>【課題】システムを提供する。") == "【課題】システムを提供する。"


def test_karesanscape_format_maps_every_column(tmp_path):
    """--format karesanscape の CSV は、KareSanScape Studio の列の自動対応で全部の列が埋まる。"""
    from ontomap.app.engine import guess_mapping

    d = doc("特願2020-1", "特許1", ["H04L12/42"])
    d["snippet"] = "(57)【要約】<BR>【課題】基地局を制御する。</br>【解決手段】受信レベルで切り替える。</br>【選択図】図１"
    src = tmp_path / "r.json"
    src.write_text(json.dumps({"docs": [d]}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "k.csv"
    assert main(["--format", "karesanscape", str(out), str(src)]) == 0
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert df.loc[0, "課題"] == "基地局を制御する。"
    assert df.loc[0, "解決手段"] == "受信レベルで切り替える。"
    assert df.loc[0, "サマリアのリンク"].endswith("特許1")
    m = guess_mapping(list(df.columns))
    assert m == {"title": "発明の名称", "abstract": "要約", "problem": "課題", "solution": "解決手段", "applicants": "出願人",
                 "filing_date": "出願日", "ipc": "IPC", "fi": "FI", "pub_number": "公報番号"}
