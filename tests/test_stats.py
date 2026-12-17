"""統計の集計（stats.py）・ダッシュボード（dashboard.py）・CLI の出力のテスト。"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sample"))

from patentmap import cli  # noqa: E402
from patentmap import stats as S  # noqa: E402
from patentmap.dashboard import build_payload, write_dashboard  # noqa: E402
from patentmap.loader import detect_columns, load_aliases, split_applicants, standardize  # noqa: E402


def small_docs() -> pd.DataFrame:
    """手で数えられる 6 件の文献。"""
    raw = pd.DataFrame({
        "公報番号": ["P1", "P2", "P3", "P4", "P5", "P6"],
        "発明の名称": ["基地局の制御", "基地局のアンテナ", "決済の方法", "電池の製造", "電池の材料", "ロボット"],
        "出願人": ["A社", "A社;B大学", "A社", "C社;A社", "Ａ社（旧）", "B大学"],
        "出願日": ["2018-04-01", "2019-05-01", "2020-06-01", "2021-07-01", "2023-08-01", ""],
        "IPC": ["H04W 16/28", "H04W 16/28; H01Q 3/26", "G06Q 30/02", "H01M 10/44,H01M 4/00", "H01M 4/00", "B25J 11/00"],
        "法的状態": ["登録", "登録", "取下", "審査中", "審査中", ""],
    })
    docs, _ = standardize(raw)
    return S.prepare(docs, {"Ａ社（旧）": "A社"})


# ---------- 入力 ----------
def test_split_applicants_keeps_order_and_dedupes():
    assert split_applicants("A社;B大学；A社") == ["A社", "B大学"]
    assert split_applicants("C社、D社 | E社") == ["C社", "D社", "E社"]
    assert split_applicants(None) == []
    assert split_applicants("") == []


def test_detect_status_and_underscore_columns():
    m = detect_columns(["publication_no", "title", "applicants", "publication_date", "legal_status"])
    assert m["id"] == "publication_no"
    assert m["date"] == "publication_date"
    assert m["status"] == "legal_status"
    assert detect_columns(["文献番号", "発明の名称", "出願人", "法的状態"])["status"] == "法的状態"


def test_load_aliases(tmp_path):
    p = tmp_path / "aliases.csv"
    p.write_text("元の表記,まとめる先\nサンプルモバイル株式会社,サンプル通信株式会社\n , X\n", encoding="utf-8")
    assert load_aliases(p) == {"サンプルモバイル株式会社": "サンプル通信株式会社"}
    assert load_aliases(None) == {}


# ---------- IPC ----------
def test_parse_ipc_variants():
    assert S.parse_ipc("H04W16/28,A; Ｇ０６Ｑ　３０／０２，３１０  H04W") == ["H04W 16/28", "G06Q 30/02", "H04W"]
    assert S.parse_ipc("H04W 16/28; H04W 16/28") == ["H04W 16/28"]
    assert S.parse_ipc("") == []
    assert S.parse_ipc(None) == []


def test_ipc_level():
    assert S.ipc_level("H04W 16/28", "section") == "H"
    assert S.ipc_level("H04W 16/28", "class") == "H04"
    assert S.ipc_level("H04W 16/28", "subclass") == "H04W"
    assert S.ipc_level("H04W 16/28", "maingroup") == "H04W 16/00"
    assert S.ipc_level("H04W", "maingroup") is None


# ---------- 集計 ----------
def test_prepare_applies_aliases():
    d = small_docs()
    assert d.loc[d["id"] == "P5", "applicants_list"].iloc[0] == ["A社"]
    assert d.loc[d["id"] == "P4", "applicant_first"].iloc[0] == "C社"


def test_year_counts_totals():
    d = small_docs()
    y = S.year_counts(d)
    assert y["n"].sum() == 5            # 年の無い P6 は除く
    assert list(y["year"]) == [2018, 2019, 2020, 2021, 2022, 2023]
    assert y.loc[y["year"] == 2022, "n"].iloc[0] == 0   # 出願の無い年も 0 で並べる
    assert y["cumulative"].iloc[-1] == 5
    assert y.loc[y["year"] == 2019, "joint"].iloc[0] == 1
    assert list(y["incomplete"]) == [False, False, False, False, True, True]


def test_applicant_ranking_counts_coapplicants():
    r = S.applicant_ranking(small_docs(), recent_years=3).set_index("applicant")
    assert r.loc["A社", "n"] == 5        # P1〜P5（P5 は名寄せで A社）
    assert r.loc["A社", "n_first"] == 4  # P4 の筆頭は C社
    assert r.loc["A社", "joint"] == 2
    assert r.loc["B大学", "n"] == 2
    assert r.loc["A社", "first_year"] == 2018 and r.loc["A社", "last_year"] == 2023
    # 直近 3 年 = 2021〜2023、その前 = 2018〜2020
    assert r.loc["A社", "recent_n"] == 2 and r.loc["A社", "prev_n"] == 3
    assert r.loc["A社", "growth"] == pytest.approx(2 / 3)
    assert r.loc["A社", "top_ipc"].startswith("H01M") or r.loc["A社", "top_ipc"].startswith("H04W")


def test_ipc_counts_count_each_doc_once_per_code():
    d = small_docs()
    sub = S.ipc_counts(d, "subclass").set_index("code")
    assert sub.loc["H01M", "n"] == 2     # P4 は H01M を 2 つ持つが 1 件
    assert sub.loc["H04W", "n"] == 2
    sec = S.ipc_counts(d, "section").set_index("code")
    assert sec.loc["H", "n"] == 4 and sec.loc["H", "section_name"] == "電気"
    mg = S.ipc_counts(d, "maingroup").set_index("code")
    assert mg.loc["H01M 4/00", "n"] == 2


def test_coapplicant_pairs_and_status():
    d = small_docs()
    pairs = S.coapplicant_pairs(d)
    got = {(a, b): n for a, b, n in pairs[["applicant_a", "applicant_b", "n"]].itertuples(index=False)}
    assert got == {("A社", "B大学"): 1, ("A社", "C社"): 1}
    st = S.status_counts(d).set_index("status")
    assert st.loc["登録", "n"] == 2 and st.loc["審査中", "n"] == 2 and "" not in st.index


def test_summary_values():
    s = S.summary(small_docs(), recent_years=3)
    assert s["documents"] == 6
    assert s["applicants"] == 3
    assert s["joint_rate"] == pytest.approx(2 / 6)
    assert (s["year_min"], s["year_max"]) == (2018, 2023)
    assert s["no_year"] == 1
    assert s["with_ipc"] == 6


def test_matrices_shape():
    d = small_docs()
    m = S.applicant_year_matrix(d, top=2)
    assert list(m.index) == ["A社", "B大学"]
    assert m.loc["A社"].sum() == 5
    mi = S.applicant_ipc_matrix(d, "subclass", top_app=3, top_ipc=3)
    assert mi.loc["A社", "H04W"] == 2


# ---------- ダッシュボード ----------
def test_payload_matches_docs():
    d = small_docs()
    p = build_payload(d, "t")
    assert len(p["docs"]["id"]) == 6
    assert p["apps"][0] == "A社"                         # 件数の多い順
    i = p["docs"]["id"].index("P2")
    assert [p["apps"][k] for k in p["docs"]["ap"][i]] == ["A社", "B大学"]
    assert [p["codes"][k] for k in p["docs"]["ipc"][i]] == ["H04W 16/28", "H01Q 3/26"]
    assert p["docs"]["yr"][p["docs"]["id"].index("P6")] is None
    assert p["docs"]["st"][p["docs"]["id"].index("P6")] == -1
    assert p["docs"]["cl"] == [] and p["clusters"] == []


def test_dashboard_html_escapes_and_relabels_year(tmp_path):
    d = small_docs()
    d.loc[0, "title"] = "</script><b>x"
    path = write_dashboard(d, tmp_path / "dash.html", "題名 <テスト>", year_label="公開年")
    html = path.read_text(encoding="utf-8")
    assert "<title>題名 &lt;テスト&gt;</title>" in html
    assert "</script><b>x" not in html
    assert "公開年" in html and "出願年" not in html
    payload = json.loads(re.search(r"const P = (\{.*?\});\n", html, re.S).group(1).replace("<\\/", "</"))
    assert payload["incompleteYears"] == 0


# ---------- CLI ----------
def test_cli_no_map_writes_dashboard_and_stats(tmp_path):
    from make_sample import make
    df = make(200, seed=3)
    src = tmp_path / "in.csv"
    df.to_csv(src, index=False, encoding="utf-8-sig")
    aliases = tmp_path / "aliases.csv"
    aliases.write_text("元,先\n架空モバイル株式会社,サンプル通信株式会社\n", encoding="utf-8")
    out = tmp_path / "out"
    assert cli.main([str(src), "-o", str(out), "--no-map", "--applicant-aliases", str(aliases)]) == 0
    assert not (out / "patent_map.html").exists()
    html = (out / "dashboard.html").read_text(encoding="utf-8")
    payload = json.loads(re.search(r"const P = (\{.*?\});\n", html, re.S).group(1).replace("<\\/", "</"))
    assert len(payload["docs"]["id"]) == len(df)
    assert "架空モバイル株式会社" not in payload["apps"]
    for name in ["summary", "yearly", "applicants", "applicant_year", "coapplicants",
                 "ipc_section", "ipc_subclass", "ipc_maingroup", "ipc_year", "applicant_ipc", "status"]:
        assert (out / "stats" / f"{name}.csv").exists(), name
    yearly = pd.read_csv(out / "stats" / "yearly.csv", encoding="utf-8-sig")
    assert yearly["件数"].sum() == len(df)
    apps = pd.read_csv(out / "stats" / "applicants.csv", encoding="utf-8-sig")
    assert "架空モバイル株式会社" not in set(apps["出願人"])


def test_cli_rejects_no_outputs(tmp_path):
    # 地図・ダッシュボード・言語処理をすべて止めると、何も出力しないのでエラーにする
    assert cli.main([str(ROOT / "sample" / "sample_patents.csv"), "-o", str(tmp_path), "--no-map", "--no-dashboard",
                     "--no-text"]) == 1
