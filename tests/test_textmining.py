"""patentmap.textmining（ワードクラウド・共起ネットワーク・オントロジー）のテスト。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from patentmap.cli import main
from patentmap.stats import prepare
from patentmap.textmining import (TextMiningConfig, analyze, find_japanese_font, term_type, wordcloud_png,
                                  write_textmining, write_textmining_csv)

ROOT = Path(__file__).resolve().parents[1]


def _docs(n: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(n):
        if i % 2 == 0:
            t, a, ipc = "小型基地局の制御", "小型基地局と無線基地局がビームを送信し、セルの干渉を抑える。", "H04W 16/00"
        else:
            t, a, ipc = "決済端末の認証", "決済端末が利用者の顔画像で認証を行い、ポイントを付与する。", "G06Q 20/00"
        rows.append({"id": f"P{i}", "title": t, "abstract": a, "claims": "", "applicant": "A社" if i % 3 else "A社;B大学",
                     "year": 2015 + i % 10, "ipc": ipc, "status": ""})
    return prepare(pd.DataFrame(rows))


def test_term_type_rules():
    assert term_type("小型基地局", "一般") == "装置・構成"
    assert term_type("位置情報", "一般") == "情報・信号"
    assert term_type("送信", "サ変接続") == "処理・動作"
    assert term_type("LTE", "英字") == "略語・規格"
    assert term_type("品質", "一般") == "概念・属性"


def test_analyze_builds_hierarchy_network_and_relations():
    res = analyze(_docs(), TextMiningConfig(min_df=3, min_cooc=3))
    info = res["ontology"]["info"]
    # 上位語: 複合語の末尾が一致する最も長い語
    assert info["小型基地局"]["parent"] == "基地局"
    assert info["無線基地局"]["parent"] == "基地局"
    assert "小型基地局" in info["基地局"]["children"]
    # 分類: 基地局の文献は H04W に偏る
    assert [x["code"] for x in info["基地局"]["ipc"]] == ["H04W"]
    assert info["基地局"]["ipc"][0]["title"] == "無線通信ネットワーク"
    # 共起ネットワーク: 包含の組（基地局・小型基地局）はつながない
    edges = {(e["a"], e["b"]) for e in res["network"]["edges"]}
    assert all(not (a in b or b in a) for a, b in edges)
    assert res["network"]["nodes"] and res["network"]["communities"]
    # 決済と基地局は別のまとまり
    comm = {x["term"]: x["comm"] for x in res["network"]["nodes"]}
    if "決済端末" in comm and "ビーム" in comm:
        assert comm["決済端末"] != comm["ビーム"]
    # 種類 → 語 の階層の根は種類
    roots = [x for x in res["ontology"]["tree"] if not x["parent"]]
    assert roots and all(x["id"].startswith("type:") for x in roots)
    # 索引から文献に戻れる
    assert len(res["index"]["小型基地局"]) == 20


def test_wordcloud_and_outputs(tmp_path):
    font = find_japanese_font()
    if font:
        assert wordcloud_png({"基地局": 10, "決済": 5}, font)
    assert wordcloud_png({}, font) is None
    path, res = write_textmining(_docs(), tmp_path / "t.html", "テスト", cfg=TextMiningConfig(min_df=3))
    html = path.read_text(encoding="utf-8")
    assert "共起ネットワーク" in html and "小型基地局" in html
    files = write_textmining_csv(res, tmp_path / "tm")
    assert {f.name for f in files} == {"terms.csv", "cooccurrence.csv", "ontology_relations.csv"}
    rel = pd.read_csv(tmp_path / "tm" / "ontology_relations.csv", encoding="utf-8-sig")
    assert ((rel["語"] == "小型基地局") & (rel["関係"] == "の一種（上位語）") & (rel["相手"] == "基地局")).any()


def test_cli_writes_three_pages_with_links(tmp_path):
    out = tmp_path / "o"
    assert main([str(ROOT / "sample" / "sample_patents.csv"), "-o", str(out), "--title", "T"]) == 0
    for name in ("patent_map.html", "dashboard.html", "textmining.html"):
        assert (out / name).exists()
    html = (out / "textmining.html").read_text(encoding="utf-8")
    assert '"href": "patent_map.html"' in html and '"href": "dashboard.html"' in html
    assert (out / "textmining" / "terms.csv").exists()
    out2 = tmp_path / "o2"
    assert main([str(ROOT / "sample" / "sample_patents.csv"), "-o", str(out2), "--no-map", "--no-dashboard"]) == 0
    assert (out2 / "textmining.html").exists() and not (out2 / "dashboard.html").exists()
