"""patentmap の単体テストと、通しの動作確認。"""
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

from patentmap.labeling import NOISE, ctfidf_terms, make_labels, pick_label_terms  # noqa: E402
from patentmap.loader import detect_columns, first_applicant, parse_year, read_table, standardize  # noqa: E402
from patentmap.pipeline import MapConfig, build_map, relabel_by_size  # noqa: E402
from patentmap.textproc import PatentTokenizer, normalize_text  # noqa: E402


# ---------- loader ----------
def test_detect_columns_jplatpat_style():
    cols = ["文献番号", "出願日", "発明の名称", "出願人/権利者", "要約", "FI"]
    m = detect_columns(cols)
    assert m["id"] == "文献番号"
    assert m["title"] == "発明の名称"
    assert m["abstract"] == "要約"
    assert m["applicant"] == "出願人/権利者"
    assert m["date"] == "出願日"
    assert m["ipc"] == "FI"
    assert m["claims"] is None


def test_detect_columns_english_and_override():
    cols = ["Publication Number", "Title", "Abstract", "Current Assignee", "Application Date", "Memo"]
    m = detect_columns(cols, overrides={"ipc": "Memo"})
    assert m["id"] == "Publication Number"
    assert m["applicant"] == "Current Assignee"
    assert m["ipc"] == "Memo"
    with pytest.raises(KeyError):
        detect_columns(cols, overrides={"title": "存在しない列"})


@pytest.mark.parametrize("value, year", [
    ("2019/01/23", 2019), ("20190123", 2019), ("2020-07", 2020), ("２０２１年３月", 2021), ("", None), (None, None),
])
def test_parse_year(value, year):
    assert parse_year(value) == year


def test_first_applicant():
    assert first_applicant("A株式会社;B株式会社") == "A株式会社"
    assert first_applicant("A株式会社、B大学") == "A株式会社"
    assert first_applicant("") == ""


def test_read_table_cp932(tmp_path):
    df = pd.DataFrame({"公報番号": ["特開1"], "発明の名称": ["無線基地局"], "要約": ["基地局が送る"]})
    p = tmp_path / "x.csv"
    df.to_csv(p, index=False, encoding="cp932")
    got = read_table(p)
    assert list(got.columns) == ["公報番号", "発明の名称", "要約"]


def test_standardize_drops_duplicates_and_empty():
    raw = pd.DataFrame({
        "公報番号": ["A", "A", "B", "C"],
        "発明の名称": ["無線", "無線", "", "決済"],
        "要約": ["基地局", "基地局", "", "ポイント"],
    })
    df, m = standardize(raw)
    assert df["id"].tolist() == ["A", "C"]
    assert m["applicant"] is None


def test_standardize_requires_text_column():
    with pytest.raises(ValueError):
        standardize(pd.DataFrame({"番号": ["1"], "日付": ["2020"]}))


# ---------- textproc ----------
@pytest.fixture(scope="module")
def tok():
    return PatentTokenizer()


def test_compound_nouns(tok):
    words = tok.tokenize("無線基地局が端末へビームを送信する。")
    assert "無線基地局" in words
    assert "基地局" in words  # 構成語も出る
    assert "ビーム" in words


def test_stopwords_removed(tok):
    words = tok.tokenize("【課題】本発明は、前記装置を提供する。")
    for w in ["本発明", "前記", "装置", "提供", "課題"]:
        assert w not in words


def test_claim_phrases_removed(tok):
    words = tok.tokenize("前記判断手段は取得手順を実行し、当該端末へ通知する。OF")
    assert not [w for w in words if w.startswith(("前記", "当該")) or w.endswith("手順")]
    assert "OF" not in words


def test_ascii_terms(tok):
    words = tok.tokenize("５Ｇと LTE と HAPS による通信")
    assert {"5G", "LTE", "HAPS"} <= set(words)


def test_normalize_removes_reference_numerals():
    assert "10" not in normalize_text("端末（10）と基地局(20a)")


# ---------- labeling ----------
def test_ctfidf_picks_distinctive_terms():
    tokens = [["基地局", "ビーム", "通信"]] * 5 + [["決済", "ポイント", "通信"]] * 5
    labels = [0] * 5 + [1] * 5
    terms = ctfidf_terms(tokens, labels)
    top0 = [t for t, _ in terms[0][:2]]
    top1 = [t for t, _ in terms[1][:2]]
    assert set(top0) == {"基地局", "ビーム"}
    assert set(top1) == {"決済", "ポイント"}
    assert terms[0][-1][0] == "通信"  # 両方に出る語は点が低い


def test_ctfidf_ignores_noise():
    terms = ctfidf_terms([["a1", "b1"], ["a1", "b1"], ["zz", "zz2"]], [0, 0, NOISE])
    assert set(terms) == {0}


def test_pick_label_prefers_compound_and_skips_overlap():
    scored = [("加盟", 1.0), ("ポイント", 0.9), ("加盟店", 0.8), ("決済", 0.7), ("ポイント還元", 0.2)]
    assert pick_label_terms(scored, 3) == ["加盟店", "ポイント", "決済"]


def test_make_labels_fallback():
    assert make_labels({3: []}) == {3: "クラスタ4"}


def test_relabel_by_size():
    import numpy as np
    out = relabel_by_size(np.array([5, 5, 2, 2, 2, NOISE, 7]))
    assert out.tolist() == [1, 1, 0, 0, 0, NOISE, 2]


# ---------- 通し ----------
def test_end_to_end(tmp_path):
    from make_sample import make
    from patentmap.cli import main

    csv = tmp_path / "s.csv"
    make(300, seed=1).to_csv(csv, index=False, encoding="utf-8-sig")
    out = tmp_path / "out"
    assert main([str(csv), "-o", str(out), "--title", "テスト", "--method", "kmeans", "--n-clusters", "8"]) == 0

    html = (out / "patent_map.html").read_text(encoding="utf-8")
    payload = json.loads(re.search(r"const P = (\{.*?\});\n", html, re.S).group(1))
    assert payload["n"] == 300
    assert len([c for c in payload["clusters"] if c["id"] >= 0]) == 8
    assert all(0 <= v <= 100 for v in payload["docs"]["x"])

    docs = pd.read_csv(out / "documents.csv", encoding="utf-8-sig")
    clusters = pd.read_csv(out / "clusters.csv", encoding="utf-8-sig")
    assert len(docs) == 300
    assert clusters["件数"].sum() == 300  # 集計と生データの件数が合う
    assert "直近3年の比率" in clusters.columns


def test_build_map_rejects_tiny_input():
    df = pd.DataFrame({"title": ["a"] * 5, "abstract": ["b"] * 5, "claims": [""] * 5})
    with pytest.raises(ValueError):
        build_map(df, MapConfig(), logger=None)
