"""生成AI 特許用オントロジー genai-0.1（config/ontology_genai_v0_1.yaml）のテスト。"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_ontology_genai import OUT, TREE, build_data  # noqa: E402

from ontomap.app import engine, layers  # noqa: E402
from ontomap.ontology import Ontology  # noqa: E402

PREDS = yaml.safe_load((ROOT / "config/modules/upper.yaml").read_text(encoding="utf-8"))["predicates"]


def test_yaml_matches_tree():
    """同梱の YAML は木から作り直したものと同じ（木だけ直して作り直し忘れるのを防ぐ）。"""
    built = build_data(TREE.read_text(encoding="utf-8"), PREDS)
    saved = yaml.safe_load(OUT.read_text(encoding="utf-8"))
    assert saved["concepts"] == built["concepts"]


def test_registered_in_app():
    assert "genai-0.1" in {o["id"] for o in engine.ontologies()}
    onto = Ontology.load(engine.ontology_path("genai-0.1"))
    assert {"P", "M", "U"} <= set(onto.top_types)


@pytest.mark.parametrize("text, expected", [
    ("大規模言語モデル（ＬＬＭ）を用いて回答の精度を向上させる", {"GM_llm", "GP_accuracy"}),
    ("検索拡張生成（ＲＡＧ）によりハルシネーションを抑える", {"GM_rag", "GP_hallucination"}),
    ("患者の問診を生成ＡＩで支援する", {"GU_medical", "GM_genai"}),
])
def test_matches_typical_sentences(text, expected):
    onto = Ontology.load(OUT)
    found = {c for *_, c in layers.Matcher(onto).find(unicodedata.normalize("NFKC", text))}
    assert expected <= found


@pytest.mark.parametrize("text", ["プログラムを記憶する", "ライブラリを読み込む", "提案を採用する", "不正確な値"])
def test_no_hits_inside_unrelated_words(text):
    """短い別名が別の語の一部に当たらない（「ログ」→「プログラム」、「ライブ」→「ライブラリ」、「採用」、「不正」→「不正確」）。"""
    onto = Ontology.load(OUT)
    tops = {c: onto.top_type(c) for *_, c in layers.Matcher(onto).find(text)}
    assert "GM_history" not in tops and "GU_entertain" not in tops and "GU_hr" not in tops and "GP_security" not in tops


def test_build_rejects_same_surface_in_two_concepts():
    tree = "P\n  GP_a: 精度 | 正確\nM\n  GM_b: 推定 | 正確\n"
    with pytest.raises(ValueError, match="同じ表記"):
        build_data(tree, PREDS)


def test_build_rejects_wrong_prefix():
    with pytest.raises(ValueError, match="GM_"):
        build_data("M\n  GP_x: 生成AI\n", PREDS)
