"""生成AI 特許用オントロジー genai-0.1 を作る・測る。

使い方（リポジトリの直下で実行）:
    .venv/bin/python scripts/build_ontology_genai.py build     # config/genai/genai_v0_1.tree → config/ontology_genai_v0_1.yaml
    .venv/bin/python scripts/build_ontology_genai.py measure   # 開発用・確認用で取りこぼしを測り、拾えない語を数える

決まり:
- 木は config/genai/genai_v0_1.tree に書く（scripts/build_module.py の木と同じ書き方。最上段は上位型 P/M/U）。
- 述語は技術オントロジーの上層（config/modules/upper.yaml）と同じものを使う（抽出器が使う述語の ID をそろえるため）。
- コーパスは datasets/genai1600/documents_sections.csv。doc_id の番号が奇数なら開発用、偶数なら確認用。
  語は開発用だけを見て決め、確認用は測るだけにする。
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import unicodedata
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_module import parse_tree  # noqa: E402
from build_ontology_inorganic import expand_aliases  # noqa: E402

from ontomap.app import layers  # noqa: E402
from ontomap.ontology import Ontology  # noqa: E402

TREE = ROOT / "config/genai/genai_v0_1.tree"
OUT = ROOT / "config/ontology_genai_v0_1.yaml"
CORPUS = ROOT / "datasets/genai1600/documents_sections.csv"
WORK = ROOT / "datasets/genai1600/_work"
TOPS = [{"id": "P", "label": "課題"}, {"id": "M", "label": "解決手段"}, {"id": "U", "label": "用途"}]
PREFIX = {"P": "GP_", "M": "GM_", "U": "GU_"}


def _key(s: str) -> str:
    return unicodedata.normalize("NFKC", s).lower()


def build_data(tree_text: str, predicates: list[dict]) -> dict:
    """木の文字列からオントロジーの dict を作る。ID・親・表記の重なりを検査する。"""
    cs = parse_tree(tree_text)
    ids = [c["id"] for c in cs]
    dup = [x for x, n in collections.Counter(ids).items() if n > 1]
    if dup:
        raise ValueError(f"ID の重複: {dup}")
    top_of: dict[str, str] = {}
    for c in cs:
        p = c["parents"][0]
        top = p if p in PREFIX else top_of.get(p)
        if top is None:
            raise ValueError(f"親が見つからない: {c['id']} → {p}")
        if not c["id"].startswith(PREFIX[top]):
            raise ValueError(f"{top} の概念の ID は {PREFIX[top]} で始める: {c['id']}")
        top_of[c["id"]] = top
        c["aliases"] = expand_aliases(c["label"], c["aliases"])
    owner: dict[str, str] = {}
    clashes = []
    for c in cs:
        for s in [c["label"], *c["aliases"]]:
            k = _key(s)
            if k in owner and owner[k] != c["id"]:
                clashes.append(f"{s}: {owner[k]} / {c['id']}")
            owner[k] = c["id"]
    if clashes:
        raise ValueError("同じ表記が 2 つの概念にある: " + "; ".join(clashes))
    return {"version": "genai-0.1", "top_types": TOPS, "predicates": predicates, "concepts": cs}


def cmd_build() -> None:
    up = yaml.safe_load((ROOT / "config/modules/upper.yaml").read_text(encoding="utf-8"))
    data = build_data(TREE.read_text(encoding="utf-8"), up["predicates"])
    cs = data["concepts"]
    mids = {c["parents"][0] for c in cs}
    n_leaf = sum(1 for c in cs if c["id"] not in mids)
    by_top = collections.Counter(c["id"][:3] for c in cs)
    head = ("# 生成AI 特許用オントロジー genai-0.1（課題・解決手段・用途の語の辞書）。2026-12-17 作成。\n"
            "# 木は config/genai/genai_v0_1.tree、作り方は scripts/build_ontology_genai.py、記録は docs/ontology/genai-0.1.md。\n"
            f"# 概念 {len(cs)}（課題 {by_top['GP_']}・解決手段 {by_top['GM_']}・用途 {by_top['GU_']}。中間 {len(cs) - n_leaf}・末端 {n_leaf}）、"
            f"別名 {sum(len(c['aliases']) for c in cs)}。述語は技術オントロジーの上層（config/modules/upper.yaml）と同じ。\n")
    OUT.write_text(head + yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    Ontology.load(OUT)  # 読めることを確かめる
    print(f"{OUT.relative_to(ROOT)}: 概念 {len(cs)}（末端 {n_leaf}）、別名 {sum(len(c['aliases']) for c in cs)}")


def load_corpus() -> pd.DataFrame:
    d = pd.read_csv(CORPUS, dtype=str, keep_default_na=False)
    d["split"] = ["dev" if int(x[1:]) % 2 else "check" for x in d["doc_id"]]
    return d


def measure(d: pd.DataFrame, onto: Ontology) -> dict:
    """段落ごとの取りこぼし（段落の型の概念が 1 つも拾えない割合）と、用途の概念が 1 つも無い文書の割合。"""
    m = layers.Matcher(onto)
    out: dict = {"文書": len(d)}
    hits = []
    for _, r in d.iterrows():
        h = {}
        for col in ("problem", "solution", "title"):
            t = layers._norm(r[col])
            h[col] = None if not t.strip() else [onto.top_type(c) for _, _, _, c in m.find(t)]
        hits.append(h)
    for col, top in (("problem", "P"), ("solution", "M")):
        secs = [h[col] for h in hits if h[col] is not None]
        out[f"{col}_段落"] = len(secs)
        out[f"{col}_取りこぼし"] = round(sum(1 for x in secs if top not in x) / max(1, len(secs)), 3)
    out["用途なし"] = round(sum(1 for h in hits if not any("U" in (h[c] or []) for c in ("problem", "solution", "title"))) / max(1, len(hits)), 3)
    # 課題の段落のうち「〜を提供する。」だけで中身の無いもの（拾えなくて当然のもの）
    bare = d["problem"].str.fullmatch(r"[^。]{0,40}(システム|装置|方法|プログラム)(等)?を提供する。?")
    out["課題が「〜を提供する」だけ"] = int(bare.sum())
    full = [h["problem"] for h, is_bare in zip(hits, bare) if h["problem"] is not None and not is_bare]
    out["中身のある課題の取りこぼし"] = round(sum(1 for x in full if "P" not in x) / max(1, len(full)), 3)
    return out


def cmd_measure() -> None:
    onto = Ontology.load(OUT)
    d = load_corpus()
    rows = []
    for split in ("dev", "check"):
        for src in ("group_a", "others", "all"):
            sub = d[(d["split"] == split) & ((d["source"] == src) | (src == "all"))]
            rows.append({"分け方": split, "出願人": src, **measure(sub, onto)})
    res = pd.DataFrame(rows)
    WORK.mkdir(parents=True, exist_ok=True)
    res.to_csv(WORK / "measure.csv", index=False)
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))
    # 開発用で、今の辞書で拾えないよく出る語（次に足す語の候補）
    dev = d[d["split"] == "dev"].reset_index(drop=True)
    cands = layers.candidates(dev, onto, set(), top_n=80, min_df=3)
    rows = [{"section": c["section_label"], "term": c["term"], "df": c["df"]} for c in cands]
    pd.DataFrame(rows).to_csv(WORK / "candidates_dev.csv", index=False)
    # 概念ごとの出現（開発用の文書数）
    m = layers.Matcher(onto)
    cnt: collections.Counter = collections.Counter()
    for _, r in dev.iterrows():
        seen = {c for col in ("problem", "solution", "title") for _, _, _, c in m.find(layers._norm(r[col]))}
        cnt.update(seen)
    used = [{"concept": c, "label": onto.concepts[c].preferred_label, "top": onto.top_type(c), "df": n} for c, n in cnt.most_common()]
    pd.DataFrame(used).to_csv(WORK / "concepts_dev.csv", index=False)
    unused = [c for c in onto.concept_ids if c not in cnt and c not in ("P", "M", "U")]
    print(json.dumps({"開発用で一度も出ない概念": len(unused)}, ensure_ascii=False))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=["build", "measure"])
    a = p.parse_args()
    {"build": cmd_build, "measure": cmd_measure}[a.cmd]()


if __name__ == "__main__":
    main()
