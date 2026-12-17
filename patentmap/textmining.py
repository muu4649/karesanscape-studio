"""特許文の言語処理: ワードクラウド・共起ネットワーク・オントロジー（語の上下関係と関係のグラフ）。

地図（クラスタリング）とは別に、名称と要約から語を取り出して、
  1. どんな語が多いか・最近増えた語は何か（ワードクラウドと語のランキング）
  2. どの語とどの語が同じ文献に出るか（共起ネットワークと、語のまとまり）
  3. 語どうしの上下関係と、語と分類・出願人・共起語の関係（規則で作るオントロジー）
を 1 枚の HTML（textmining.html）と集計表（textmining/*.csv）にする。

オントロジーは規則だけで作る（生成 AI は使わない）。
- 上位・下位: 複合語の末尾が別の語と一致すれば、その語の一種とみなす（「小型基地局」→「基地局」の一種）。
  日本語の複合名詞は最後の語が中心（主要部）になるため。意味の上下と合わないこともある。
- 語の種類: 末尾の語と品詞で「装置・構成」「処理・動作」「情報・信号」「略語・規格」「概念・属性」に分ける。
- 分類される: 語が出る文献で、全体より 1.5 倍以上多く付いている IPC のサブクラス（3 件以上）。
- 共起する: 同じ文献に出やすい語（Jaccard 係数の上位）。
- 出願人: 語が出る文献で、全体より 2 倍以上多く出てくる出願人（2 件以上）。
"""
from __future__ import annotations

import base64
import io
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from glob import glob
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from .theme import apply_theme
from .ipc_dict import describe
from .stats import ipc_level
from .textproc import PatentTokenizer, build_document_text

TERM_TYPES = ["装置・構成", "処理・動作", "情報・信号", "略語・規格", "概念・属性"]
TYPE_COLORS = {"装置・構成": "#2563eb", "処理・動作": "#d97706", "情報・信号": "#0d9488",
               "略語・規格": "#7c3aed", "概念・属性": "#64748b"}
_THING_SUFFIX = ("装置", "機器", "機", "器", "部", "端末", "局", "サーバ", "ネットワーク", "システム", "回路", "アンテナ",
                 "センサ", "センサー", "カメラ", "車両", "デバイス", "モジュール", "基板", "電池", "ケーブル", "衛星", "機体",
                 "ドローン", "設備", "素子", "ユニット", "媒体", "網", "筐体", "電極", "材料", "体", "板", "具")
_INFO_SUFFIX = ("情報", "データ", "信号", "画像", "映像", "音声", "メッセージ", "パケット", "コンテンツ", "識別子", "ID",
                "パラメータ", "履歴", "指標", "番号", "コード", "アドレス", "マップ", "モデル", "値", "量", "ログ")
COMMUNITY_COLORS = ["#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#65a30d",
                    "#ea580c", "#4f46e5", "#0d9488", "#a16207", "#be123c", "#15803d", "#6d28d9"]


@dataclass
class TextMiningConfig:
    """言語処理の設定。"""
    top_terms: int = 300          # ランキング・ワードクラウドに使う語の数
    network_terms: int = 70       # 共起ネットワークに載せる語の数（件数の多い順の候補）
    network_edges: int = 160      # 共起ネットワークに残すつながりの数（Jaccard の高い順）
    min_df: int = 3               # 語を残す最小の文献数
    min_cooc: int = 3             # つながりを残す最小の共起文献数
    ontology_terms: int = 400     # オントロジーに使う語の数
    common_ratio: float = 0.5     # これより多くの文献に出る語は「どこにでも出る語」として共起から外す
    recent_years: int = 3
    use_claims: bool = False
    title_weight: int = 1
    font_path: Optional[str] = None
    extra_stopwords: Set[str] = field(default_factory=set)
    seed: int = 0


# ---------------------------------------------------------------- 語の取り出し

def term_type(term: str, head_pos: str) -> str:
    """語の種類（末尾の語と品詞からの規則）。"""
    if head_pos == "英字":
        return "略語・規格"
    if term.endswith(_INFO_SUFFIX):
        return "情報・信号"
    if term.endswith(_THING_SUFFIX):
        return "装置・構成"
    if head_pos == "サ変接続":
        return "処理・動作"
    return "概念・属性"


def extract_terms(docs: pd.DataFrame, cfg: TextMiningConfig) -> Tuple[List[Set[str]], Dict[str, str]]:
    """文献ごとの語の集合と、語 → 末尾の語の品詞（最も多いもの）を返す。"""
    tok = PatentTokenizer(extra_stopwords=cfg.extra_stopwords)
    pos_votes: Dict[str, Counter] = defaultdict(Counter)
    per_doc: List[Set[str]] = []
    for t, a, c in zip(docs["title"].fillna(""), docs["abstract"].fillna(""), docs["claims"].fillna("")):
        text = build_document_text(str(t), str(a), str(c) if cfg.use_claims else "", cfg.title_weight)
        terms: Set[str] = set()
        for compound, parts, poses in tok.tokenize_structured(text):
            if tok.keep(compound):
                terms.add(compound)
                pos_votes[compound][poses[-1]] += 1
            if len(parts) > 1:
                for p, ps in zip(parts, poses):
                    if tok.keep(p):
                        terms.add(p)
                        pos_votes[p][ps] += 1
        per_doc.append(terms)
    head_pos = {w: c.most_common(1)[0][0] for w, c in pos_votes.items()}
    return per_doc, head_pos


def _windows(years: Sequence[Optional[int]], recent_years: int) -> Tuple[Optional[int], List[bool], List[bool]]:
    ys = [int(y) for y in years if y is not None and not pd.isna(y)]
    if not ys:
        return None, [False] * len(years), [False] * len(years)
    ymax = max(ys)
    rec = [y is not None and not pd.isna(y) and ymax - recent_years < int(y) <= ymax for y in years]
    prev = [y is not None and not pd.isna(y) and ymax - 2 * recent_years < int(y) <= ymax - recent_years for y in years]
    return ymax, rec, prev


# ---------------------------------------------------------------- 解析

def analyze(docs: pd.DataFrame, cfg: Optional[TextMiningConfig] = None) -> Dict[str, Any]:
    """言語処理の結果（語の表・共起ネットワーク・オントロジー・文献の索引）をまとめて返す。

    docs は loader で読んで stats.prepare を通したもの（title, abstract, claims, year, applicants_list, ipc_list）。
    """
    cfg = cfg or TextMiningConfig()
    docs = docs.reset_index(drop=True)
    n = len(docs)
    per_doc, head_pos = extract_terms(docs, cfg)
    years = [None if pd.isna(y) else int(y) for y in docs["year"]]
    ymax, rec_mask, prev_mask = _windows(years, cfg.recent_years)
    n_rec, n_prev = sum(rec_mask), sum(prev_mask)

    df = Counter(w for s in per_doc for w in s)
    rec_df = Counter(w for s, r in zip(per_doc, rec_mask) if r for w in s)
    prev_df = Counter(w for s, p in zip(per_doc, prev_mask) if p for w in s)
    vocab = [w for w, c in sorted(df.items(), key=lambda x: (-x[1], x[0])) if c >= cfg.min_df]

    def growth(w: str) -> Optional[float]:
        if not n_rec or not n_prev:
            return None
        return ((rec_df[w] + 1) / (n_rec + 1)) / ((prev_df[w] + 1) / (n_prev + 1))

    terms = [{"term": w, "type": term_type(w, head_pos.get(w, "")), "df": df[w], "share": df[w] / n if n else 0,
              "recent": rec_df[w], "prev": prev_df[w], "growth": growth(w)} for w in vocab[: cfg.top_terms]]

    common = {w for w in vocab if df[w] > n * cfg.common_ratio}
    network = build_network(per_doc, vocab, df, common, cfg)
    ontology = build_ontology(docs, per_doc, vocab, df, head_pos, cfg)

    # 文献の索引（クリックで文献を出すため）。画面に出る語の分だけ持つ
    shown = {t["term"] for t in terms} | {x["term"] for x in network["nodes"]} | set(ontology["terms"])
    index = {w: [i for i, s in enumerate(per_doc) if w in s] for w in sorted(shown)}
    return {"n_docs": n, "n_vocab": len(vocab), "ymax": ymax, "recent_years": cfg.recent_years,
            "n_recent": n_rec, "n_prev": n_prev, "terms": terms, "common": sorted(common),
            "network": network, "ontology": ontology, "index": index}


def build_network(per_doc: List[Set[str]], vocab: List[str], df: Counter, common: Set[str],
                  cfg: TextMiningConfig) -> Dict[str, Any]:
    """共起ネットワーク（Jaccard 係数のつながり、Louvain 法のまとまり、ばねモデルの配置）。"""
    import networkx as nx

    cand = [w for w in vocab if w not in common][: cfg.network_terms]
    cset = set(cand)
    co: Counter = Counter()
    for s in per_doc:
        for a, b in combinations(sorted(s & cset), 2):
            co[(a, b)] += 1
    edges = []
    for (a, b), c in co.items():
        if c < cfg.min_cooc or a in b or b in a:  # 「基地局」と「無線基地局」のような包含は除く（必ず一緒に出るため）
            continue
        edges.append((a, b, c, c / (df[a] + df[b] - c)))
    edges.sort(key=lambda e: (-e[3], -e[2], e[0], e[1]))
    edges = edges[: cfg.network_edges]
    g = nx.Graph()
    for a, b, c, j in edges:
        g.add_edge(a, b, weight=j, co=c)
    if g.number_of_nodes() == 0:
        return {"nodes": [], "edges": [], "communities": []}
    comms = sorted(nx.community.louvain_communities(g, weight="weight", seed=cfg.seed),
                   key=lambda c: (-sum(df[w] for w in c), sorted(c)[0]))
    comm_of = {w: k for k, c in enumerate(comms) for w in c}
    pos = _component_layout(g, cfg.seed)
    nodes = [{"term": w, "df": df[w], "x": float(pos[w][0]), "y": float(pos[w][1]), "comm": comm_of[w],
              "degree": g.degree(w)} for w in sorted(g.nodes, key=lambda w: (-df[w], w))]
    communities = [{"id": k, "color": COMMUNITY_COLORS[k % len(COMMUNITY_COLORS)],
                    "terms": sorted(c, key=lambda w: (-df[w], w))[:6], "size": len(c)} for k, c in enumerate(comms)]
    return {"nodes": nodes, "communities": communities,
            "edges": [{"a": a, "b": b, "co": c, "jaccard": round(j, 4)} for a, b, c, j in edges]}


def _component_layout(g, seed: int = 0) -> Dict[str, Tuple[float, float]]:
    """つながっていない島ごとにばねモデルで配置し、大きい島から左上に詰めて並べる。

    全体を 1 度に配置すると、小さな島が遠くへ飛んで大きな島が小さく潰れるため。
    """
    import networkx as nx

    comps = sorted(nx.connected_components(g), key=lambda c: (-len(c), sorted(c)[0]))
    pos: Dict[str, Tuple[float, float]] = {}
    x0, y0, row_h, width = 0.0, 0.0, 0.0, None
    for comp in comps:
        sub = g.subgraph(comp)
        size = math.sqrt(len(comp))                      # 島の広さは語の数の平方根に比例させる
        if len(comp) == 1:
            p = {next(iter(comp)): (0.0, 0.0)}
        else:
            # 段数（何本の線でつながるか）から距離を決める配置。ハブの語のまわりに点が潰れにくい
            p = nx.kamada_kawai_layout(sub, weight=None)
        xs = [v[0] for v in p.values()]
        ys = [v[1] for v in p.values()]
        cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
        if width is None:
            width = size * 1.9                           # 最大の島の幅を 1 行の幅の目安にする
        if x0 > 0 and x0 + size > width:
            x0, y0, row_h = 0.0, y0 - row_h - 0.6, 0.0
        for w, (x, y) in p.items():
            pos[w] = (x0 + size / 2 + (x - cx) / span * size, y0 - size / 2 + (y - cy) / span * size)
        x0 += size + 0.9
        row_h = max(row_h, size)
    return pos


def build_ontology(docs: pd.DataFrame, per_doc: List[Set[str]], vocab: List[str], df: Counter,
                   head_pos: Dict[str, str], cfg: TextMiningConfig) -> Dict[str, Any]:
    """規則で作るオントロジー: 上位・下位（is-a）、語の種類、分類・共起語・出願人との関係。"""
    words = vocab[: cfg.ontology_terms]
    wset = set(words)
    n = len(per_doc)

    # 上位語: 自分の末尾と一致する最も長い語（自分より短く、2 文字以上）
    by_len = sorted(words, key=len, reverse=True)
    parent: Dict[str, str] = {}
    for w in words:
        for cand in by_len:
            if len(cand) < len(w) and len(cand) >= 2 and w.endswith(cand):
                parent[w] = cand
                break
    children: Dict[str, List[str]] = defaultdict(list)
    for c, p in parent.items():
        children[p].append(c)

    # 共起語（Jaccard の上位 5）
    co: Counter = Counter()
    for s in per_doc:
        for a, b in combinations(sorted(s & wset), 2):
            if a in b or b in a:
                continue
            co[(a, b)] += 1
    neigh: Dict[str, List[Tuple[str, int, float]]] = defaultdict(list)
    for (a, b), c in co.items():
        if c < cfg.min_cooc:
            continue
        j = c / (df[a] + df[b] - c)
        neigh[a].append((b, c, j))
        neigh[b].append((a, c, j))

    # 分類（サブクラス）と出願人の偏り
    ipc_sets = [{ipc_level(c, "subclass") for c in xs} - {None} for xs in docs["ipc_list"]]
    app_sets = [set(xs) for xs in docs["applicants_list"]]
    ipc_df = Counter(c for s in ipc_sets for c in s)
    app_df = Counter(a for s in app_sets for a in s)

    relations: List[Dict[str, Any]] = []
    info: Dict[str, Dict[str, Any]] = {}
    for w in words:
        idx = [i for i, s in enumerate(per_doc) if w in s]
        ic = Counter(c for i in idx for c in ipc_sets[i])
        ac = Counter(a for i in idx for a in app_sets[i])
        ipcs = [(c, k, (k / len(idx)) / (ipc_df[c] / n)) for c, k in ic.items() if k >= 3 and ipc_df[c]]
        ipcs = sorted([x for x in ipcs if x[2] >= 1.5], key=lambda x: (-x[1], x[0]))[:3]
        apps = [(a, k, (k / len(idx)) / (app_df[a] / n)) for a, k in ac.items() if k >= 2 and app_df[a]]
        apps = sorted([x for x in apps if x[2] >= 2.0], key=lambda x: (-x[1], x[0]))[:3]
        nb = sorted(neigh.get(w, []), key=lambda x: (-x[2], -x[1], x[0]))[:5]
        info[w] = {"type": term_type(w, head_pos.get(w, "")), "df": df[w], "parent": parent.get(w),
                   "children": sorted(children.get(w, []), key=lambda c: (-df[c], c))[:12],
                   "ipc": [{"code": c, "n": k, "lift": round(l, 2), "title": describe(c)} for c, k, l in ipcs],
                   "apps": [{"name": a, "n": k, "lift": round(l, 2)} for a, k, l in apps],
                   "cooc": [{"term": t, "n": k, "jaccard": round(j, 3)} for t, k, j in nb]}
        if w in parent:
            relations.append({"subject": w, "relation": "の一種（上位語）", "object": parent[w], "n": df[w]})
        for x in info[w]["ipc"]:
            relations.append({"subject": w, "relation": "分類される（IPC）", "object": f"{x['code']}：{x['title']}",
                              "n": x["n"], "lift": x["lift"]})
        for x in info[w]["apps"]:
            relations.append({"subject": w, "relation": "出願人", "object": x["name"], "n": x["n"], "lift": x["lift"]})
        for x in info[w]["cooc"]:
            relations.append({"subject": w, "relation": "共起する", "object": x["term"], "n": x["n"],
                              "jaccard": x["jaccard"]})

    # 階層（種類 → 上位語 → 下位語）。上下関係のある語と、件数の多い語（上位 150）を載せる
    in_tree = {w for w in words if w in parent or children.get(w)} | set(words[:150])
    tree = [{"id": f"type:{t}", "label": t, "parent": "", "value": 0, "type": t} for t in TERM_TYPES
            if any(info[w]["type"] == t and parent.get(w) not in in_tree for w in in_tree)]
    for w in words:
        if w not in in_tree:
            continue
        par = parent.get(w) if parent.get(w) in in_tree else f"type:{info[w]['type']}"
        tree.append({"id": w, "label": w, "parent": par, "value": df[w], "type": info[w]["type"]})
    n_isa = sum(1 for w in words if w in parent)
    return {"terms": words, "info": info, "tree": tree, "relations": relations, "n_isa": n_isa}


# ---------------------------------------------------------------- ワードクラウド

def find_japanese_font(path: Optional[str] = None) -> Optional[str]:
    """ワードクラウドに使う日本語のフォント（指定が無ければ macOS のヒラギノ角ゴシックを探す）。"""
    if path and Path(path).exists():
        return path
    pats = ["/System/Library/Fonts/*W6.ttc", "/System/Library/Fonts/*W3.ttc", "/System/Library/Fonts/Hiragino*.ttc",
            "/Library/Fonts/*.ttc", "/usr/share/fonts/**/*CJK*.tt[cf]", "/usr/share/fonts/**/*Gothic*.tt[cf]"]
    for p in pats:
        hits = sorted(glob(p, recursive=True))
        if hits:
            return hits[0]
    return None


def wordcloud_png(freq: Dict[str, float], font_path: Optional[str], colormap: str = "default",
                  seed: int = 0, width: int = 900, height: int = 460) -> Optional[str]:
    """語の重みからワードクラウドを描き、PNG を base64 の文字列で返す（語が無いかフォントが無ければ None）。"""
    freq = {w: v for w, v in freq.items() if v > 0}
    if not freq or not font_path:
        return None
    from wordcloud import WordCloud

    palettes = {"default": ["#1d4ed8", "#0f766e", "#b45309", "#7c3aed", "#be123c", "#334155"],
                "recent": ["#b45309", "#c2410c", "#9a3412", "#a16207", "#78350f"],
                "growth": ["#15803d", "#166534", "#0f766e", "#047857", "#365314"]}
    pal = palettes.get(colormap, palettes["default"])

    def color(word, font_size, position, orientation, random_state=None, **kw):
        return pal[sum(map(ord, word)) % len(pal)]  # 実行ごとに色が変わらないよう、文字コードの和で選ぶ

    wc = WordCloud(font_path=font_path, width=width, height=height, background_color="white", max_words=120,
                   prefer_horizontal=0.92, random_state=seed, color_func=color, margin=3,
                   relative_scaling=0.45, min_font_size=9)
    wc.generate_from_frequencies(freq)
    buf = io.BytesIO()
    wc.to_image().save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def make_clouds(result: Dict[str, Any], cfg: TextMiningConfig) -> List[Dict[str, Any]]:
    """全期間・直近・伸びた語の 3 枚（年が無ければ全期間だけ）。"""
    font = find_japanese_font(cfg.font_path)
    common = set(result["common"])
    terms = [t for t in result["terms"] if t["term"] not in common]
    out = [{"key": "all", "label": "全期間", "desc": "文献数の多い語（どの文献にも出る語は除く）",
            "png": wordcloud_png({t["term"]: t["df"] for t in terms}, font, "default", cfg.seed)}]
    if result["ymax"] is not None and result["n_recent"] and result["n_prev"]:
        ry, ymax = result["recent_years"], result["ymax"]
        out.append({"key": "recent", "label": f"直近{ry}年（{ymax - ry + 1}–{ymax}）",
                    "desc": f"直近{ry}年の文献に出た回数", "png": wordcloud_png(
                        {t["term"]: t["recent"] for t in terms}, font, "recent", cfg.seed)})
        grow = {t["term"]: t["growth"] for t in terms if t["growth"] and t["growth"] > 1.2 and t["recent"] >= 3}
        out.append({"key": "growth", "label": "伸びた語", "desc": f"直近{ry}年の出現率 ÷ その前の{ry}年の出現率（1.2 倍超・直近 3 件以上）",
                    "png": wordcloud_png(grow, font, "growth", cfg.seed)})
    if font is None:
        for c in out:
            c["desc"] += "（日本語のフォントが見つからないため描けません。--font で指定してください）"
    return out


# ---------------------------------------------------------------- 書き出し

def write_textmining_csv(result: Dict[str, Any], out_dir: Path) -> List[Path]:
    """語の表・共起のつながり・オントロジーの関係を CSV に書き出す。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onto = result["ontology"]["info"]
    t = pd.DataFrame(result["terms"])
    if len(t):
        t["parent"] = [onto.get(w, {}).get("parent") or "" for w in t["term"]]
        t = t.rename(columns={"term": "語", "type": "種類", "df": "文献数", "share": "出現率", "recent": "直近の文献数",
                              "prev": "その前の文献数", "growth": "伸び（出現率の比）", "parent": "上位語"})
        t = t.round({"出現率": 4, "伸び（出現率の比）": 2})
    files = []
    p = out_dir / "terms.csv"
    t.to_csv(p, index=False, encoding="utf-8-sig")
    files.append(p)
    e = pd.DataFrame(result["network"]["edges"], columns=["a", "b", "co", "jaccard"])
    comm = {x["term"]: x["comm"] + 1 for x in result["network"]["nodes"]}
    e["まとまりA"] = [comm.get(a) for a in e["a"]]
    e["まとまりB"] = [comm.get(b) for b in e["b"]]
    p = out_dir / "cooccurrence.csv"
    e.rename(columns={"a": "語A", "b": "語B", "co": "共起文献数", "jaccard": "Jaccard係数"}).to_csv(
        p, index=False, encoding="utf-8-sig")
    files.append(p)
    r = pd.DataFrame(result["ontology"]["relations"], columns=["subject", "relation", "object", "n", "lift", "jaccard"])
    p = out_dir / "ontology_relations.csv"
    r.rename(columns={"subject": "語", "relation": "関係", "object": "相手", "n": "文献数", "lift": "偏り（倍）",
                      "jaccard": "Jaccard係数"}).to_csv(p, index=False, encoding="utf-8-sig")
    files.append(p)
    return files


def build_payload(docs: pd.DataFrame, result: Dict[str, Any], clouds: List[Dict[str, Any]], title: str,
                  source_note: str = "", links: Optional[List[Dict[str, str]]] = None,
                  year_label: str = "出願年") -> Dict[str, Any]:
    """HTML に埋め込むデータ。"""
    def trunc(s: Any, k: int) -> str:
        s = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
        return s if len(s) <= k else s[:k] + "…"

    docs = docs.reset_index(drop=True)
    return {
        "title": title, "sourceNote": source_note, "links": links or [], "yearLabel": year_label,
        "nDocs": result["n_docs"], "nVocab": result["n_vocab"], "recentYears": result["recent_years"],
        "ymax": result["ymax"], "terms": result["terms"], "common": result["common"], "clouds": clouds,
        "network": result["network"], "ontology": {k: result["ontology"][k] for k in ("info", "tree", "n_isa")},
        "typeColors": TYPE_COLORS, "index": result["index"],
        "docs": {"id": docs["id"].astype(str).tolist(), "t": [trunc(s, 90) for s in docs["title"]],
                 "yr": [None if pd.isna(v) else int(v) for v in docs["year"]],
                 "ap": [trunc("、".join(xs), 40) for xs in docs["applicants_list"]]},
    }


def write_textmining(docs: pd.DataFrame, path: Path, title: str = "特許の言語処理", source_note: str = "",
                     links: Optional[List[Dict[str, str]]] = None, cfg: Optional[TextMiningConfig] = None,
                     year_label: str = "出願年") -> Tuple[Path, Dict[str, Any]]:
    """言語処理を行い、HTML を書き出す。戻り値は (HTML のパス, 解析結果)。"""
    from plotly.offline import get_plotlyjs

    cfg = cfg or TextMiningConfig()
    result = analyze(docs, cfg)
    clouds = make_clouds(result, cfg)
    payload = build_payload(docs, result, clouds, title, source_note, links, year_label)
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title_html = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = (apply_theme(TEXTMINING_TEMPLATE).replace("出願年", year_label).replace("__TITLE__", title_html)
            .replace("__PLOTLYJS__", get_plotlyjs()).replace("__PAYLOAD__", data))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path, result


TEXTMINING_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f4f6f9;--panel:#ffffff;--line:#e3e8ef;--text:#1f2937;--muted:#6b7280;--accent:#2563eb;--up:#15803d;--down:#b91c1c}
*{box-sizing:border-box}
body{margin:0;font-family:"Hiragino Sans","Noto Sans JP","Yu Gothic UI",Meiryo,sans-serif;background:var(--bg);color:var(--text)}
header{padding:12px 20px;background:var(--panel);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:20px;flex-wrap:wrap}
.ttl h1{font-size:18px;margin:0;font-weight:700}
.ttl .src{color:var(--muted);font-size:11px;margin-top:2px}
nav{margin-left:auto;display:flex;gap:8px}
nav a{font-size:12px;color:var(--accent);text-decoration:none;border:1px solid #bfdbfe;border-radius:6px;padding:5px 10px;background:#eff6ff}
nav a:hover{background:#dbeafe}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;padding:14px 20px 0}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:9px 12px}
.kpi .k{color:var(--muted);font-size:11px}
.kpi .v{font-size:21px;font-weight:700;font-variant-numeric:tabular-nums}
.kpi .v small{font-size:11px;font-weight:400;color:var(--muted);margin-left:3px}
.kpi .d{color:var(--muted);font-size:10.5px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;padding:12px 20px 20px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px;min-width:0}
.card.wide{grid-column:span 2}
.card h2{font-size:13.5px;margin:0;display:flex;align-items:baseline;gap:8px}
.card h2 .no{color:var(--accent);font-size:11px;font-weight:700}
.card .desc{color:var(--muted);font-size:11px;margin:2px 0 6px;line-height:1.5}
.tabs{display:flex;gap:6px;margin:4px 0 6px}
.tabs button{background:#fff;color:var(--text);border:1px solid #cfd7e3;border-radius:6px;padding:4px 10px;font-size:12px;cursor:pointer}
.tabs button.on{background:var(--accent);border-color:var(--accent);color:#fff}
.cloud{width:100%;border:1px solid var(--line);border-radius:8px;display:block}
.empty{color:var(--muted);font-size:12px;padding:30px 0;text-align:center}
.plot{width:100%;height:560px}
.plot.mid{height:460px}
table{width:100%;border-collapse:collapse;font-size:11.5px}
th,td{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;background:#fbfcfe;position:sticky;top:0;cursor:pointer;white-space:nowrap}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.click{cursor:pointer}
tr.click:hover td,tr.sel td{background:#eff6ff}
.tbl{max-height:430px;overflow:auto}
.up{color:var(--up);font-weight:700}.down{color:var(--down);font-weight:700}
.tag{display:inline-block;border-radius:9px;padding:0 7px;font-size:10.5px;color:#fff;white-space:nowrap}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:11px;color:var(--muted);margin:4px 0}
.legend span i{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px;vertical-align:middle}
.comms{display:flex;flex-direction:column;gap:3px;font-size:11.5px;max-height:530px;overflow:auto}
.comms div{cursor:pointer;padding:2px 4px;border-radius:5px}.comms div:hover{background:#f1f5f9}
.comms b{display:inline-block;min-width:66px}
.rel{font-size:12px;line-height:1.7}
.rel h3{font-size:12.5px;margin:8px 0 2px;color:#334155}
.rel .lnk{color:var(--accent);cursor:pointer;margin-right:8px;white-space:nowrap}
.rel .lnk:hover{text-decoration:underline}
.rel .muted{color:var(--muted)}
.selbox{display:flex;gap:8px;align-items:center;font-size:12px;margin:2px 0 6px}
.selbox input{border:1px solid #cfd7e3;border-radius:6px;padding:4px 7px;font-size:12px;width:200px}
.two{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr);gap:12px}
.foot{padding:0 20px 24px;color:var(--muted);font-size:11px;line-height:1.7}
.foot b{color:#92400e}
@media (max-width:1100px){.grid{grid-template-columns:1fr}.card.wide{grid-column:span 1}.two{grid-template-columns:1fr}}
</style>
</head>
<body>
<header>
  <div class="ttl"><h1 id="ttl"></h1><div class="src" id="src"></div></div>
  <nav id="links"></nav>
</header>
<div class="kpis" id="kpis"></div>
<div class="grid">
  <div class="card wide">
    <h2><span class="no">1</span>ワードクラウド</h2>
    <div class="desc">名称と要約から取り出した語を、出てくる文献の数の大きさで描きます。「どこにでも出る語」（半数を超える文献に出る語）は除いています。</div>
    <div class="tabs" id="cloudtabs"></div>
    <div id="cloud"></div>
  </div>
  <div class="card wide">
    <h2><span class="no">2</span>語のランキング</h2>
    <div class="desc">見出しをクリックすると並べ替え、行をクリックするとその語を含む文献を下の一覧に出し、オントロジーでその語を選びます。「伸び」は直近の出現率 ÷ その前の出現率です。</div>
    <div class="selbox">語で絞る <input type="text" id="tq" placeholder="例: 基地局"> <span id="tcount" class="muted"></span></div>
    <div class="tbl"><table id="terms"></table></div>
  </div>
  <div class="card wide">
    <h2><span class="no">3</span>共起ネットワーク</h2>
    <div class="desc">同じ文献によく一緒に出る語をつなぎます（Jaccard 係数の高い順）。点の大きさは文献数、色は語のまとまり（Louvain 法）、線の太さはつながりの強さです。点をクリックするとその語を選びます。</div>
    <div class="two">
      <div class="plot" id="p_net"></div>
      <div><div class="legend">まとまり（クリックで強調）</div><div class="comms" id="comms"></div></div>
    </div>
  </div>
  <div class="card wide">
    <h2><span class="no">4</span>オントロジー（語の上下関係と関係のグラフ）</h2>
    <div class="desc">語を「種類 → 上位語 → 下位語」の入れ子で示します（「▸3」は下位語が 3 つあること）。複合語の末尾が別の語と一致すれば、その語の一種（下位語）とみなします（例: 小型基地局 → 基地局）。四角をクリックすると掘り下げ、右にその語の関係（上位語・下位語・分類・共起語・出願人）を出します。規則で作っているため、意味の上下と合わないことがあります。</div>
    <div class="legend" id="typeleg"></div>
    <div class="two">
      <div class="plot" id="p_tree"></div>
      <div><div class="plot mid" id="p_rel"></div><div class="legend" id="relleg"></div><div class="rel" id="rel"></div></div>
    </div>
  </div>
  <div class="card wide">
    <h2><span class="no">5</span>文献の一覧</h2>
    <div class="desc" id="docdesc">語を選ぶと、その語を含む文献を出します（新しい順に 200 件まで）。</div>
    <div class="tbl"><table id="docs"></table></div>
  </div>
</div>
<div class="foot" id="foot"></div>
<script>__PLOTLYJS__</script>
<script>
const P = __PAYLOAD__;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"})[c]);
const short = (s, n) => (s && s.length > n ? s.slice(0, n - 1) + "…" : s || "");
const CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"]};
const BASE = {paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: {family: "Hiragino Sans, Noto Sans JP, sans-serif", size: 11, color: "#172B3A"},
  hoverlabel: {bgcolor: "#fff", bordercolor: "#cbd5e1", font: {size: 11.5}}};
const INFO = P.ontology.info, D = P.docs, TC = P.typeColors;
let sel = null, sortKey = "df", sortDir = -1, hiComm = -1, userSel = false;

$("ttl").textContent = P.title; document.title = P.title;
$("src").textContent = P.sourceNote || "";
$("links").innerHTML = P.links.map(l => `<a href="${esc(l.href)}">${esc(l.label)}</a>`).join("");
const net = P.network;
$("kpis").innerHTML = [
  ["文献数", P.nDocs.toLocaleString(), "件", "名称と要約を使用"],
  ["語の種類", P.nVocab.toLocaleString(), "語", "3 件以上の文献に出る語"],
  ["共起ネットワーク", net.nodes.length, "語", `つながり ${net.edges.length}・まとまり ${net.communities.length}`],
  ["オントロジー", P.ontology.tree.filter(x => x.parent).length, "語", `上下関係 ${P.ontology.n_isa}`],
  ["どこにでも出る語", P.common.length, "語", short(P.common.slice(0, 4).join("・"), 22)],
].map(([a, b, u, d]) => `<div class="kpi"><div class="k">${a}</div><div class="v">${b}<small>${u}</small></div><div class="d">${esc(d)}</div></div>`).join("");
$("typeleg").innerHTML = "語の種類: " + Object.entries(TC).map(([k, c]) => `<span><i style="background:${c}"></i>${k}</span>`).join("");

// ---------- 1 ワードクラウド ----------
function showCloud(k) {
  const c = P.clouds[k];
  [...$("cloudtabs").children].forEach((b, i) => b.classList.toggle("on", i === k));
  $("cloud").innerHTML = (c.png ? `<img class="cloud" src="data:image/png;base64,${c.png}" alt="${esc(c.label)}">`
    : `<div class="empty">描ける語がありません</div>`) + `<div class="desc">${esc(c.desc)}</div>`;
}
$("cloudtabs").innerHTML = P.clouds.map((c, k) => `<button>${esc(c.label)}</button>`).join("");
[...$("cloudtabs").children].forEach((b, k) => b.onclick = () => showCloud(k));
showCloud(0);

// ---------- 2 語のランキング ----------
const COLS = [["term", "語"], ["type", "種類"], ["df", "文献数", 1], ["share", "出現率", 1], ["recent", `直近${P.recentYears}年`, 1],
  ["prev", "その前", 1], ["growth", "伸び", 1], ["parent", "上位語"]];
function renderTerms() {
  const q = $("tq").value.trim();
  let rows = P.terms.map(t => Object.assign({parent: (INFO[t.term] || {}).parent || ""}, t)).filter(t => !q || t.term.includes(q));
  rows.sort((a, b) => { const x = a[sortKey], y = b[sortKey];
    if (typeof x === "string" || typeof y === "string") return sortDir * String(x ?? "").localeCompare(String(y ?? ""), "ja");
    return sortDir * ((x ?? -1) - (y ?? -1)); });
  $("tcount").textContent = `${rows.length} 語`;
  const head = `<tr>${COLS.map(([k, l, num]) => `<th class="${num ? "num" : ""}" data-k="${k}">${l}${sortKey === k ? (sortDir < 0 ? " ▼" : " ▲") : ""}</th>`).join("")}</tr>`;
  const body = rows.slice(0, 300).map(t => `<tr class="click${t.term === sel ? " sel" : ""}" data-t="${esc(t.term)}">
    <td>${esc(t.term)}</td><td><span class="tag" style="background:${TC[t.type]}">${t.type}</span></td>
    <td class="num">${t.df}</td><td class="num">${(t.share * 100).toFixed(1)}%</td><td class="num">${t.recent}</td><td class="num">${t.prev}</td>
    <td class="num ${t.growth > 1.2 ? "up" : t.growth !== null && t.growth < 0.8 ? "down" : ""}">${t.growth === null ? "—" : "×" + t.growth.toFixed(2)}</td>
    <td>${esc(t.parent)}</td></tr>`).join("");
  $("terms").innerHTML = head + body;
  $("terms").querySelectorAll("th").forEach(th => th.onclick = () => { const k = th.dataset.k;
    if (sortKey === k) sortDir = -sortDir; else { sortKey = k; sortDir = ["term", "type", "parent"].includes(k) ? 1 : -1; } renderTerms(); });
  $("terms").querySelectorAll("tr.click").forEach(tr => tr.onclick = () => select(tr.dataset.t));
}
$("tq").oninput = renderTerms;

// ---------- 3 共起ネットワーク ----------
function renderNet() {
  if (!net.nodes.length) { $("p_net").innerHTML = `<div class="empty">つながりのある語がありません（文献が少ないか、語の出現が疎らです）</div>`; return; }
  const pos = new Map(net.nodes.map(n => [n.term, n])), maxJ = Math.max(...net.edges.map(e => e.jaccard));
  const S = userSel ? sel : null;  // 最初に自動で選んだ語では、ネットワークを暗くしない
  const near = new Set(); if (S) { near.add(S); net.edges.forEach(e => { if (e.a === S) near.add(e.b); if (e.b === S) near.add(e.a); }); }
  const lit = n => (S ? near.has(n.term) : hiComm < 0 || n.comm === hiComm);
  const traces = [];
  // つながりは強さで 3 段に分けて描く（線の太さを変えるため）
  for (const [lo, hi, w] of [[0, 0.34, 0.8], [0.34, 0.67, 1.8], [0.67, 1.01, 3.2]]) {
    const xs = [], ys = [];
    for (const e of net.edges) { const r = e.jaccard / maxJ; if (r < lo || r >= hi) continue;
      const a = pos.get(e.a), b = pos.get(e.b); const on = lit(a) && lit(b) && (!S || e.a === S || e.b === S);
      if (!on) continue; xs.push(a.x, b.x, null); ys.push(a.y, b.y, null); }
    traces.push({type: "scatter", mode: "lines", x: xs, y: ys, hoverinfo: "skip", line: {color: "rgba(100,116,139,0.45)", width: w}, showlegend: false});
  }
  const dim = [];
  for (const e of net.edges) { const a = pos.get(e.a), b = pos.get(e.b); if (lit(a) && lit(b) && (!S || e.a === S || e.b === S)) continue; dim.push(a.x, b.x, null, a.y, b.y, null); }
  traces.unshift({type: "scatter", mode: "lines", x: dim.filter((_, i) => i % 6 < 3), y: dim.filter((_, i) => i % 6 >= 3),
    hoverinfo: "skip", line: {color: "rgba(203,213,225,0.35)", width: 0.6}, showlegend: false});
  const maxDf = Math.max(...net.nodes.map(n => n.df));
  traces.push({type: "scatter", mode: "markers+text", x: net.nodes.map(n => n.x), y: net.nodes.map(n => n.y),
    text: net.nodes.map(n => n.term), textposition: "top center", customdata: net.nodes.map(n => n.term),
    textfont: {size: net.nodes.map(n => 9.5 + 4 * Math.sqrt(n.df / maxDf)), color: net.nodes.map(n => lit(n) ? "#111827" : "#cbd5e1")},
    marker: {size: net.nodes.map(n => 7 + 26 * Math.sqrt(n.df / maxDf)), color: net.nodes.map(n => net.communities[n.comm].color),
      opacity: net.nodes.map(n => lit(n) ? 0.9 : 0.15), line: {color: net.nodes.map(n => n.term === S ? "#111827" : "#fff"), width: net.nodes.map(n => n.term === S ? 2.5 : 1)}},
    hovertext: net.nodes.map(n => `<b>${esc(n.term)}</b><br>${n.df} 件・つながり ${n.degree}<br>まとまり ${n.comm + 1}`), hoverinfo: "text", showlegend: false});
  Plotly.react("p_net", traces, Object.assign({}, BASE, {margin: {l: 4, r: 4, t: 4, b: 4}, dragmode: "pan",
    xaxis: {visible: false}, yaxis: {visible: false, scaleanchor: "x"}}), CFG);
  const el = $("p_net"); el.removeAllListeners && el.removeAllListeners("plotly_click");
  el.on("plotly_click", ev => { const t = ev.points[0].customdata; if (t) select(t === sel ? null : t); });
}
$("comms").innerHTML = net.communities.map(c => `<div data-c="${c.id}"><b style="color:${c.color}">● まとまり ${c.id + 1}</b>${esc(c.terms.join("・"))}<span class="muted">（${c.size} 語）</span></div>`).join("");
$("comms").querySelectorAll("div").forEach(d => d.onclick = () => { const c = +d.dataset.c; hiComm = hiComm === c ? -1 : c; sel = null; renderNet(); });

// ---------- 4 オントロジー ----------
function renderTree() {
  const T = P.ontology.tree;
  if (!T.length) { $("p_tree").innerHTML = `<div class="empty">上下関係のある語がありません</div>`; return; }
  // 種類 → 上位語 → 下位語 の入れ子の四角。四角の大きさは文献数（下位語を含む）。クリックで 1 段ずつ掘り下げる
  const nkids = new Map(); T.forEach(x => { if (x.parent && !x.parent.startsWith("type:")) nkids.set(x.parent, (nkids.get(x.parent) || 0) + 1); });
  Plotly.react("p_tree", [{type: "treemap", ids: T.map(x => x.id), parents: T.map(x => x.parent),
    labels: T.map(x => nkids.get(x.id) ? `${x.label} ▸${nkids.get(x.id)}` : x.label),
    values: T.map(x => x.value), branchvalues: "remainder", maxdepth: 2, tiling: {pad: 2},
    marker: {colors: T.map(x => x.parent ? TC[x.type] : "#f1f5f9"), line: {color: "#fff", width: 1}},
    textfont: {color: T.map(x => x.parent ? "#fff" : "#334155"), size: 12}, pathbar: {visible: true, textfont: {size: 11}}, opacity: 0.92,
    hovertemplate: "<b>%{label}</b><br>%{value} 件<extra></extra>"}],
    Object.assign({}, BASE, {margin: {l: 4, r: 4, t: 26, b: 4}}), CFG);
  const el = $("p_tree"); el.removeAllListeners && el.removeAllListeners("plotly_treemapclick");
  el.on("plotly_treemapclick", ev => { const t = ev.points[0].id; if (t && INFO[t]) select(t, true); });
}
function renderRel() {
  if (!sel || !INFO[sel]) { Plotly.purge("p_rel"); $("p_rel").innerHTML = `<div class="empty">左の階層・ネットワーク・ランキングから語を選んでください</div>`; $("rel").innerHTML = ""; return; }
  if ($("p_rel").querySelector(".empty")) $("p_rel").innerHTML = "";
  const I = INFO[sel];
  // 中心の語のまわりに、関係ごとの向きで相手を並べる（上: 上位語、下: 下位語、右: 分類、左: 共起語、右下: 出願人）
  const groups = [
    ["上位語", I.parent ? [{label: I.parent, key: I.parent}] : [], -90, "#334155"],
    ["下位語", I.children.slice(0, 6).map(c => ({label: c, key: c})), 90, "#2563eb"],
    ["分類（IPC）", I.ipc.map(x => ({label: `${x.code}：${short(x.title, 9)}`, hover: `${x.code}：${x.title}<br>${x.n} 件・偏り ×${x.lift}`})), 0, "#0d9488"],
    ["共起語", I.cooc.map(x => ({label: x.term, key: x.term, hover: `${x.term}<br>${x.n} 件・Jaccard ${x.jaccard}`})), 180, "#d97706"],
    ["出願人", I.apps.map(x => ({label: short(x.name, 14), hover: `${x.name}<br>${x.n} 件・偏り ×${x.lift}`})), 45, "#7c3aed"]];
  const nodes = [{x: 0, y: 0, label: sel, color: TC[I.type], size: 30, key: null, hover: `${sel}<br>${I.df} 件・${I.type}`}], lines = [], labs = [];
  for (const [name, items, deg, color] of groups) {
    items.forEach((it, k) => {
      const spread = items.length > 1 ? (k - (items.length - 1) / 2) * (name === "下位語" ? 18 : 22) : 0;
      // 同じ群の相手は、半径を交互に変えて字が重ならないようにする
      const a = (deg + spread) * Math.PI / 180, r = (name === "下位語" || name === "上位語" ? 0.95 : 1.1) + (k % 2) * 0.32;
      const x = r * Math.cos(a), y = -r * Math.sin(a);
      nodes.push({x, y, label: it.label, color, size: 15, key: it.key || null, hover: it.hover || it.label});
      lines.push(0, x, null); lines.push(0, y, null);
    });
    if (items.length) labs.push(`<span><i style="background:${color}"></i>${name}</span>`);
  }
  Plotly.react("p_rel", [
    {type: "scatter", mode: "lines", x: lines.filter((_, i) => i % 6 < 3), y: lines.filter((_, i) => i % 6 >= 3), hoverinfo: "skip", line: {color: "#cbd5e1", width: 1.2}},
    {type: "scatter", mode: "markers+text", x: nodes.map(n => n.x), y: nodes.map(n => n.y), text: nodes.map(n => n.label),
     textposition: nodes.map((n, i) => i === 0 ? "middle center" : n.y > 0.2 ? "top center" : n.y < -0.2 ? "bottom center" : n.x > 0 ? "middle right" : "middle left"),
     textfont: {size: nodes.map((n, i) => i === 0 ? 13 : 10.5), color: nodes.map((n, i) => i === 0 ? "#fff" : "#1f2937")},
     marker: {size: nodes.map(n => n.size), color: nodes.map(n => n.color), opacity: 0.9, line: {color: "#fff", width: 1}},
     customdata: nodes.map(n => n.key), hovertext: nodes.map(n => n.hover), hoverinfo: "text"}],
    Object.assign({}, BASE, {margin: {l: 4, r: 4, t: 4, b: 4}, showlegend: false,
      xaxis: {visible: false, range: [-2.5, 2.5]}, yaxis: {visible: false, range: [-1.55, 1.45]}}), CFG);
  $("relleg").innerHTML = labs.join("");
  const el = $("p_rel"); el.removeAllListeners && el.removeAllListeners("plotly_click");
  el.on("plotly_click", ev => { const t = ev.points[0].customdata; if (t && INFO[t]) select(t, true); });
  const L = (t) => INFO[t] ? `<span class="lnk" data-t="${esc(t)}">${esc(t)}</span>` : esc(t);
  $("rel").innerHTML = `<h3>${esc(sel)} <span class="tag" style="background:${TC[I.type]}">${I.type}</span> <span class="muted">${I.df} 件</span></h3>` +
    `<div><b>の一種（上位語）</b>: ${I.parent ? L(I.parent) : '<span class="muted">なし</span>'}</div>` +
    `<div><b>下位語</b>: ${I.children.length ? I.children.map(L).join("") : '<span class="muted">なし</span>'}</div>` +
    `<div><b>分類される（IPC）</b>: ${I.ipc.length ? I.ipc.map(x => `${esc(x.code)}：${esc(x.title)}（${x.n} 件・×${x.lift}）`).join("、") : '<span class="muted">偏りのある分類なし</span>'}</div>` +
    `<div><b>共起する</b>: ${I.cooc.length ? I.cooc.map(x => L(x.term)).join("") : '<span class="muted">なし</span>'}</div>` +
    `<div><b>出願人</b>: ${I.apps.length ? I.apps.map(x => `${esc(x.name)}（${x.n} 件）`).join("、") : '<span class="muted">偏りのある出願人なし</span>'}</div>`;
  $("rel").querySelectorAll(".lnk").forEach(a => a.onclick = () => select(a.dataset.t, true));
}

// ---------- 5 文献の一覧 ----------
function renderDocs() {
  if (!sel || !P.index[sel]) { $("docs").innerHTML = ""; $("docdesc").textContent = "語を選ぶと、その語を含む文献を出します（新しい順に 200 件まで）。"; return; }
  const idx = P.index[sel].slice().sort((a, b) => (D.yr[b] ?? 0) - (D.yr[a] ?? 0));
  $("docdesc").textContent = `「${sel}」を含む文献 ${idx.length} 件（新しい順に 200 件まで）`;
  $("docs").innerHTML = `<tr><th>番号</th><th class="num">出願年</th><th>名称</th><th>出願人</th></tr>` +
    idx.slice(0, 200).map(i => `<tr><td>${esc(D.id[i])}</td><td class="num">${D.yr[i] ?? ""}</td><td>${esc(D.t[i])}</td><td>${esc(D.ap[i])}</td></tr>`).join("");
}

function select(t, keepComm) {
  sel = t; userSel = true; if (!keepComm) hiComm = -1;
  renderTerms(); renderNet(); renderRel(); renderDocs();
}
// 最初は、下位語を最も多く持つ語を選んでおく（関係のグラフが空にならないように）
sel = Object.entries(INFO).sort((a, b) => b[1].children.length - a[1].children.length || b[1].df - a[1].df)[0]?.[0] || null;
renderTerms(); renderNet(); renderTree(); renderRel(); renderDocs();
$("foot").innerHTML = `<b>注意</b> 語は形態素解析（janome）で名詞の連なりを複合語として取り出したものです。表記ゆれ（「端末」「端末装置」）や、` +
  `請求項に特有の言い回しが残ることがあります。オントロジーの上下関係は複合語の末尾の一致による規則で作っており、意味の上下（「の一種」）と合わない組` +
  `（例: 末尾が同じでも別物の語）が混ざります。分類・出願人の「偏り」は、その語を含む文献での割合 ÷ 全体の割合です。` +
  (P.ymax ? `「直近」は ${P.ymax - P.recentYears + 1}–${P.ymax} 年です。直近の出願は未公開分があり、少なく出ます。` : "");
</script>
</body>
</html>
"""
