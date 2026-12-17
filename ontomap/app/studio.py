"""KareSanScape Studio の「分析」: マップごとに、patentmap のクラスタ地図・統計ダッシュボード・言語処理を作る。

保存先は projects/<id>/studio/。
- patent_map.html   クラスタ地図（語の TF-IDF → UMAP → HDBSCAN、等高線の地形）
- dashboard.html    統計ダッシュボード（出願推移・出願人・IPC の説明付きランキングなど）
- textmining.html   言語処理（ワードクラウド・共起ネットワーク・オントロジー）
- stats/、textmining/  それぞれの集計表（CSV）
- status.json       作っている途中の進み具合
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path

import pandas as pd

from . import engine

PAGES = [
    {"key": "map", "label": "技術クラスタマップ", "file": "patent_map.html",
     "desc": "語の出方が似た特許を技術群にまとめた地図です。技術関係マップとは近さの測り方が違い、番号も対応しません。"},
    {"key": "dashboard", "label": "出願動向", "file": "dashboard.html",
     "desc": "出願の推移・出願人・IPC（説明付き）・共同出願を、絞り込みながら数え直します。"},
    {"key": "text", "label": "技術用語分析", "file": "textmining.html",
     "desc": "頻出語・注目語（ワードクラウド）、一緒に出る語（共起ネットワーク）、技術概念の関係図（語の上下関係）です。"},
]
_LOCK = threading.Lock()
_RUNNING: set[str] = set()


def sdir(pid: str) -> Path:
    return engine.pdir(pid) / "studio"


def _write_status(pid: str, stage: str, progress: float, message: str, error: str = "") -> None:
    d = sdir(pid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "status.json").write_text(json.dumps({"stage": stage, "progress": progress, "message": message, "error": error,
                                               "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False),
                                   encoding="utf-8")


def status(pid: str) -> dict:
    """作った状態と、作ったページの一覧。"""
    d = engine.pdir(pid)
    if not (d / "meta.json").exists():
        raise ValueError("マップが見つかりません")
    st = engine.read_json(sdir(pid) / "status.json", {"stage": "none", "progress": 0.0, "message": "まだ作っていません"})
    if pid in _RUNNING and st.get("stage") not in ("done", "error"):
        st["stage"] = st.get("stage") or "running"
    elif pid not in _RUNNING and st.get("stage") not in ("done", "error", "none"):
        st = {"stage": "error", "progress": 0.0, "message": "", "error": "前回の計算が途中で止まりました。作り直してください"}
    pages = [dict(p, ready=(sdir(pid) / p["file"]).exists()) for p in PAGES]
    return dict(st, pages=pages)


def start(pid: str, force: bool = False) -> dict:
    """分析を作り始める（作ってあれば、force でない限り何もしない）。"""
    st = status(pid)
    with _LOCK:
        if pid in _RUNNING:
            return st
        if st["stage"] == "done" and not force:
            return st
        _RUNNING.add(pid)
    _write_status(pid, "queued", 0.0, "順番を待っています")
    threading.Thread(target=_run_safe, args=(pid,), daemon=True).start()
    return status(pid)


def to_patent_frame(src: pd.DataFrame) -> pd.DataFrame:
    """マップの source.csv を、patentmap の読み込みの形（列名）にそろえる。

    要約が空の文書は、課題と解決手段をつないで要約の代わりにする。IPC が空なら FI を使う（FI の記号は IPC と同じ形で始まる）。
    """
    def col(name: str) -> pd.Series:
        return src[name].fillna("").astype(str) if name in src else pd.Series([""] * len(src), index=src.index)

    pub, doc_id = col("pub_number"), col("doc_id")
    abstract = col("abstract")
    alt = (col("problem") + "。" + col("solution")).str.strip("。")
    ipc, fi = col("ipc"), col("fi")
    return pd.DataFrame({
        "番号": [p if p.strip() else d for p, d in zip(pub, doc_id)],
        "名称": col("title"),
        "要約": [a if a.strip() else b for a, b in zip(abstract, alt)],
        "請求項": col("claim1"),
        "出願人": col("applicants"),
        "出願日": col("filing_date"),
        "IPC": [i if i.strip() else f for i, f in zip(ipc, fi)],
    })


def _run_safe(pid: str) -> None:
    try:
        run(pid)
    except Exception as e:  # noqa: BLE001  画面に理由を出すため、すべて受け止める
        _write_status(pid, "error", 0.0, "", f"{e}\n{traceback.format_exc(limit=3)}")
    finally:
        with _LOCK:
            _RUNNING.discard(pid)


def run(pid: str) -> None:
    """クラスタ地図・統計ダッシュボード・言語処理を作る。"""
    from patentmap.dashboard import write_dashboard
    from patentmap.loader import load_patents
    from patentmap.pipeline import MapConfig, build_map
    from patentmap.stats import prepare, write_stats
    from patentmap.textmining import TextMiningConfig, write_textmining, write_textmining_csv
    from patentmap.visualize import NOISE_COLOR, PALETTE, write_html

    d = sdir(pid)
    d.mkdir(parents=True, exist_ok=True)
    meta = engine.read_json(engine.pdir(pid) / "meta.json", {})
    name = meta.get("name") or "マップ"
    note = f"{meta.get('source_file', '')}（{meta.get('n_docs', '')} 件、{meta.get('created', '')} 取り込み）"
    _write_status(pid, "running", 0.05, "文書を読み込んでいます")
    src = pd.read_csv(engine.pdir(pid) / "source.csv", dtype=str, keep_default_na=False)
    tmp = d / "_input.csv"
    to_patent_frame(src).to_csv(tmp, index=False, encoding="utf-8-sig")
    docs, _ = load_patents(tmp, {"id": "番号", "title": "名称", "abstract": "要約", "claims": "請求項",
                                 "applicant": "出願人", "date": "出願日", "ipc": "IPC"})
    tmp.unlink(missing_ok=True)
    docs = prepare(docs)

    _write_status(pid, "running", 0.15, "クラスタ地図を作っています（語の取り出し・UMAP・HDBSCAN）")
    result = build_map(docs, MapConfig())
    write_html(result, d / "patent_map.html", f"{name}｜クラスタ地図", note)

    _write_status(pid, "running", 0.6, "統計ダッシュボードと集計表を作っています")
    clusters = [{"id": int(c), "name": n, "color": NOISE_COLOR if c < 0 else PALETTE[int(c) % len(PALETTE)]}
                for c, n in zip(result.clusters["cluster"], result.clusters["name"])]
    write_dashboard(result.docs, d / "dashboard.html", f"{name}｜統計ダッシュボード", note, clusters=clusters)
    write_stats(result.docs, d / "stats")

    _write_status(pid, "running", 0.75, "言語処理（ワードクラウド・共起ネットワーク・オントロジー）を作っています")
    _, tres = write_textmining(docs, d / "textmining.html", f"{name}｜言語処理", note, cfg=TextMiningConfig())
    write_textmining_csv(tres, d / "textmining")
    _write_status(pid, "done", 1.0, f"作りました（クラスタ {int((result.clusters['cluster'] >= 0).sum())} 個・"
                                    f"語 {tres['n_vocab']} 種・上下関係 {tres['ontology']['n_isa']}）")


def page_path(pid: str, rel: str) -> Path:
    """studio/ の中のファイルだけを返す（フォルダの外を指す名前は断る）。"""
    base = sdir(pid).resolve()
    p = (base / rel).resolve()
    if base not in p.parents and p != base:
        raise ValueError("ファイルが見つかりません")
    if not p.is_file():
        raise ValueError("ファイルが見つかりません")
    return p
