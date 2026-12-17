"""画面（ontomap/app/web）の静的な検査: JavaScript が探す要素が、HTML か JavaScript の中の雛形にあるか。

v0.5.0 で画面の振り分けを作り直したとき、消した要素（旧い「分析」の見出しやタブなど）を JavaScript が探し続けると、
その画面を開いた時点で止まる。ブラウザを動かさずに、その取り残しを見つける。
"""
from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "ontomap" / "app" / "web"


def _ids() -> tuple[set[str], set[str], str]:
    """(HTML にある id, JavaScript の雛形にある id, JavaScript の本文) を返す。"""
    html = (WEB / "index.html").read_text(encoding="utf-8")
    js = (WEB / "app.js").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'id="([A-Za-z][\w-]*)"', html))
    js_ids = set(re.findall(r'id="([A-Za-z][\w-]*)"', js))
    # 雛形の id を引数で受け取る関数（例: wizNav(…, nextId = "wNext")）の既定値も、作られる id に数える
    js_ids |= set(re.findall(r'\w+Id = "([A-Za-z][\w-]*)"', js))
    return html_ids, js_ids, js


def test_every_queried_id_exists() -> None:
    """$("#…") と querySelector("#…") で探す id は、どれも HTML か雛形にある。"""
    html_ids, js_ids, js = _ids()
    queried = set(re.findall(r'\$\("#([A-Za-z][\w-]*)"\)', js)) | set(re.findall(r'querySelector\("#([A-Za-z][\w-]*)"\)', js))
    missing = sorted(queried - html_ids - js_ids)
    assert not missing, f"画面に無い要素を探しています: {missing}"


def test_views_and_workspace_nav() -> None:
    """切り替える画面（VIEWS）と、プロジェクトの中の移動の帯が HTML にある。"""
    html_ids, _, js = _ids()
    views = re.search(r"const VIEWS = \[(.*?)\];", js, re.S)
    assert views, "VIEWS の定義がありません"
    for v in re.findall(r'"(view\w+)"', views.group(1)):
        assert v in html_ids, v
    for i in ("wsNav", "wsTabs", "wsSub", "viewExplore", "viewSettings"):
        assert i in html_ids, i
    # 目的ごとの画面（技術マップ・統計・動向・技術探索・技術用語分析・辞書・データ・設定）
    for label in ("技術マップ", "統計・動向", "技術探索", "技術用語分析", "データ・設定", "技術関係マップ", "技術クラスタマップ", "出願動向"):
        assert f'label: "{label}"' in js, label


def test_routes_for_new_screens() -> None:
    """技術探索とデータ・設定の URL を開ける。"""
    _, _, js = _ids()
    assert 'h.startsWith("#/explore/")' in js and "openExplore(" in js
    assert 'h.startsWith("#/settings/")' in js and "openSettings(" in js
    # 旧い URL（?panel=bridges）は技術探索へ送る
    assert 'p.get("panel") === "bridges"' in js and '"#/explore/" + S.pid' in js


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))


def test_shared_filter_wiring() -> None:
    """共通の絞り込み: 画面ごとの効く条件の表、枠への受け渡し、枠からの知らせの出どころの確認、条件付きの CSV。"""
    html_ids, _, js = _ids()
    assert "pfChip" in html_ids and "lCsv" in html_ids and "guide" in html_ids
    sup = re.search(r"const PF_SUPPORT = \{(.*?)\};", js, re.S)
    assert sup, "PF_SUPPORT がありません"
    for key in ("map", "stats", "explore", "cluster", "dashboard", "text"):
        assert re.search(rf"\b{key}: \[", sup.group(1)), key
    # 枠のページからの知らせは、同じ出どころ・その枠からのものだけを受ける
    assert "e.origin !== location.origin" in js and "e.source !== frame.contentWindow" in js
    # CSV の頭には分析条件を付ける
    assert js.count("condRows(") >= 3 and "saveCsv(" in js


def test_patentmap_pages_accept_shared_filter() -> None:
    """出願動向と技術クラスタマップは、URL の共通の絞り込みを読み、変えたら親に知らせ、CSV に条件を付ける。"""
    from patentmap import theme

    assert "KSS.post" not in theme.EMBED_JS or "postMessage" in theme.EMBED_JS
    assert "location.origin" in theme.EMBED_JS  # 送り先は同じ出どころだけ
    root = Path(__file__).resolve().parents[1] / "patentmap"
    for name in ("dashboard.py", "visualize.py"):
        src = (root / name).read_text(encoding="utf-8")
        assert "KSS.params.get" in src, name
        assert "KSS.post(" in src, name
        assert "KSS.condRows(" in src, name
