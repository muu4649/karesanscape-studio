"""アプリの「分析」（ontomap.app.studio）: マップごとにクラスタ地図・統計ダッシュボード・言語処理を作り、配信する。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PID = "abc123def456"


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """サンプル 300 件を、アプリが取り込んだ形（source.csv・meta.json）で置く。"""
    monkeypatch.setenv("KSS_STUDIO_HOME", str(tmp_path))
    from ontomap.app import engine

    raw = pd.read_csv(ROOT / "sample" / "sample_patents.csv", encoding="utf-8-sig").head(300)
    src = pd.DataFrame({
        "doc_id": [f"D{i + 1:04d}" for i in range(len(raw))],
        "title": raw["発明の名称"], "abstract": raw["要約"], "problem": "", "solution": "", "use_text": "",
        "applicants": raw["出願人"], "filing_date": raw["出願日"], "ipc": raw["IPC"], "fi": "",
        "pub_number": raw["公報番号"], "claim1": "",
    })
    # 要約が空でも、課題・解決手段から要約を作れることを確かめるため、1 件だけ要約を消す
    src.loc[0, "abstract"], src.loc[0, "problem"], src.loc[0, "solution"] = "", "蓄電池の劣化を抑える", "充電の電流を下げる"
    d = engine.pdir(PID)
    d.mkdir(parents=True)
    src.to_csv(d / "source.csv", index=False)
    (d / "meta.json").write_text(json.dumps({"id": PID, "name": "サンプル", "n_docs": len(src), "created": "2026-12-16 10:00",
                                             "source_file": "sample_patents.csv"}, ensure_ascii=False), encoding="utf-8")
    return d


def test_to_patent_frame_fills_abstract_and_ipc():
    from ontomap.app.studio import to_patent_frame

    src = pd.DataFrame({"doc_id": ["D0001", "D0002"], "pub_number": ["特開2020-1", ""], "title": ["A", "B"],
                        "abstract": ["", "要約B"], "problem": ["課題A", ""], "solution": ["手段A", ""],
                        "ipc": ["", "H04W 4/00"], "fi": ["G06F 3/01", ""], "applicants": ["X社", "Y社"],
                        "filing_date": ["2020-01-01", "2021-02-03"], "claim1": ["", ""]})
    f = to_patent_frame(src)
    assert list(f["番号"]) == ["特開2020-1", "D0002"]
    assert f.loc[0, "要約"] == "課題A。手段A"
    assert list(f["IPC"]) == ["G06F 3/01", "H04W 4/00"]


def test_run_builds_three_pages_and_serves_only_inside(project):
    from fastapi.testclient import TestClient

    from ontomap.app import studio
    from ontomap.app.server import app

    st = studio.status(PID)
    assert st["stage"] == "none" and not any(p["ready"] for p in st["pages"])
    studio.run(PID)
    st = studio.status(PID)
    assert st["stage"] == "done", st
    assert all(p["ready"] for p in st["pages"])
    for rel in ("stats/ipc_subclass.csv", "textmining/terms.csv"):
        assert (studio.sdir(PID) / rel).exists()

    c = TestClient(app)
    r = c.get(f"/api/projects/{PID}/studio")
    assert r.status_code == 200 and r.json()["stage"] == "done"
    r = c.get(f"/studio/{PID}/textmining.html")
    assert r.status_code == 200 and "共起ネットワーク" in r.text
    assert c.get(f"/studio/{PID}/dashboard.html").status_code == 200
    # studio/ の外（source.csv）は出さない
    assert c.get(f"/studio/{PID}/..%2Fsource.csv").status_code == 404
    with pytest.raises(ValueError):
        studio.page_path(PID, "../source.csv")
    # ID の形が違えば断る
    assert c.get("/api/projects/BAD/studio").status_code == 400


def test_status_reports_interrupted_run(project):
    from ontomap.app import studio

    studio._write_status(PID, "running", 0.3, "途中")
    st = studio.status(PID)
    assert st["stage"] == "error" and "途中で止まりました" in st["error"]


def test_filter_data_matches_shared_filter_definition(project):
    """共通の絞り込み用のデータ: IPC は全件（無ければ FI）、キーワードの対象は名称＋要約（無ければ課題・解決手段）。"""
    from ontomap.app import engine

    src = pd.read_csv(project / "source.csv", dtype=str, keep_default_na=False)
    src.loc[1, "ipc"], src.loc[1, "fi"] = "", "G06F 3/01；Ｈ０４Ｗ ４/００"
    src.to_csv(project / "source.csv", index=False)
    docs = [{"id": r.doc_id, "title": r.title} for r in src.itertuples()]
    (project / "map.json").write_text(json.dumps({"docs": docs}, ensure_ascii=False), encoding="utf-8")

    out = {d["id"]: d for d in engine.filter_data(PID)["docs"]}
    assert len(out) == len(src)
    first = out["D0001"]
    assert "蓄電池の劣化を抑える" in first["text"] and "充電の電流を下げる" in first["text"]  # 要約が空なら課題＋解決手段
    assert out["D0002"]["ipcs"] == ["G06F3/01", "H04W4/00"]  # FI で補い、NFKC・空白を除いて大文字
    d3 = src.iloc[2]
    assert out["D0003"]["text"].startswith(d3["title"].lower()[:5])
    assert all(c == c.upper() and " " not in c for d in out.values() for c in d["ipcs"])


def test_filter_data_without_map_raises(project):
    from ontomap.app import engine

    with pytest.raises(ValueError):
        engine.filter_data(PID)
