"""基礎統計のダッシュボード（単一 HTML）を書き出す。

文献ごとの小さなデータ（年・出願人・IPC・法的状態・クラスタ）を HTML に埋め込み、
集計はブラウザで行う。こうすると、出願年・出願人・IPC・キーワードで絞ったときに、
すべてのグラフと表をその条件で数え直せる。
絞り込みをしていないときの数は、stats.py が書き出す CSV と一致する（tests で確かめる）。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .theme import apply_theme
from .ipc_dict import SOURCE as IPC_SOURCE, describe_many
from .stats import INCOMPLETE_YEARS, IPC_SECTIONS, ipc_level


def build_payload(docs: pd.DataFrame, title: str, source_note: str = "", recent_years: int = 3,
                  clusters: Optional[List[Dict[str, Any]]] = None, links: Optional[List[Dict[str, str]]] = None,
                  year_label: str = "出願年") -> Dict[str, Any]:
    """stats.prepare 済みの文献から、HTML に埋め込むデータを作る。

    clusters: 地図を作ったときのクラスタ（id, name, color）。docs に cluster 列があるときに使う。
    """
    app_count = Counter(a for xs in docs["applicants_list"] for a in xs)
    apps = [a for a, _ in sorted(app_count.items(), key=lambda x: (-x[1], x[0]))]
    app_idx = {a: i for i, a in enumerate(apps)}
    code_count = Counter(c for xs in docs["ipc_list"] for c in xs)
    codes = sorted(code_count)
    code_idx = {c: i for i, c in enumerate(codes)}
    # IPC の説明（特許庁の IPC 分類表 2026.01）。集計で使う階層の記号と、文献の記号の分だけ持たせる
    level_codes = {ipc_level(c, lv) for c in codes for lv in ("section", "class", "subclass", "maingroup")} - {None}
    ipc_titles = describe_many(sorted(level_codes | set(codes)))
    statuses = [s for s, _ in Counter(s for s in docs["status"].fillna("").astype(str) if s.strip()).most_common()]
    st_idx = {s: i for i, s in enumerate(statuses)}
    years = docs["year"].dropna()
    has_cl = clusters is not None and "cluster" in docs.columns

    def trunc(s: str, n: int) -> str:
        s = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
        return s if len(s) <= n else s[:n] + "…"

    return {
        "title": title,
        "sourceNote": source_note,
        "recentYears": recent_years,
        "incompleteYears": INCOMPLETE_YEARS if year_label == "出願年" else 0,
        "yearLabel": year_label,
        "years": {"min": int(years.min()) if len(years) else None, "max": int(years.max()) if len(years) else None},
        "apps": apps,
        "codes": codes,
        "statuses": statuses,
        "sections": IPC_SECTIONS,
        "ipcTitles": ipc_titles,
        "ipcSource": IPC_SOURCE,
        "clusters": clusters if has_cl else [],
        "links": links or [],
        "docs": {
            "id": docs["id"].astype(str).tolist(),
            "t": [trunc(s, 100) for s in docs["title"]],
            # キーワードの対象（名称＋要約の先頭 400 字。アプリの共通の絞り込みと同じ定義）
            "ab": [("" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s))[:400] for s in docs["abstract"]]
            if "abstract" in docs.columns else [""] * len(docs),
            "yr": [int(v) if not pd.isna(v) else None for v in docs["year"]],
            "ap": [[app_idx[a] for a in xs] for xs in docs["applicants_list"]],
            "ipc": [[code_idx[c] for c in xs] for xs in docs["ipc_list"]],
            "st": [st_idx.get(str(s), -1) if str(s).strip() else -1 for s in docs["status"].fillna("")],
            "cl": [int(c) for c in docs["cluster"]] if has_cl else [],
        },
    }


def write_dashboard(docs: pd.DataFrame, path: Path, title: str = "特許の統計ダッシュボード", source_note: str = "",
                    recent_years: int = 3, clusters: Optional[List[Dict[str, Any]]] = None,
                    links: Optional[List[Dict[str, str]]] = None, year_label: str = "出願年") -> Path:
    """ダッシュボードの HTML を書き出す（plotly.js を同梱し、オフラインで開ける）。

    year_label: 年を公開日から取ったときは「公開年」にする（画面の「出願年」をすべて置き換える）。
    """
    from plotly.offline import get_plotlyjs

    payload = build_payload(docs, title, source_note, recent_years, clusters, links, year_label)
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    title_html = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    html = (apply_theme(DASHBOARD_TEMPLATE).replace("出願年", year_label).replace("__TITLE__", title_html)
            .replace("__PLOTLYJS__", get_plotlyjs())
            .replace("__PAYLOAD__", data))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


DASHBOARD_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f4f6f9;--panel:#ffffff;--line:#e3e8ef;--text:#1f2937;--muted:#6b7280;--accent:#2563eb;--soft:#eef2f7;--up:#15803d;--down:#b91c1c}
*{box-sizing:border-box}
body{margin:0;font-family:"Hiragino Sans","Noto Sans JP","Yu Gothic UI",Meiryo,sans-serif;background:var(--bg);color:var(--text)}
header{padding:12px 20px;background:var(--panel);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:20px;flex-wrap:wrap}
.ttl h1{font-size:18px;margin:0;font-weight:700}
.ttl .src{color:var(--muted);font-size:11px;margin-top:2px}
nav{margin-left:auto;display:flex;gap:8px}
nav a{font-size:12px;color:var(--accent);text-decoration:none;border:1px solid #bfdbfe;border-radius:6px;padding:5px 10px;background:#eff6ff}
nav a:hover{background:#dbeafe}
.filters{position:sticky;top:0;z-index:5;background:#ffffffee;backdrop-filter:blur(4px);border-bottom:1px solid var(--line);
  padding:8px 16px;display:flex;gap:10px;align-items:flex-end;flex-wrap:wrap;font-size:12px}
.chips-row{display:flex;gap:8px;align-items:center;padding:6px 16px;border-bottom:1px solid var(--line);background:#fff;font-size:12px}
.chips-row[hidden]{display:none}
.chips-row .lb{color:var(--muted);font-size:10.5px;white-space:nowrap}
.f{display:flex;flex-direction:column;gap:2px}
.f .lb{color:var(--muted);font-size:10.5px}
select,input[type=text]{background:#fff;color:var(--text);border:1px solid #cfd7e3;border-radius:6px;padding:5px 7px;font-size:12px}
input[type=text]{width:180px}
select:focus,input[type=text]:focus{outline:2px solid #bfdbfe;border-color:var(--accent)}
button{background:#fff;color:var(--text);border:1px solid #cfd7e3;border-radius:6px;padding:5px 10px;font-size:12px;cursor:pointer}
button:hover{border-color:var(--accent);color:var(--accent)}
.chips{display:flex;gap:6px;flex-wrap:wrap;align-items:center;min-height:24px}
.chip{background:#eff6ff;color:#1e40af;border:1px solid #bfdbfe;border-radius:12px;padding:2px 9px;font-size:11px;cursor:pointer}
.chip:hover{background:#dbeafe}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(118px,1fr));gap:10px;padding:14px 20px 0}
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
.card .desc{color:var(--muted);font-size:11px;margin:2px 0 4px}
.plot{width:100%;height:330px}
.plot.tall{height:420px}
.empty{color:var(--muted);font-size:12px;padding:30px 0;text-align:center}
table{width:100%;border-collapse:collapse;font-size:11.5px}
th,td{padding:4px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:600;background:#fbfcfe;position:sticky;top:0;cursor:pointer;white-space:nowrap}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
tr.click{cursor:pointer}
tr.click:hover td{background:#f8fafc}
.tbl{max-height:380px;overflow:auto}
.up{color:var(--up);font-weight:700}.down{color:var(--down);font-weight:700}
.bar{display:inline-block;height:7px;background:var(--accent);border-radius:3px;vertical-align:middle;margin-right:5px;opacity:.75}
.foot{padding:0 20px 24px;color:var(--muted);font-size:11px;line-height:1.6}
.foot b{color:#92400e}
@media (max-width:1100px){.grid{grid-template-columns:1fr}.card.wide{grid-column:span 1}}
</style>
</head>
<body>
<header>
  <div class="ttl"><h1 id="ttl"></h1><div class="src" id="src"></div></div>
  <nav id="links"></nav>
</header>
<div class="filters">
  <div class="f"><span class="lb">出願年</span><span><select id="y0"></select> 〜 <select id="y1"></select></span></div>
  <div class="f"><span class="lb">出願人（名前の一部）</span><input type="text" id="app" list="appList" placeholder="すべて" style="width:128px"><datalist id="appList"></datalist></div>
  <div class="f"><span class="lb" title="すべての IPC のどれかが、この文字で始まれば一致（空白は無視）">IPC（前方一致）</span><input type="text" id="ipcq" placeholder="例: H04W" style="width:110px"></div>
  <div class="f"><span class="lb" title="空白で区切ると、すべての語を含む文献を出します">キーワード（名称・要約）</span><input type="text" id="q" placeholder="例: 基地局" style="width:124px"></div>
  <div class="f"><span class="lb">IPC の集計階層</span>
    <select id="level"><option value="section">セクション</option><option value="class">クラス</option>
      <option value="subclass" selected>サブクラス</option><option value="maingroup">メイングループ</option></select></div>
  <div class="f"><span class="lb" title="ランキングに出す件数">上位の件数</span>
    <select id="topn"><option>10</option><option selected>15</option><option>20</option><option>30</option></select></div>
  <div class="f"><span class="lb">&nbsp;</span><span><button id="reset">リセット</button> <button id="dl" title="絞り込んだ文献をCSVで保存">CSV</button></span></div>
</div>
<div class="chips-row" id="chipsRow"><span class="lb">絞り込み中</span><div class="chips" id="chips"></div></div>
<div class="kpis" id="kpis"></div>
<div class="grid">
  <div class="card wide"><h2><span class="no">1</span>出願件数の推移</h2>
    <div class="desc">棒は出願年ごとの件数、線は累積。斜線の年は未公開分があり少なく出ます（年が出願日のとき）。帯は「直近」の期間。</div>
    <div class="plot" id="p_year"></div></div>
  <div class="card"><h2><span class="no">2</span>出願人ランキング</h2>
    <div class="desc">共同出願はそれぞれの出願人に 1 件ずつ数えます。棒をクリックするとその出願人で絞り込みます。</div>
    <div class="plot tall" id="p_app"></div></div>
  <div class="card"><h2><span class="no">3</span>出願人 × 出願年</h2>
    <div class="desc">上位の出願人が、いつ出願を増やした・減らしたか。</div>
    <div class="plot tall" id="p_appyear"></div></div>
  <div class="card"><h2><span class="no">4</span>IPC ランキング</h2>
    <div class="desc">1 件の文献に複数の分類があれば、それぞれに数えます。棒をクリックするとその分類で絞り込みます。分類の説明は特許庁の IPC 分類表（日本語版 2026.01）から取り、括弧の注記は省いています。</div>
    <div class="plot tall" id="p_ipc"></div></div>
  <div class="card"><h2><span class="no">5</span>IPC × 出願年</h2>
    <div class="desc">上位の分類の出願が、どの年に集まっているか。</div>
    <div class="plot tall" id="p_ipcyear"></div></div>
  <div class="card"><h2><span class="no">6</span>出願人 × IPC</h2>
    <div class="desc">各出願人が、どの分類に出願しているか（技術の陣地）。</div>
    <div class="plot tall" id="p_appipc"></div></div>
  <div class="card"><h2><span class="no">7</span>IPC セクションの構成</h2>
    <div class="desc">A〜H の 8 つのセクションごとの件数（1 件に複数のセクションがあればそれぞれに数える）。3% 未満は凡例で示します。</div>
    <div class="plot tall" id="p_section"></div></div>
  <div class="card"><h2><span class="no">8</span>共同出願の組み合わせ</h2>
    <div class="desc">2 者の組み合わせごとの件数。</div>
    <div class="plot tall" id="p_co"></div></div>
  <div class="card"><h2><span class="no">9</span>法的状態</h2>
    <div class="desc">登録・審査中などの内訳（データに法的状態の列があるとき）。</div>
    <div class="plot tall" id="p_status"></div></div>
  <div class="card wide" id="card_cl"><h2><span class="no">10</span>クラスタ × 出願年</h2>
    <div class="desc">俯瞰マップのクラスタごとの出願年の分布。右端の数字は直近の期間の比率。</div>
    <div class="plot tall" id="p_clyear"></div></div>
  <div class="card wide"><h2><span class="no">11</span>出願人の一覧</h2>
    <div class="desc">見出しをクリックすると並べ替え、行をクリックするとその出願人で絞り込みます。「新規」は初出年が直近の期間に入る出願人。</div>
    <div class="tbl" id="t_app"></div></div>
  <div class="card wide"><h2><span class="no">12</span>文献の一覧</h2>
    <div class="desc">絞り込んだ文献のうち、出願年の新しい順に 200 件まで。</div>
    <div class="tbl" id="t_doc"></div></div>
</div>
<div class="foot" id="foot"></div>
<script>__PLOTLYJS__</script>
<script>
const P = __PAYLOAD__;
const D = P.docs, N = D.id.length;
const $ = id => document.getElementById(id);
const YMIN = P.years.min, YMAX = P.years.max, RY = P.recentYears;
const CLS = {}; P.clusters.forEach(c => CLS[c.id] = c);
const DEFAULTS = {y0: YMIN, y1: YMAX, app: "", ipc: "", q: [], level: "subclass", topn: 15, sortKey: "n", sortDir: -1};
const st = Object.assign({}, DEFAULTS);
// アプリから渡された共通の絞り込み（出願年・出願人・IPC・キーワード）
{
  const g = k => KSS.params.get(k) || "";
  if (YMIN !== null) { const c = v => Math.min(YMAX, Math.max(YMIN, +v)); if (g("y0")) st.y0 = c(g("y0")); if (g("y1")) st.y1 = c(g("y1")); if (st.y0 > st.y1) [st.y0, st.y1] = [st.y1, st.y0]; }
  st.app = g("app"); st.ipc = g("ipc"); st.q = KSS.norm(g("q")).split(/\s+/).filter(Boolean);
}
const CFG = {displaylogo: false, responsive: true, modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d"]};
const BLUES = [[0, "#ffffff"], [0.0001, "#eff6ff"], [0.25, "#bfdbfe"], [0.5, "#60a5fa"], [0.75, "#2563eb"], [1, "#1e3a8a"]];
const BASE = {paper_bgcolor: "#fff", plot_bgcolor: "#fff", font: {family: "Hiragino Sans, Noto Sans JP, Meiryo, sans-serif", size: 11, color: "#172B3A"},
  margin: {l: 10, r: 10, t: 8, b: 30}, hoverlabel: {bgcolor: "#fff", bordercolor: "#cbd5e1", font: {color: "#1f2937"}}};

function esc(s) { return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function pct(v) { return v === null || v === undefined || isNaN(v) ? "—" : (v * 100).toFixed(v < 0.1 ? 1 : 0) + "%"; }
function growthHtml(g) { return g === null || g === undefined ? "—" : `<span class="${g >= 1 ? "up" : "down"}">×${g.toFixed(2)}</span>`; }
function short(s, n) { return s.length > n ? s.slice(0, n - 1) + "…" : s; }
function lv(code, level) {
  if (level === "section") return code[0];
  if (level === "class") return code.slice(0, 3);
  if (level === "subclass") return code.slice(0, 4);
  const m = code.match(/^([A-H]\d{2}[A-Z]) (\d+)\//); return m ? `${m[1]} ${m[2]}/00` : null;
}
function docCodes(i, level) { const s = new Set(); for (const k of D.ipc[i]) { const c = lv(P.codes[k], level); if (c) s.add(c); } return s; }
const YEARS = YMIN === null ? [] : Array.from({length: YMAX - YMIN + 1}, (_, k) => YMIN + k);
// 「直近」はデータ全体の最新年を含む RY 年（絞り込みに左右されない。stats.py と同じ定義）
const inRecent = y => y !== null && y > YMAX - RY && y <= YMAX;
const inPrev = y => y !== null && y > YMAX - 2 * RY && y <= YMAX - RY;
const incomplete = y => y > YMAX - P.incompleteYears;
const HAS_IPC = D.ipc.some(x => x.length), HAS_ST = P.statuses.length > 0, HAS_CL = P.clusters.length > 0;
// 出願人ごとの初出年（全データで）
const FIRST = new Array(P.apps.length).fill(null);
for (let i = 0; i < N; i++) { const y = D.yr[i]; if (y === null) continue; for (const a of D.ap[i]) if (FIRST[a] === null || y < FIRST[a]) FIRST[a] = y; }
// キーワードの対象: 名称＋要約（NFKC・小文字。アプリの共通の絞り込みと同じ）
const TL = D.t.map((t, i) => KSS.norm(t + " " + ((D.ab || [])[i] || "")));
const APN = P.apps.map(a => KSS.norm(a));
const CODEN = P.codes.map(c => c.replace(/\s+/g, "").toUpperCase());

// ---------- 画面の初期化 ----------
$("ttl").textContent = P.title;
$("src").textContent = P.sourceNote || "";
$("links").innerHTML = P.links.map(l => `<a href="${esc(l.href)}">${esc(l.label)}</a>`).join("");
document.title = P.title;
for (const id of ["y0", "y1"]) $(id).innerHTML = YEARS.map(y => `<option>${y}</option>`).join("");
$("appList").innerHTML = P.apps.slice(0, 300).map(a => `<option value="${esc(a)}">`).join("");
$("foot").innerHTML = `<b>注意</b> ` + (P.incompleteYears ? `出願から公開まで約 1 年 6 か月かかるため、直近 ${P.incompleteYears} 年の件数は少なく出ます。`
    : `年は公開（発行）日から取っています。出願の時期とは 1 年半ほどずれます。`) +
  `「直近」はデータの最新年（${YMAX ?? "—"}年）を含む ${RY} 年、「伸び」は直近 ${RY} 年 ÷ その前の ${RY} 年です。` +
  `出願人は表記どおりに数えます（社名変更や表記ゆれは、名寄せ表 --applicant-aliases でまとめてください）。` +
  `同じ発明の公開公報と登録公報、分割出願は別の文献として数えます。`;

// ---------- 絞り込み ----------
function filtered() {
  const out = [];
  const full = YMIN === null || (st.y0 === YMIN && st.y1 === YMAX);
  // 出願人は名前の一部、IPC はすべての IPC のどれかの前方一致（空白を除いて比べる）。アプリの共通の絞り込みと同じ定義
  const ipcq = st.ipc.toUpperCase().replace(/\s+/g, "");
  const appq = KSS.norm(st.app).trim();
  for (let i = 0; i < N; i++) {
    const y = D.yr[i];
    if (y === null ? !full : (y < st.y0 || y > st.y1)) continue;
    if (appq && !D.ap[i].some(a => APN[a].includes(appq))) continue;
    if (ipcq && !D.ipc[i].some(k => CODEN[k].startsWith(ipcq))) continue;
    if (st.q.length && !st.q.every(w => TL[i].includes(w))) continue;
    out.push(i);
  }
  return out;
}

function renderChips() {
  const c = [];
  if (YMIN !== null && (st.y0 !== YMIN || st.y1 !== YMAX)) c.push(["year", `出願年 ${st.y0}〜${st.y1}`]);
  if (st.app) c.push(["app", `出願人「${short(st.app, 24)}」を含む`]);
  if (st.ipc) c.push(["ipc", `IPC: ${st.ipc}`]);
  if (st.q.length) c.push(["q", `キーワード: ${st.q.join(" ")}`]);
  $("chipsRow").hidden = !c.length;
  $("chips").innerHTML = c.length ? c.map(([k, t]) => `<span class="chip" data-k="${k}" title="クリックで解除">${esc(t)} ✕</span>`).join("")
    : `<span style="color:var(--muted)">なし（全 ${N.toLocaleString()} 件）</span>`;
  for (const el of document.querySelectorAll(".chip")) el.onclick = () => {
    const k = el.dataset.k;
    if (k === "year") { st.y0 = YMIN; st.y1 = YMAX; } else if (k === "app") st.app = "";
    else if (k === "ipc") st.ipc = ""; else if (k === "q") st.q = [];
    sync(); render();
  };
}

function sync() {
  if (YMIN !== null) { $("y0").value = st.y0; $("y1").value = st.y1; }
  $("app").value = st.app; $("ipcq").value = st.ipc; $("q").value = st.q.join(" ");
  $("level").value = st.level; $("topn").value = st.topn;
}

// ---------- 集計 ----------
function countBy(idx, keysOf) {
  const m = new Map();
  for (const i of idx) for (const k of keysOf(i)) m.set(k, (m.get(k) || 0) + 1);
  return [...m.entries()].sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])));
}
function yearMatrix(idx, keys, keysOf) {
  const pos = new Map(keys.map((k, r) => [k, r]));
  const z = keys.map(() => YEARS.map(() => 0));
  for (const i of idx) { const y = D.yr[i]; if (y === null) continue;
    for (const k of keysOf(i)) { const r = pos.get(k); if (r !== undefined) z[r][y - YMIN]++; } }
  return z;
}
function recentPrev(idx, test) {
  let r = 0, p = 0;
  for (const i of idx) { if (!test(i)) continue; if (inRecent(D.yr[i])) r++; else if (inPrev(D.yr[i])) p++; }
  return [r, p];
}

// ---------- 描画 ----------
function renderKpis(idx) {
  const apps = new Set(); let joint = 0;
  for (const i of idx) { D.ap[i].forEach(a => apps.add(a)); if (D.ap[i].length >= 2) joint++; }
  const yc = YEARS.map(y => 0); for (const i of idx) if (D.yr[i] !== null) yc[D.yr[i] - YMIN]++;
  let peak = null; yc.forEach((n, k) => { if (n > 0 && (peak === null || n > yc[peak])) peak = k; });
  const [r, p] = recentPrev(idx, () => true);
  const ys = idx.map(i => D.yr[i]).filter(y => y !== null);
  const k = [
    ["文献数", idx.length.toLocaleString(), "件", idx.length === N ? "全件" : `全 ${N.toLocaleString()} 件の ${pct(idx.length / N)}`],
    ["出願人の数", apps.size.toLocaleString(), "者", "共同出願の相手を含む"],
    ["共同出願率", pct(idx.length ? joint / idx.length : null), "", `${joint.toLocaleString()} 件`],
    ["出願年", ys.length ? `${Math.min(...ys)}–${Math.max(...ys)}` : "—", "", ys.length < idx.length ? `年が不明 ${idx.length - ys.length} 件` : ""],
    ["ピーク年", peak === null ? "—" : YEARS[peak], "", peak === null ? "" : `${yc[peak]} 件`],
    [`直近${RY}年の件数`, r.toLocaleString(), "件", `比率 ${pct(idx.length ? r / idx.length : null)}`],
    ["伸び", p ? (r / p).toFixed(2) : "—", "倍", `直近${RY}年 ÷ その前の${RY}年（${p} 件）`],
  ];
  $("kpis").innerHTML = k.map(([a, b, u, d]) => `<div class="kpi"><div class="k">${a}</div><div class="v">${b}<small>${u}</small></div><div class="d">${d}</div></div>`).join("");
}

function empty(id, msg) { Plotly.purge($(id)); $(id).innerHTML = `<div class="empty">${msg}</div>`; }
function plot(id, data, layout) { const el = $(id); if (el.querySelector(".empty")) el.innerHTML = "";
  Plotly.react(el, data, Object.assign({}, BASE, layout), CFG); }

function renderYear(idx) {
  if (YMIN === null) return empty("p_year", "日付の列がないため、年の推移は出せません");
  const n = YEARS.map(() => 0); for (const i of idx) if (D.yr[i] !== null) n[D.yr[i] - YMIN]++;
  let c = 0; const cum = n.map(v => c += v);
  const colors = YEARS.map(y => incomplete(y) ? "rgba(58,123,188,0.35)" : "#3A7BBC");
  plot("p_year", [
    {type: "bar", x: YEARS, y: n, name: "件数", marker: {color: colors, pattern: {shape: YEARS.map(y => incomplete(y) ? "/" : ""), fgcolor: "#2563eb", size: 5}},
     hovertemplate: "%{x}年: %{y} 件<extra></extra>"},
    {type: "scatter", mode: "lines+markers", x: YEARS, y: cum, name: "累積", yaxis: "y2", line: {color: "#f59e0b", width: 2}, marker: {size: 4},
     hovertemplate: "%{x}年までの累積: %{y} 件<extra></extra>"}],
    {margin: {l: 44, r: 50, t: 10, b: 34}, showlegend: true, legend: {orientation: "h", x: 0, y: 1.12},
     xaxis: {dtick: YEARS.length > 20 ? 2 : 1, tickangle: 0}, yaxis: {title: {text: "件数"}, gridcolor: "#eef2f7"},
     yaxis2: {overlaying: "y", side: "right", title: {text: "累積"}, showgrid: false, rangemode: "tozero"},
     shapes: [{type: "rect", xref: "x", yref: "paper", x0: YMAX - RY + 0.5, x1: YMAX + 0.5, y0: 0, y1: 1, fillcolor: "rgba(245,158,11,0.10)", line: {width: 0}, layer: "below"}],
     annotations: [{xref: "x", yref: "paper", x: YMAX - RY / 2 + 0.5, y: 1, yanchor: "bottom", text: `直近${RY}年`, showarrow: false, font: {size: 10, color: "#b45309"}}]});
}

function hbar(id, items, color, hover, onClick, emptyMsg) {
  if (!items.length) return empty(id, emptyMsg || "該当なし");
  const rev = items.slice().reverse();
  plot(id, [{type: "bar", orientation: "h", y: rev.map(x => x.label), x: rev.map(x => x.n), text: rev.map(x => x.n), textposition: "outside",
    cliponaxis: false, marker: {color: rev.map(x => x.color || color)}, customdata: rev.map(x => x.key), hovertext: rev.map(hover), hoverinfo: "text"}],
    {margin: {l: 10, r: 40, t: 4, b: 26}, yaxis: {automargin: true, tickfont: {size: 11}}, xaxis: {gridcolor: "#eef2f7"}, bargap: 0.25});
  const el = $(id); el.removeAllListeners && el.removeAllListeners("plotly_click");
  if (onClick) el.on("plotly_click", ev => onClick(ev.points[0].customdata));
}

function heat(id, rows, z, emptyMsg, extra) {
  if (!rows.length || YMIN === null) return empty(id, emptyMsg);
  const text = z.map(r => r.map(v => v ? String(v) : ""));
  plot(id, [{type: "heatmap", x: extra?.x || YEARS, y: rows, z, text, customdata: extra?.customdata, texttemplate: "%{text}", textfont: {size: 9},
    colorscale: BLUES, showscale: false, xgap: 1, ygap: 1, hovertemplate: (extra?.hover || "%{y}<br>%{x}年: %{z} 件") + "<extra></extra>"}],
    {margin: {l: 10, r: 10, t: 4, b: 30}, yaxis: {automargin: true, autorange: "reversed", tickfont: {size: 11}},
     xaxis: {dtick: extra?.x ? undefined : (YEARS.length > 20 ? 2 : 1), tickangle: 0, side: "bottom", type: extra?.x ? "category" : "linear", automargin: true}});
}

function renderApps(idx) {
  const ranked = countBy(idx, i => D.ap[i]).slice(0, st.topn);
  hbar("p_app", ranked.map(([a, n]) => ({key: a, n, label: short(P.apps[a], 22)})), "#3A7BBC",
    x => `${P.apps[x.key]}<br>${x.n} 件（${pct(x.n / idx.length)}）`, a => { st.app = st.app === P.apps[a] ? "" : P.apps[a]; sync(); render(); },
    "出願人の列がないか、該当する文献がありません");
  const top = ranked.slice(0, 10).map(([a]) => a);
  heat("p_appyear", top.map(a => short(P.apps[a], 18)), yearMatrix(idx, top, i => D.ap[i]), "出願人または日付の列がありません");
}

// IPC の記号に説明を付ける（例: H04M：電話通信）。n 文字を超える説明は「…」で切る
function ipcText(c) { return (P.ipcTitles || {})[c] || ""; }
function ipcLabel(c, n) { const t = ipcText(c); return t ? `${c}：${short(t, n)}` : c; }
function ipcHover(c) { const t = ipcText(c); return t ? `${c}：${t.replace(/(.{40})/g, "$1<br>")}` : c; }

function renderIpc(idx) {
  if (!HAS_IPC) { for (const id of ["p_ipc", "p_ipcyear", "p_appipc", "p_section"])
    empty(id, "分類（IPC / FI）の列がないため出せません。CSV に IPC か FI の列を入れてください"); return; }
  const L = st.level;
  const ranked = countBy(idx, i => docCodes(i, L)).slice(0, st.topn);
  hbar("p_ipc", ranked.map(([c, n]) => ({key: c, n, label: ipcLabel(c, 18)})), "#0d9488",
    x => `${ipcHover(x.key)}<br>${x.n} 件（${pct(x.n / idx.length)}）`,
    c => { const pre = L === "maingroup" ? c.replace("/00", "/") : c; st.ipc = st.ipc === pre ? "" : pre; sync(); render(); });
  const top = ranked.slice(0, 12).map(([c]) => c);
  heat("p_ipcyear", top.map(c => ipcLabel(c, 12)), yearMatrix(idx, top, i => docCodes(i, L)), "該当する文献がありません");
  const apps = countBy(idx, i => D.ap[i]).slice(0, 10).map(([a]) => a);
  const codes = ranked.slice(0, 10).map(([c]) => c);
  const z = apps.map(() => codes.map(() => 0)), cpos = new Map(codes.map((c, k) => [c, k])), apos = new Map(apps.map((a, k) => [a, k]));
  for (const i of idx) { const cs = docCodes(i, L);
    for (const a of D.ap[i]) { const r = apos.get(a); if (r === undefined) continue;
      for (const c of cs) { const k = cpos.get(c); if (k !== undefined) z[r][k]++; } } }
  heat("p_appipc", apps.map(a => short(P.apps[a], 18)), z, "該当する文献がありません",
    {x: codes, hover: "%{y}<br>%{x}：%{customdata}<br>%{z} 件", customdata: apps.map(() => codes.map(c => short(ipcText(c), 30)))});
  const sec = countBy(idx, i => docCodes(i, "section")).sort((a, b) => a[0].localeCompare(b[0]));
  if (!sec.length) return empty("p_section", "該当する文献がありません");
  // 小さいセクション（3% 未満）は図の上に名前を出さず、凡例で示す（名前が重なるため）
  const secTotal = sec.reduce((t, [, n]) => t + n, 0);
  const COLORS = {A: "#db2777", B: "#d97706", C: "#65a30d", D: "#a16207", E: "#7c3aed", F: "#0891b2", G: "#0d9488", H: "#2563eb"};
  plot("p_section", [{type: "pie", hole: 0.5, labels: sec.map(([s]) => `${s} ${P.sections[s] || ""}`), values: sec.map(([, n]) => n),
    text: sec.map(([s, n]) => n / secTotal >= 0.03 ? `${s} ${P.sections[s] || ""}<br>${pct(n / secTotal)}` : ""),
    sort: false, direction: "clockwise", textinfo: "text", textposition: "outside", automargin: true,
    marker: {colors: sec.map(([s]) => COLORS[s] || "#94a3b8"), line: {color: "#fff", width: 1}},
    hovertemplate: "%{label}<br>%{value} 件（%{percent}）<extra></extra>"}],
    {margin: {l: 20, r: 20, t: 20, b: 10}, showlegend: true,
     legend: {orientation: "h", x: 0.5, xanchor: "center", y: -0.02, yanchor: "top", font: {size: 10.5}}});
}

function renderCo(idx) {
  const m = new Map();
  for (const i of idx) { const a = [...new Set(D.ap[i])].sort((x, y) => x - y);
    for (let p = 0; p < a.length; p++) for (let q = p + 1; q < a.length; q++) { const k = a[p] + "|" + a[q]; m.set(k, (m.get(k) || 0) + 1); } }
  const items = [...m.entries()].sort((a, b) => b[1] - a[1]).slice(0, st.topn).map(([k, n]) => {
    const [a, b] = k.split("|").map(Number); return {key: k, n, a, b, label: `${short(P.apps[a], 12)} × ${short(P.apps[b], 12)}`}; });
  hbar("p_co", items, "#7c3aed", x => `${P.apps[x.a]}<br>× ${P.apps[x.b]}<br>${x.n} 件`, null, "共同出願がありません");
}

function renderStatus(idx) {
  if (!HAS_ST) return empty("p_status", "法的状態の列がないため出せません");
  const items = countBy(idx, i => D.st[i] >= 0 ? [D.st[i]] : []);
  hbar("p_status", items.map(([s, n]) => ({key: s, n, label: P.statuses[s]})), "#64748b",
    x => `${P.statuses[x.key]}<br>${x.n} 件（${pct(x.n / idx.length)}）`, null, "法的状態の値がありません");
}

function renderClusters(idx) {
  $("card_cl").style.display = HAS_CL ? "" : "none";
  if (!HAS_CL) return;
  const ids = P.clusters.filter(c => c.id >= 0).map(c => c.id);
  const z = yearMatrix(idx, ids, i => [D.cl[i]]);
  const tot = z.map(r => r.reduce((s, v) => s + v, 0));
  const rec = z.map(r => YEARS.reduce((s, y, k) => s + (inRecent(y) ? r[k] : 0), 0));
  const order = ids.map((_, k) => k).filter(k => tot[k] > 0).sort((a, b) => (rec[b] / tot[b]) - (rec[a] / tot[a]));
  if (!order.length) return empty("p_clyear", "該当する文献がありません");
  const rows = order.map(k => `${ids[k] + 1}. ${short(CLS[ids[k]].name, 20)}（${pct(rec[k] / tot[k])}）`);
  $("p_clyear").style.height = Math.max(300, rows.length * 20 + 60) + "px";
  heat("p_clyear", rows, order.map(k => z[k]), "該当する文献がありません");
}

function renderAppTable(idx) {
  const rows = new Map();
  for (const i of idx) for (const [k, a] of D.ap[i].entries()) {
    const r = rows.get(a) || {a, n: 0, first: 0, joint: 0, r: 0, p: 0, ipc: new Map()};
    r.n++; if (k === 0) r.first++; if (D.ap[i].length >= 2) r.joint++;
    if (inRecent(D.yr[i])) r.r++; else if (inPrev(D.yr[i])) r.p++;
    for (const c of docCodes(i, "subclass")) r.ipc.set(c, (r.ipc.get(c) || 0) + 1);
    rows.set(a, r);
  }
  const arr = [...rows.values()].map(r => Object.assign(r, {name: P.apps[r.a], share: r.n / idx.length, g: r.p ? r.r / r.p : null,
    fy: FIRST[r.a], isNew: FIRST[r.a] !== null && FIRST[r.a] > YMAX - RY,
    topIpc: [...r.ipc.entries()].sort((x, y) => y[1] - x[1]).slice(0, 3).map(([c, n]) => `${c}(${n})`).join("、")}));
  const key = st.sortKey, dir = st.sortDir;
  arr.sort((x, y) => { const a = x[key], b = y[key];
    if (a === null || a === undefined) return 1; if (b === null || b === undefined) return -1;
    return (typeof a === "string" ? a.localeCompare(b) : a - b) * dir; });
  const mx = Math.max(1, ...arr.map(r => r.n));
  const cols = [["name", "出願人", ""], ["n", "件数", "num"], ["share", "構成比", "num"], ["first", "筆頭", "num"], ["joint", "共同", "num"],
    ["fy", "初出年", "num"], ["r", `直近${RY}年`, "num"], ["p", `その前${RY}年`, "num"], ["g", "伸び", "num"], ["topIpc", "主な IPC", ""]];
  const head = cols.map(([k, t, c]) => `<th class="${c}" data-k="${k}">${t}${st.sortKey === k ? (dir < 0 ? " ▼" : " ▲") : ""}</th>`).join("");
  const body = arr.slice(0, 300).map(r => `<tr class="click" data-a="${r.a}"><td>${esc(r.name)}${r.isNew ? ' <span class="chip" style="cursor:default">新規</span>' : ""}</td>
    <td class="num"><span class="bar" style="width:${r.n / mx * 60}px"></span>${r.n}</td><td class="num">${pct(r.share)}</td><td class="num">${r.first}</td>
    <td class="num">${r.joint}</td><td class="num">${r.fy ?? "—"}</td><td class="num">${r.r}</td><td class="num">${r.p}</td><td class="num">${growthHtml(r.g)}</td>
    <td>${esc(r.topIpc || "—")}</td></tr>`).join("");
  $("t_app").innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body || '<tr><td colspan="10">該当なし</td></tr>'}</tbody></table>` +
    (arr.length > 300 ? `<div class="desc">ほか ${arr.length - 300} 者</div>` : "");
  for (const th of $("t_app").querySelectorAll("th")) th.onclick = () => {
    const k = th.dataset.k; st.sortDir = st.sortKey === k ? -st.sortDir : (k === "name" || k === "topIpc" ? 1 : -1); st.sortKey = k; renderAppTable(filtered()); };
  for (const tr of $("t_app").querySelectorAll("tr.click")) tr.onclick = () => { const a = P.apps[+tr.dataset.a]; st.app = st.app === a ? "" : a; sync(); render(); };
}

function renderDocTable(idx) {
  const arr = idx.slice().sort((a, b) => (D.yr[b] ?? -1) - (D.yr[a] ?? -1)).slice(0, 200);
  const body = arr.map(i => `<tr><td>${esc(D.id[i])}</td><td class="num">${D.yr[i] ?? "—"}</td><td>${esc(D.t[i])}</td>
    <td>${esc(D.ap[i].map(a => P.apps[a]).join("、"))}</td><td title="${esc(D.ipc[i].slice(0, 5).map(k => ipcLabel(P.codes[k], 40)).join("\n"))}">${esc(D.ipc[i].slice(0, 3).map(k => P.codes[k]).join("、"))}</td>
    ${HAS_ST ? `<td>${esc(D.st[i] >= 0 ? P.statuses[D.st[i]] : "")}</td>` : ""}
    ${HAS_CL ? `<td>${D.cl[i] >= 0 ? (D.cl[i] + 1) + ". " + esc(short(CLS[D.cl[i]].name, 16)) : "未分類"}</td>` : ""}</tr>`).join("");
  $("t_doc").innerHTML = `<table><thead><tr><th>番号</th><th class="num">出願年</th><th>名称</th><th>出願人</th><th>IPC</th>
    ${HAS_ST ? "<th>法的状態</th>" : ""}${HAS_CL ? "<th>クラスタ</th>" : ""}</tr></thead><tbody>${body || '<tr><td colspan="7">該当なし</td></tr>'}</tbody></table>`;
}

// 今の絞り込みを、アプリの共通の絞り込みの形で返す（出願年は全期間なら空）
function filterState() {
  return {y0: YMIN !== null && st.y0 !== YMIN ? String(st.y0) : "", y1: YMIN !== null && st.y1 !== YMAX ? String(st.y1) : "",
          app: st.app, ipc: st.ipc, q: st.q.join(" ")};
}
function render() {
  KSS.post(filterState());
  const idx = filtered();
  renderChips(); renderKpis(idx); renderYear(idx); renderApps(idx); renderIpc(idx); renderCo(idx);
  renderStatus(idx); renderClusters(idx); renderAppTable(idx); renderDocTable(idx);
}

function exportCsv() {
  const cond = [...document.querySelectorAll("#chips .chip")].map(el => el.textContent.replace(/ ✕$/, "")).join("・");
  const rows = [...KSS.condRows(P.title, "出願動向（統計ダッシュボード）", cond), ["番号", "出願年", "名称", "出願人", "IPC", "法的状態", "クラスタ"]];
  for (const i of filtered()) rows.push([D.id[i], D.yr[i] ?? "", D.t[i], D.ap[i].map(a => P.apps[a]).join(";"),
    D.ipc[i].map(k => P.codes[k]).join(";"), D.st[i] >= 0 ? P.statuses[D.st[i]] : "", HAS_CL && D.cl[i] >= 0 ? CLS[D.cl[i]].name : ""]);
  const csv = "﻿" + rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"})); a.download = "dashboard_selection.csv"; a.click();
}

// ---------- 操作 ----------
const onYear = () => { let a = +$("y0").value, b = +$("y1").value; if (a > b) [a, b] = [b, a]; st.y0 = a; st.y1 = b; sync(); render(); };
$("y0").onchange = $("y1").onchange = onYear;
let t0; $("app").oninput = e => { clearTimeout(t0); t0 = setTimeout(() => { st.app = e.target.value.trim(); render(); }, 250); };
let t1; $("ipcq").oninput = e => { clearTimeout(t1); t1 = setTimeout(() => { st.ipc = e.target.value.trim(); render(); }, 250); };
let t2; $("q").oninput = e => { clearTimeout(t2); t2 = setTimeout(() => { st.q = KSS.norm(e.target.value).split(/\s+/).filter(Boolean); render(); }, 250); };
$("level").onchange = e => { st.level = e.target.value; render(); };
$("topn").onchange = e => { st.topn = +e.target.value; render(); };
$("reset").onclick = () => { Object.assign(st, DEFAULTS, {q: []}); sync(); render(); };
$("dl").onclick = exportCsv;
if (YMIN === null) { $("y0").disabled = $("y1").disabled = true; }
sync(); render();
</script>
</body>
</html>
"""
