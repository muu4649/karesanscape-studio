"""俯瞰マップの単一 HTML を書き出す（plotly.js を同梱し、オフラインで開ける）。"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .theme import apply_theme
from .labeling import NOISE
from .pipeline import MapResult

# 白地と淡い青灰の地形の上で見分けやすい、彩度の高い色（クラスタ用。足りなければくり返す）
PALETTE = [
    "#2563eb", "#dc2626", "#059669", "#d97706", "#7c3aed", "#db2777", "#0891b2", "#65a30d",
    "#ea580c", "#4f46e5", "#be123c", "#0d9488", "#a16207", "#9333ea", "#0284c7", "#c2410c",
    "#15803d", "#b45309", "#6d28d9", "#e11d48",
]
NOISE_COLOR = "#a3acb9"
APPLICANT_TOP = 8


def _none_if_nan(v):
    if v is None:
        return None
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def build_payload(result: MapResult, title: str, source_note: str = "",
                  links: Optional[List[Dict[str, str]]] = None) -> Dict[str, Any]:
    """HTML に埋め込むデータ（列ごとの配列）を作る。"""
    d = result.docs
    years = d["year"].dropna()
    apps = Counter(a for a in d["applicant_first"] if a)
    top_apps = [a for a, _ in apps.most_common(APPLICANT_TOP)]

    clusters: List[Dict[str, Any]] = []
    for _, row in result.clusters.iterrows():
        lab = int(row["cluster"])
        sub = d[d["cluster"] == lab]
        by_year = sub["year"].dropna().astype(int).value_counts().sort_index()
        clusters.append({
            "id": lab,
            "name": row["name"],
            "n": int(row["n"]),
            "color": NOISE_COLOR if lab == NOISE else PALETTE[lab % len(PALETTE)],
            "terms": row["terms"],
            "apps": row["top_applicants"],
            "cx": float(row["cx"]),
            "cy": float(row["cy"]),
            "ly": float(sub["y"].quantile(0.85)) if len(sub) else float(row["cy"]),
            "recentShare": _none_if_nan(row["recent_share"]),
            "growth": _none_if_nan(row["growth"]),
            "recentN": _none_if_nan(row["recent_n"]),
            "prevN": _none_if_nan(row["prev_n"]),
            "reps": row["representatives"],
            "years": {str(k): int(v) for k, v in by_year.items()},
        })

    def trunc(s: str, n: int) -> str:
        s = s or ""
        return s if len(s) <= n else s[:n] + "…"

    return {
        "title": title,
        "sourceNote": source_note,
        "links": links or [],
        "n": int(len(d)),
        "recentYears": result.config.recent_years,
        "years": {"min": int(years.min()) if len(years) else None,
                  "max": int(years.max()) if len(years) else None},
        "applicants": [{"name": a, "n": apps[a], "color": PALETTE[i % len(PALETTE)]}
                       for i, a in enumerate(top_apps)],
        "clusters": clusters,
        "docs": {
            "x": [round(float(v), 3) for v in d["x"]],
            "y": [round(float(v), 3) for v in d["y"]],
            "c": [int(v) for v in d["cluster"]],
            "yr": [int(v) if not pd.isna(v) else None for v in d["year"]],
            "id": d["id"].tolist(),
            "t": [trunc(s, 120) for s in d["title"]],
            "ab": [trunc(s, 400) for s in d["abstract"]],
            "ap": d["applicant_first"].tolist(),
            "ipc": [trunc(s, 40) for s in d["ipc"]],
        },
    }


def write_html(result: MapResult, path: Path, title: str = "特許俯瞰マップ", source_note: str = "",
               links: Optional[List[Dict[str, str]]] = None) -> Path:
    """単一 HTML を書き出す。"""
    from plotly.offline import get_plotlyjs

    payload = build_payload(result, title, source_note, links)
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = (
        apply_theme(HTML_TEMPLATE).replace("__TITLE__", _escape(title))
        .replace("__PLOTLYJS__", get_plotlyjs())
        .replace("__PAYLOAD__", data)
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def _escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#f4f6f9;--panel:#ffffff;--line:#e3e8ef;--text:#1f2937;--muted:#6b7280;--accent:#2563eb;--soft:#eef2f7;--up:#15803d;--down:#b91c1c}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;font-family:"Hiragino Sans","Noto Sans JP","Yu Gothic UI",Meiryo,sans-serif;background:var(--bg);color:var(--text);display:flex;flex-direction:column;overflow:hidden}
header{padding:10px 16px 10px;background:var(--panel);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:20px;flex-wrap:wrap}
.ttl h1{font-size:17px;margin:0;font-weight:700}
.ttl .src{color:var(--muted);font-size:11px;margin-top:2px}
.kpis{display:flex;gap:8px;flex-wrap:wrap}
.links{margin-left:auto;display:flex;gap:8px}
.links a{font-size:12px;color:var(--accent);text-decoration:none;border:1px solid #bfdbfe;border-radius:6px;padding:5px 10px;background:#eff6ff}
.links a:hover{background:#dbeafe}
.kpi{border:1px solid var(--line);border-radius:8px;padding:5px 12px;min-width:92px;background:#fbfcfe}
.kpi .k{color:var(--muted);font-size:10.5px}
.kpi .v{font-size:17px;font-weight:700;font-variant-numeric:tabular-nums}
.kpi .v small{font-size:11px;font-weight:400;color:var(--muted);margin-left:2px}
main{flex:1;display:flex;min-height:0}
#plot{flex:1;min-width:0;background:#fff}
aside{width:390px;border-left:1px solid var(--line);background:var(--panel);display:flex;flex-direction:column;min-height:0}
.ctrl{padding:10px 14px 8px;border-bottom:1px solid var(--line);display:grid;gap:8px;font-size:12px}
.sec{color:var(--text);font-size:11px;font-weight:700;letter-spacing:.04em;display:flex;align-items:center;gap:8px}
.sec::after{content:"";flex:1;height:1px;background:var(--line)}
.lb{color:var(--muted);font-size:11px;margin-bottom:2px}
.row{display:flex;gap:10px;align-items:center}
.row>*{flex:1}
input[type=text],select{background:#fff;color:var(--text);border:1px solid #cfd7e3;border-radius:6px;padding:6px 8px;font-size:12px;width:100%}
input[type=text]:focus,select:focus{outline:2px solid #bfdbfe;border-color:var(--accent)}
input[type=range]{width:100%;accent-color:var(--accent)}
label.ck{display:flex;gap:4px;align-items:center;flex:none;cursor:pointer;color:var(--text)}
.btns{display:flex;gap:6px;flex:none}
button{background:#fff;color:var(--text);border:1px solid #cfd7e3;border-radius:6px;padding:5px 10px;font-size:12px;cursor:pointer}
button:hover{border-color:var(--accent);color:var(--accent)}
.hit{color:var(--muted);font-size:11px}
.tabs{display:flex;border-bottom:1px solid var(--line);padding:0 8px}
.tabs button{flex:1;border:0;border-radius:0;background:transparent;color:var(--muted);padding:8px 4px}
.tabs button.on{color:var(--accent);box-shadow:inset 0 -2px 0 var(--accent);font-weight:700}
#clist{flex:1;overflow:auto;min-height:0}
.ci{padding:7px 14px;border-bottom:1px solid var(--line);cursor:pointer;font-size:12px}
.ci:hover{background:#f8fafc}
.ci.on{background:#eff6ff;box-shadow:inset 3px 0 0 var(--accent)}
.ci .nm{display:flex;gap:7px;align-items:center;font-weight:700}
.ci .nm .t{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.num{display:inline-flex;align-items:center;justify-content:center;min-width:20px;height:18px;border-radius:4px;color:#fff;font-size:10.5px;font-weight:700;padding:0 4px;flex:none}
.cnt{display:flex;align-items:center;gap:6px;margin:4px 0 2px 27px}
.cnt .bar{flex:1;height:6px;background:var(--soft);border-radius:3px;overflow:hidden}
.cnt .bar span{display:block;height:100%;border-radius:3px}
.cnt .n{color:var(--text);font-variant-numeric:tabular-nums;min-width:58px;text-align:right;white-space:nowrap}
.ci .sub{color:var(--muted);font-size:11px;margin-left:27px}
.up{color:var(--up);font-weight:700}.down{color:var(--down);font-weight:700}
#detail{border-top:1px solid var(--line);padding:10px 14px;font-size:12px;max-height:48%;overflow:auto;line-height:1.55;background:#fbfcfe}
#detail h3{font-size:14px;margin:0 0 6px;display:flex;gap:7px;align-items:center}
.dk{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-bottom:8px}
.dk div{background:#fff;border:1px solid var(--line);border-radius:6px;padding:4px 6px}
.dk .k{color:var(--muted);font-size:10px}
.dk .v{font-weight:700;font-size:14px;font-variant-numeric:tabular-nums}
.bars{display:flex;align-items:flex-end;gap:2px;height:52px;margin:4px 0 2px;border-bottom:1px solid #cbd5e1}
.bars div{flex:1;background:var(--accent);min-height:1px;border-radius:1px 1px 0 0}
.bars div.inc{background:repeating-linear-gradient(45deg,#93c5fd,#93c5fd 2px,#dbeafe 2px,#dbeafe 4px)}
.ax{display:flex;justify-content:space-between;color:var(--muted);font-size:10px}
.lbl{color:var(--muted);font-size:11px;margin-top:8px;margin-bottom:2px}
.chips{display:flex;flex-wrap:wrap;gap:4px}
.chips span{background:var(--soft);border-radius:10px;padding:1px 8px;font-size:11px}
#detail ul{margin:0;padding-left:18px}
.note{color:var(--muted);font-size:11px}
.foot{border-top:1px solid var(--line);padding:6px 14px;font-size:10.5px;color:var(--muted);line-height:1.5;background:#fff}
.foot b{color:#92400e;font-weight:700}
</style>
</head>
<body>
<header>
  <div class="ttl"><h1 id="ttl"></h1><div class="src" id="src"></div></div>
  <nav class="links" id="links"></nav>
  <div class="kpis" id="kpis"></div>
</header>
<main>
  <div id="plot"></div>
  <aside>
    <div class="ctrl">
      <div class="sec">絞り込み</div>
      <div><div class="lb">出願年 <span id="yrtxt"></span></div>
        <div class="row"><input type="range" id="y0" aria-label="開始年"><input type="range" id="y1" aria-label="終了年"></div></div>
      <div><div class="lb">キーワード（空白区切りで AND。名称・要約・番号から探す）</div>
        <input type="text" id="q" placeholder="例: 基地局 ビーム"></div>
      <div class="hit" id="hit"></div>
      <div class="sec">表示</div>
      <div class="row">
        <div><div class="lb">色分け</div>
          <select id="colorBy"><option value="cluster">クラスタ</option><option value="applicant">出願人（上位）</option><option value="year">出願年</option></select></div>
        <div><div class="lb">地形のなめらかさ</div><input type="range" id="bw" min="0.3" max="3" step="0.1" value="1"></div>
      </div>
      <div class="row">
        <label class="ck"><input type="checkbox" id="showLabels" checked>クラスタ名</label>
        <label class="ck"><input type="checkbox" id="showDensity" checked>地形</label>
        <label class="ck"><input type="checkbox" id="showNoise" checked>未分類</label>
        <span style="flex:1"></span>
        <div class="btns"><button id="reset" title="絞り込み・表示・選択を初期状態に戻す">リセット</button>
          <button id="dl" title="いま表示している文献をCSVで保存">CSV</button></div>
      </div>
    </div>
    <div class="tabs"><button class="on" data-sort="n">件数順</button><button data-sort="growth">伸び順</button><button data-sort="recent">直近比率順</button></div>
    <div id="clist"></div>
    <div id="detail"><span class="note">地図の点をクリックすると文献、クラスタ名か一覧をクリックするとクラスタの詳細を表示します。</span></div>
    <div class="foot" id="foot"></div>
  </aside>
</main>
<script>__PLOTLYJS__</script>
<script>
const P = __PAYLOAD__;
const D = P.docs, N = D.x.length;
const CL = {}; P.clusters.forEach(c => CL[c.id] = c);
const APPC = {}; P.applicants.forEach(a => APPC[a.name] = a.color);
const SEARCH = D.t.map((t, i) => KSS.norm(t + " " + D.ab[i] + " " + D.id[i]));  // 名称＋要約（先頭 400 字）＋番号
const NOISE_C = CL[-1]?.color || "#a3acb9";
const DEFAULTS = {y0: P.years.min, y1: P.years.max, colorBy: "cluster", q: [], sel: null,
                  labels: true, density: true, noise: true, bw: 1, sort: "n"};
const st = Object.assign({}, DEFAULTS);
// アプリから渡された共通の絞り込み（このページで効くのは出願年とキーワード）
if (P.years.min !== null) {
  const c = v => Math.min(P.years.max, Math.max(P.years.min, +v));
  if (KSS.params.get("y0")) st.y0 = c(KSS.params.get("y0")); if (KSS.params.get("y1")) st.y1 = c(KSS.params.get("y1"));
  if (st.y0 > st.y1) [st.y0, st.y1] = [st.y1, st.y0];
}
if (KSS.params.get("q")) st.q = KSS.norm(KSS.params.get("q")).split(/\s+/).filter(Boolean);

const $ = id => document.getElementById(id);
const nClusters = P.clusters.filter(c => c.id >= 0).length;
const nNoise = CL[-1] ? CL[-1].n : 0;
$("ttl").textContent = P.title;
$("src").textContent = P.sourceNote || "";
$("links").innerHTML = (P.links || []).map(l => `<a href="${esc(l.href)}">${esc(l.label)}</a>`).join("");

// 年のスライダー
if (P.years.min !== null) {
  for (const id of ["y0", "y1"]) { $(id).min = P.years.min; $(id).max = P.years.max; $(id).step = 1; }
} else { $("y0").disabled = $("y1").disabled = true; }

function esc(s) { return String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function wrap(s, n) { const out = []; for (let i = 0; i < s.length; i += n) out.push(s.slice(i, i + n)); return out.join("<br>"); }
function fullYears() { return P.years.min === null || (st.y0 === P.years.min && st.y1 === P.years.max); }
function no(c) { return c.id < 0 ? "−" : String(c.id + 1); }  // 地図と一覧で共通の識別番号（1 から）
function badge(c) { return `<span class="num" style="background:${c.color}">${no(c)}</span>`; }
// 地図に出す短いラベル: 上位 2 語、長ければ 1 語、さらに長ければ切る
function shortName(c) {
  const t = c.name.split("・");
  let s = t.slice(0, 2).join("・");
  if (s.length > 12) s = t[0];
  return s.length > 12 ? s.slice(0, 11) + "…" : s;
}

function visible(i) {
  if (!st.noise && D.c[i] < 0) return false;
  const y = D.yr[i];
  if (y === null) return fullYears();
  return y >= st.y0 && y <= st.y1;
}
function matches(i) { return st.q.length === 0 || st.q.every(w => SEARCH[i].includes(w)); }

// 密度（ガウス核、分離可能な形で計算）: 年・キーワード・選択で絞ると、その文献だけで描き直す
function density(idx) {
  const G = 120, lo = -10, hi = 110, step = (hi - lo) / (G - 1);
  const grid = Array.from({length: G}, (_, i) => lo + i * step);
  const z = Array.from({length: G}, () => new Float64Array(G));
  const n = idx.length;
  if (n === 0) return {grid, z: z.map(r => Array.from(r))};
  let hx, hy;
  if (n < 5) { hx = hy = 4 * st.bw; }  // 少数件はばらつきが測れないので幅を固定する
  else {
    let mx = 0, my = 0; for (const i of idx) { mx += D.x[i]; my += D.y[i]; } mx /= n; my /= n;
    let vx = 0, vy = 0; for (const i of idx) { vx += (D.x[i] - mx) ** 2; vy += (D.y[i] - my) ** 2; }
    const f = Math.pow(n, -1 / 6) * 0.35 * st.bw;
    hx = Math.max(Math.sqrt(vx / n) * f, 1.0); hy = Math.max(Math.sqrt(vy / n) * f, 1.0);
  }
  const kx = new Float64Array(G), ky = new Float64Array(G);
  for (const i of idx) {
    const x = D.x[i], y = D.y[i];
    for (let g = 0; g < G; g++) { const dx = (grid[g] - x) / hx, dy = (grid[g] - y) / hy;
      kx[g] = dx * dx < 16 ? Math.exp(-0.5 * dx * dx) : 0; ky[g] = dy * dy < 16 ? Math.exp(-0.5 * dy * dy) : 0; }
    for (let r = 0; r < G; r++) { const a = ky[r]; if (a === 0) continue; const row = z[r];
      for (let c = 0; c < G; c++) if (kx[c] !== 0) row[c] += a * kx[c]; }
  }
  let zmax = 0; for (const row of z) for (const v of row) if (v > zmax) zmax = v;
  return {grid, z: z.map(r => Array.from(r, v => zmax ? Math.sqrt(v / zmax) : 0))};
}

// 地形は淡い青灰、点は彩度の高い色（地形と点の色を分ける）
const TERRAIN = [[0, "#ffffff"], [0.12, "#f3f6fa"], [0.3, "#e4eaf2"], [0.5, "#d2dce8"],
                 [0.7, "#bccbdb"], [0.86, "#a5b8cd"], [1, "#8ea5be"]];
function yearColorScale() { return [[0, "#c4b5fd"], [0.5, "#7c3aed"], [1, "#dc2626"]]; }

function renderKpis(idx) {
  const yr = P.years.min !== null ? `${st.y0}–${st.y1}` : "—";
  const k = [["文献数", P.n.toLocaleString(), "件"], ["表示中", idx.length.toLocaleString(), "件"],
             ["クラスタ", nClusters, "個"], ["未分類率", P.n ? Math.round(nNoise / P.n * 100) : 0, "%"],
             ["出願年", yr, ""]];
  $("kpis").innerHTML = k.map(([a, b, u]) => `<div class="kpi"><div class="k">${a}</div><div class="v">${b}<small>${u}</small></div></div>`).join("");
}

function render(keepView) {
  KSS.post({y0: P.years.min !== null && st.y0 !== P.years.min ? String(st.y0) : "", y1: P.years.min !== null && st.y1 !== P.years.max ? String(st.y1) : "", q: st.q.join(" ")});
  const idx = []; for (let i = 0; i < N; i++) if (visible(i)) idx.push(i);
  const hitIdx = idx.filter(matches);
  const qOn = st.q.length > 0, selOn = st.sel !== null;
  const traces = [];

  if (st.density) {
    // キーワードがあれば一致した文献だけ（少数でも全体には戻さない）、選択中ならそのクラスタだけ
    const base = qOn ? hitIdx : (selOn ? idx.filter(i => D.c[i] === st.sel) : idx);
    const den = density(base);
    traces.push({type: "contour", x: den.grid, y: den.grid, z: den.z, showscale: false, hoverinfo: "skip",
      ncontours: 12, contours: {coloring: "heatmap", showlines: true},
      line: {width: 0.6, color: "rgba(100,116,139,0.35)"}, colorscale: TERRAIN, zmin: 0, zmax: 1});
  }

  const color = [], size = [], text = [], cd = [], xs = [], ys = [], op = [];
  for (const i of idx) {
    const c = D.c[i];
    let col;
    if (st.colorBy === "cluster") col = c < 0 ? NOISE_C : CL[c].color;
    else if (st.colorBy === "applicant") col = APPC[D.ap[i]] || NOISE_C;
    else col = D.yr[i];
    const hit = qOn && matches(i), inSel = selOn && c === st.sel;
    const dim = (qOn && !hit) || (selOn && !inSel);
    xs.push(D.x[i]); ys.push(D.y[i]); color.push(col); cd.push(i);
    size.push(hit || inSel ? 9 : (N > 5000 ? 4 : 6));
    op.push(dim ? 0.15 : 0.92);
    text.push(`<b>${esc(D.id[i])}</b>　${D.yr[i] ?? ""}<br>${wrap(esc(D.t[i]), 32)}<br>${esc(D.ap[i])}<br>` +
              `<span style="color:#6b7280">${c < 0 ? "未分類" : (c + 1) + ". " + esc(CL[c].name)}</span>`);
  }
  const marker = {size, opacity: op, line: {width: 0.7, color: "#ffffff"}};
  if (st.colorBy === "year") Object.assign(marker, {color, colorscale: yearColorScale(), cmin: P.years.min, cmax: P.years.max,
    showscale: true, colorbar: {thickness: 10, len: 0.45, x: 0.995, xanchor: "right", title: {text: "出願年", font: {size: 10}},
    tickfont: {color: "#6b7280", size: 10}}});
  else marker.color = color;
  traces.push({type: "scattergl", mode: "markers", x: xs, y: ys, customdata: cd, text, hovertemplate: "%{text}<extra></extra>",
    marker, hoverlabel: {bgcolor: "#ffffff", bordercolor: "#cbd5e1", font: {color: "#1f2937", size: 12}}});

  const ann = [];
  if (st.labels) {
    const cnt = {}; for (const i of idx) cnt[D.c[i]] = (cnt[D.c[i]] || 0) + 1;
    // ラベルは島の上側に置き、引き出し線で島の中心につなぐ。件数の多い順に場所を取り、重なれば上下にずらす
    const placed = [];
    const order = P.clusters.filter(c => c.id >= 0 && cnt[c.id]).sort((a, b) => b.n - a.n);
    const el = $("plot"), span = 124;  // 画面 1px あたりのデータ単位（縦横比が等倍なので狭い方の辺で決まる）
    const upp = Math.max(span / Math.max(el.clientWidth, 1), span / Math.max(el.clientHeight, 1));
    for (const c of order) {
      const label = `${no(c)}  ${shortName(c)}`;
      const fs = Math.min(14, 10.5 + Math.sqrt(c.n) / 5);
      const w = (label.length * fs * 0.92 + 16) * upp, h = (fs + 12) * upp;
      const x = Math.min(Math.max(c.cx, -12 + w / 2), 112 - w / 2);
      let y = Math.min(c.ly + h * 0.9, 112 - h / 2);
      for (let k = 0; k < 12; k++) {
        const hit = placed.find(p => Math.abs(p.x - x) < (p.w + w) / 2 && Math.abs(p.y - y) < h);
        if (!hit) break;
        y = hit.y + (y >= hit.y ? h : -h);
      }
      placed.push({x, y, w});
      const on = st.sel === c.id;
      ann.push({x: c.cx, y: c.cy, ax: x, ay: y, axref: "x", ayref: "y", showarrow: true, arrowhead: 0,
        arrowwidth: 1, arrowcolor: c.color, standoff: 3,
        text: `<b>${no(c)}</b>  ${esc(shortName(c))}`, hovertext: esc(c.name),
        font: {size: fs, color: on ? "#ffffff" : "#1f2937"},
        bgcolor: on ? c.color : "rgba(255,255,255,0.9)", bordercolor: c.color, borderwidth: 1.2, borderpad: 3,
        opacity: selOn && !on ? 0.4 : 1, captureevents: true, cid: c.id});
    }
  }

  const ax = {visible: false, range: [-12, 112], fixedrange: false};
  const layout = {paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff", margin: {l: 6, r: 6, t: 6, b: 6},
    xaxis: Object.assign({}, ax), yaxis: Object.assign({scaleanchor: "x"}, ax), annotations: ann,
    dragmode: "pan", hovermode: "closest", showlegend: false};
  if (keepView) { const el = $("plot");
    if (el.layout) { layout.xaxis.range = el.layout.xaxis.range; layout.yaxis.range = el.layout.yaxis.range; } }
  Plotly.react("plot", traces, layout, {responsive: true, scrollZoom: true, displaylogo: false,
    modeBarButtonsToRemove: ["select2d", "lasso2d", "autoScale2d"]});

  $("yrtxt").textContent = P.years.min !== null ? `${st.y0}〜${st.y1}` : "（日付の列なし）";
  $("hit").textContent = qOn ? `「${st.q.join(" ")}」に一致: ${hitIdx.length.toLocaleString()} 件（表示中 ${idx.length.toLocaleString()} 件）`
                             : `表示中 ${idx.length.toLocaleString()} 件`;
  renderKpis(idx);
  renderList(idx, hitIdx);
}

function fmtPct(v) { return v === null || v === undefined ? "—" : Math.round(v * 100) + "%"; }
function fmtGrowth(g) { return g === null || g === undefined ? "—" : `<span class="${g >= 1 ? "up" : "down"}">×${g.toFixed(2)}</span>`; }

function renderList(idx, hitIdx) {
  const cnt = {}, hit = {};
  for (const i of idx) cnt[D.c[i]] = (cnt[D.c[i]] || 0) + 1;
  for (const i of hitIdx) hit[D.c[i]] = (hit[D.c[i]] || 0) + 1;
  const arr = P.clusters.slice();
  const key = {n: c => cnt[c.id] || 0, growth: c => c.growth ?? -1, recent: c => c.recentShare ?? -1}[st.sort];
  arr.sort((a, b) => (a.id < 0) - (b.id < 0) || key(b) - key(a));
  const mx = Math.max(1, ...arr.filter(c => c.id >= 0).map(c => cnt[c.id] || 0));
  $("clist").innerHTML = arr.map(c => {
    const n = cnt[c.id] || 0;
    const h = st.q.length ? `<span style="color:var(--accent)">一致 ${hit[c.id] || 0}</span>　` : "";
    return `<div class="ci${st.sel === c.id ? " on" : ""}" data-id="${c.id}" title="${esc(c.name)}">
      <div class="nm">${badge(c)}<span class="t">${esc(c.name)}</span></div>
      <div class="cnt"><div class="bar"><span style="width:${Math.min(100, n / mx * 100)}%;background:${c.color}"></span></div><span class="n">${n.toLocaleString()} 件</span></div>
      <div class="sub">${h}伸び ${fmtGrowth(c.growth)}　直近${P.recentYears}年 ${fmtPct(c.recentShare)}　${esc(c.terms.split("、").slice(0, 4).join("・"))}</div></div>`;
  }).join("");
  for (const el of document.querySelectorAll(".ci")) el.onclick = () => selectCluster(+el.dataset.id);
}

function selectCluster(id) {
  st.sel = st.sel === id ? null : id;
  render(true);
  if (st.sel === null) { $("detail").innerHTML = '<span class="note">クラスタの選択を解除しました。</span>'; return; }
  const c = CL[id];
  const ys = P.years.min === null ? [] : Array.from({length: P.years.max - P.years.min + 1}, (_, k) => P.years.min + k);
  const mx = Math.max(1, ...ys.map(y => c.years[y] || 0));
  const incomplete = y => y > P.years.max - 2;  // 公開まで約 1.5 年の遅れ
  const bars = ys.map(y => `<div class="${incomplete(y) ? "inc" : ""}" title="${y}: ${c.years[y] || 0} 件" style="height:${(c.years[y] || 0) / mx * 100}%;${incomplete(y) ? "" : "background:" + c.color}"></div>`).join("");
  const mid = ys.length ? ys[Math.floor(ys.length / 2)] : "";
  const terms = c.terms.split("、").filter(Boolean).map(t => `<span>${esc(t)}</span>`).join("");
  const reps = c.reps.split(" ／ ").filter(Boolean).map(r => `<li>${esc(r)}</li>`).join("");
  $("detail").innerHTML = `<h3>${badge(c)} ${esc(c.name)}</h3>
    <div class="dk"><div><div class="k">件数</div><div class="v">${c.n.toLocaleString()}</div></div>
      <div><div class="k">直近${P.recentYears}年</div><div class="v">${c.recentN ?? "—"}<small class="note"> ${fmtPct(c.recentShare)}</small></div></div>
      <div><div class="k">その前の${P.recentYears}年</div><div class="v">${c.prevN ?? "—"}</div></div>
      <div><div class="k">伸び</div><div class="v">${fmtGrowth(c.growth)}</div></div></div>
    ${ys.length ? `<div class="lbl">出願年ごとの件数（斜線は未公開分があり少なく見える直近 2 年）</div>
      <div class="bars">${bars}</div><div class="ax"><span>${ys[0]}</span><span>${mid}</span><span>${ys[ys.length - 1]}</span></div>` : ""}
    <div class="lbl">特徴語</div><div class="chips">${terms || "—"}</div>
    <div class="lbl">主な出願人</div><div>${esc(c.apps || "—")}</div>
    <div class="lbl">代表文献（クラスタの中心に近い順）</div><ul>${reps || "<li>—</li>"}</ul>`;
}

function showDoc(i) {
  const c = D.c[i];
  const cl = c < 0 ? CL[-1] : CL[c];
  $("detail").innerHTML = `<h3>${esc(D.t[i])}</h3>
    <div class="dk"><div><div class="k">番号</div><div class="v" style="font-size:12px">${esc(D.id[i])}</div></div>
      <div><div class="k">出願年</div><div class="v">${D.yr[i] ?? "—"}</div></div>
      <div style="grid-column:span 2"><div class="k">出願人</div><div class="v" style="font-size:12px">${esc(D.ap[i] || "—")}</div></div></div>
    <div><span class="note">クラスタ</span> ${cl ? badge(cl) + " " + esc(cl.name) : "未分類"}　<span class="note">分類</span> ${esc(D.ipc[i] || "—")}</div>
    <div class="lbl">要約</div><div>${esc(D.ab[i]) || "—"}</div>`;
}

function exportCsv() {
  const cond = [P.years.min !== null && !fullYears() ? `出願年 ${st.y0}〜${st.y1}` : "", st.q.length ? `キーワード: ${st.q.join(" ")}` : ""].filter(Boolean).join("・");
  const rows = [...KSS.condRows(P.title, "技術クラスタマップ", cond), ["番号", "名称", "出願人", "年", "クラスタ番号", "クラスタ", "x", "y"]];
  for (let i = 0; i < N; i++) if (visible(i) && matches(i))
    rows.push([D.id[i], D.t[i], D.ap[i], D.yr[i] ?? "", D.c[i] < 0 ? "" : D.c[i] + 1,
               D.c[i] < 0 ? "未分類" : CL[D.c[i]].name, D.x[i], D.y[i]]);
  const csv = "﻿" + rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], {type: "text/csv"}));
  a.download = "patent_map_selection.csv"; a.click();
}

function syncControls() {
  if (P.years.min !== null) { $("y0").value = st.y0; $("y1").value = st.y1; }
  $("colorBy").value = st.colorBy; $("bw").value = st.bw; $("q").value = st.q.join(" ");
  $("showLabels").checked = st.labels; $("showDensity").checked = st.density; $("showNoise").checked = st.noise;
  document.querySelectorAll(".tabs button").forEach(b => b.classList.toggle("on", b.dataset.sort === st.sort));
}

function resetAll() {
  Object.assign(st, DEFAULTS, {q: []});
  syncControls();
  render(false);
  $("detail").innerHTML = '<span class="note">初期状態に戻しました。</span>';
}

// 分析上の注意（常に表示）
$("foot").innerHTML = `<b>注意</b> 出願から公開まで約 1 年 6 か月かかるため、直近 2 年の件数は少なく出ます。` +
  `「伸び」は直近${P.recentYears}年 ÷ その前の${P.recentYears}年、「直近比率」は直近${P.recentYears}年の割合で、` +
  `どちらも<b>全期間のデータ</b>で計算しています（出願年の絞り込みには連動しません）。クラスタ名は語の統計から自動で付けたものです。`;

// 操作
$("y0").oninput = $("y1").oninput = () => {
  let a = +$("y0").value, b = +$("y1").value; if (a > b) [a, b] = [b, a];
  st.y0 = a; st.y1 = b; render(true); };
$("colorBy").onchange = e => { st.colorBy = e.target.value; render(true); };
$("bw").oninput = e => { st.bw = +e.target.value; render(true); };
let qTimer; $("q").oninput = e => { clearTimeout(qTimer); qTimer = setTimeout(() => {
  st.q = KSS.norm(e.target.value).split(/\s+/).filter(Boolean); render(true); }, 200); };
$("showLabels").onchange = e => { st.labels = e.target.checked; render(true); };
$("showDensity").onchange = e => { st.density = e.target.checked; render(true); };
$("showNoise").onchange = e => { st.noise = e.target.checked; render(true); };
$("dl").onclick = exportCsv;
$("reset").onclick = resetAll;
for (const b of document.querySelectorAll(".tabs button")) b.onclick = () => { st.sort = b.dataset.sort; syncControls(); render(true); };

syncControls();
render(false);
const plotEl = $("plot");
plotEl.on("plotly_click", ev => { const p = ev.points.find(p => p.customdata !== undefined); if (p) showDoc(p.customdata); });
plotEl.on("plotly_clickannotation", ev => { const id = ev.annotation.cid; if (id !== undefined) selectCluster(id); });
</script>
</body>
</html>
"""
