"""patentmap のページ（クラスタ地図・統計ダッシュボード・言語処理）の見た目を、KareSanScape Studio の本体にそろえる。

各ページのテンプレートは自分の CSS を持つ。ここの CSS をその後ろに差し込み、色・ボタン・タブを上書きする。
- 色: 本体の CSS 変数（ontomap/app/web/style.css の :root）と同じ値。背景は砂色、図とカードは白
- ボタン・入力: 高さ 30px、角丸 6px、字 12.5px
- タブ: 画面の中の切り替え（並べ替え・期間など）は、選んだものを深藍で塗る
- 埋め込み: URL に ?embed=1 があれば、アプリの見出しと重なるページの見出し（名前・元ファイル・ページ間のリンク）を隠す。
  単体の HTML として開いたときは、これまでどおり見出しを出す
"""
from __future__ import annotations

BRAND = "#102F49"      # 深藍（主の操作・選択中）
INTERACTIVE = "#3A7BBC"  # 水面青（リンク・操作の強調・図の主色）

THEME_CSS = """
/* ---- KareSanScape Studio の見た目にそろえる（patentmap/theme.py） ---- */
:root{--bg:#F8F7F4;--panel:#FFFFFF;--line:#E1E5E8;--text:#172B3A;--muted:#566575;--accent:#3A7BBC;--soft:#EEF3F7;
  --up:#15803D;--down:#B42318;--brand:#102F49;--focus:#3A7BBC}
body{font-family:"Hiragino Sans","Noto Sans JP",system-ui,sans-serif}
button{height:30px;padding:0 12px;border-radius:6px;font-size:12.5px;border:1px solid var(--line);background:#fff;color:var(--text);
  white-space:nowrap;display:inline-flex;align-items:center;justify-content:center}
button:hover{border-color:var(--muted);color:var(--text)}
select,input[type=text]{height:30px;border-radius:6px;border:1px solid var(--line);font-size:12.5px}
input[type=text]:focus,select:focus{outline:2px solid #C9DCEE;border-color:var(--accent)}
.tabs button.on{background:var(--brand);border-color:var(--brand);color:#fff;box-shadow:none;font-weight:600}
nav a,.links a{color:var(--text);border-color:var(--line);background:#fff}
nav a:hover,.links a:hover{border-color:var(--muted)}
.card,.kpi,.kpis>div{border-color:var(--line)}
/* 埋め込み（アプリの「分析」の中）では、ページの見出しを隠す */
body[data-embedded="true"] header .ttl,body[data-embedded="true"] header nav,body[data-embedded="true"] header .links{display:none}
body[data-embedded="true"] header:not(:has(.kpis)){display:none}
"""

EMBED_JS = """<script>
// KareSanScape Studio との受け渡し（単体で開いたときは何もしない）
//   ?embed=1            アプリの枠の中。ページの見出しを隠す
//   ?y0=&y1=&app=&ipc=&q=  アプリの共通の絞り込み（そのページで効くものだけが来る）
//   KSS.post(f)         ページの中で絞り込みを変えたら、同じ出どころの親（アプリ）に知らせる
window.KSS = (() => {
  const params = new URLSearchParams(location.search);
  const embedded = params.get("embed") === "1";
  if (embedded) document.body.dataset.embedded = "true";
  const norm = s => String(s ?? "").normalize("NFKC").toLowerCase();
  let last = "";
  function post(f) {
    if (!embedded || window.parent === window) return;
    const k = JSON.stringify(f); if (k === last) return; last = k;
    window.parent.postMessage({kss: "filter", f}, location.origin);
  }
  // CSV の頭に付ける分析条件の行
  function condRows(title, screen, cond) {
    const d = new Date(), p = n => String(n).padStart(2, "0");
    return [["# " + title], ["# 画面", screen], ["# 絞り込み", cond || "なし（全件）"],
      ["# 作成", `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`], []];
  }
  return {params, embedded, norm, post, condRows};
})();
</script>"""


def apply_theme(html: str) -> str:
    """テンプレートの最初の </style> の前に共通の CSS を、<body> の直後に埋め込みの判定を差し込む。"""
    html = html.replace("</style>", THEME_CSS + "</style>", 1)
    return html.replace("<body>", "<body>" + EMBED_JS, 1)
