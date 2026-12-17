"""コマンドラインの入口。

例:
    python -m patentmap data.csv -o out --title "通信分野の特許マップ"     # 地図＋ダッシュボード＋集計表
    python -m patentmap data.csv -o out --no-map                            # ダッシュボードと集計表だけ
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

from .dashboard import write_dashboard
from .textmining import TextMiningConfig, find_japanese_font, write_textmining, write_textmining_csv
from .loader import load_aliases, load_patents
from .pipeline import MapConfig, build_map
from .textproc import load_stopwords
from .stats import prepare, write_stats
from .visualize import NOISE_COLOR, PALETTE, write_html

SUMMARY_COLUMNS = {
    "cluster": "クラスタ番号", "name": "クラスタ名", "n": "件数", "share": "構成比",
    "terms": "特徴語", "top_applicants": "主な出願人", "median_year": "出願年の中央値",
    "recent_n": "直近N年の件数", "prev_n": "その前のN年の件数", "recent_share": "直近N年の比率",
    "growth": "伸び（直近/その前）", "representatives": "代表文献",
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="patentmap",
                                description="特許 CSV から俯瞰マップ（クラスタ＋地形）・統計ダッシュボード・言語処理の HTML を作る")
    p.add_argument("input", type=Path, help="特許データ（CSV / TSV / Excel）")
    p.add_argument("-o", "--out", type=Path, default=Path("patentmap_out"), help="出力フォルダ（既定: patentmap_out）")
    p.add_argument("--title", default="特許俯瞰マップ", help="地図の題名")
    p.add_argument("--source-note", default="", help="地図の上に出す出典の注記（例: 出典: J-PlatPat 2026-12-13 取得）")
    o = p.add_argument_group("出力の選択")
    o.add_argument("--no-map", action="store_true", help="地図を作らない（統計のダッシュボードと集計表だけ。速い）")
    o.add_argument("--no-dashboard", action="store_true", help="ダッシュボードと集計表を作らない（地図だけ）")
    o.add_argument("--no-text", action="store_true", help="言語処理（ワードクラウド・共起ネットワーク・オントロジー）を作らない")
    o.add_argument("--dashboard-title", default="", help="ダッシュボードの題名（既定: 地図の題名＋「統計ダッシュボード」）")
    o.add_argument("--text-title", default="", help="言語処理の題名（既定: 地図の題名＋「言語処理」）")
    o.add_argument("--font", default="", help="ワードクラウドに使う日本語フォントのファイル（既定: macOS のヒラギノを探す）")
    o.add_argument("--network-terms", type=int, default=70, help="共起ネットワークに載せる語の数（既定: 70）")
    o.add_argument("--top-n", type=int, default=15, help="集計表の行列に入れる上位の数（既定: 15）")
    o.add_argument("--applicant-aliases", type=Path,
                   help="出願人の名寄せ表（CSV。1 列目: 元の表記、2 列目: まとめる先の名前）")
    g = p.add_argument_group("クラスタリング")
    g.add_argument("--method", choices=["hdbscan", "kmeans"], default="hdbscan")
    g.add_argument("--n-clusters", type=int, default=15, help="kmeans のクラスタ数")
    g.add_argument("--min-cluster-size", type=int, default=0, help="hdbscan の最小件数（0 で自動）")
    g.add_argument("--assign-noise", action="store_true", help="未分類の点を最寄りのクラスタに入れる")
    g.add_argument("--cluster-selection", choices=["auto", "eom", "leaf"], default="auto",
                   help="hdbscan の選び方。auto は粗すぎるとき leaf に切り替える")
    g.add_argument("--embedder", default="tfidf", help="tfidf（既定）か st:<モデル名>")
    g.add_argument("--use-claims", action="store_true", help="請求項も文に含める")
    g.add_argument("--n-neighbors", type=int, default=15, help="UMAP の近傍数")
    g.add_argument("--min-dist", type=float, default=0.05, help="UMAP の点の詰まり具合")
    g.add_argument("--recent-years", type=int, default=3, help="直近とみなす年数")
    g.add_argument("--stopwords", type=Path, help="追加の不要語ファイル（1 行 1 語）")
    g.add_argument("--seed", type=int, default=42)
    c = p.add_argument_group("列名の指定（自動で見つからないとき）")
    for key, label in [("id", "番号"), ("title", "名称"), ("abstract", "要約"), ("claims", "請求項"),
                       ("applicant", "出願人"), ("date", "日付"), ("ipc", "分類"), ("status", "法的状態")]:
        c.add_argument(f"--col-{key}", dest=f"col_{key}", help=f"{label}の列名")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    if args.no_map and args.no_dashboard and args.no_text:
        print("エラー: --no-map・--no-dashboard・--no-text をすべて指定すると、何も出力しません", file=sys.stderr)
        return 1
    overrides = {k: getattr(args, f"col_{k}") for k in
                 ["id", "title", "abstract", "claims", "applicant", "date", "ipc", "status"] if getattr(args, f"col_{k}")}
    try:
        docs, mapping = load_patents(args.input, overrides)
        aliases = load_aliases(args.applicant_aliases)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    print(f"読み込み: {len(docs)} 件（{args.input.name}）")
    for key, src in mapping.items():
        print(f"  {key:<9} ← {src or '（なし）'}")
    date_col = (mapping["date"] or "").lower()
    year_label = "出願年"
    if any(w in date_col for w in ("公開", "発行", "公報", "publication", "issue")):
        year_label = "公開年"
        print("  注意: 年は公開（発行）日から取っています。出願年ではないので、推移は公開の年の推移です")
    if args.use_claims and not mapping["claims"]:
        print("  注意: 請求項の列が無いため --use-claims は効きません")
    if aliases:
        print(f"  名寄せ: {len(aliases)} 件の表記をまとめます")
    docs = prepare(docs, aliases)

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    make_map = not args.no_map
    if make_map and len(docs) < 10:
        print(f"  注意: 文献が {len(docs)} 件のため地図は作りません（10 件以上必要）")
        make_map = False

    # 出力するページと、ページどうしのリンク
    pages = ([("俯瞰マップ", "patent_map.html")] if make_map else []) + \
            ([("統計ダッシュボード", "dashboard.html")] if not args.no_dashboard else []) + \
            ([("言語処理", "textmining.html")] if not args.no_text else [])

    def links_for(me: str) -> List[dict]:
        return [{"label": lb, "href": h} for lb, h in pages if h != me]

    result = None
    if make_map:
        cfg = MapConfig(method=args.method, n_clusters=args.n_clusters, min_cluster_size=args.min_cluster_size,
                        embedder=args.embedder, use_claims=args.use_claims, n_neighbors=args.n_neighbors,
                        min_dist=args.min_dist, seed=args.seed, recent_years=args.recent_years,
                        assign_noise=args.assign_noise, cluster_selection=args.cluster_selection,
                        extra_stopwords=load_stopwords(args.stopwords))
        try:
            result = build_map(docs, cfg)
        except ValueError as e:
            print(f"エラー: {e}", file=sys.stderr)
            return 1
        written.append(write_html(result, out / "patent_map.html", args.title, args.source_note,
                                  links=links_for("patent_map.html")))

        cols = ["id", "title", "applicant_first", "year", "ipc", "cluster", "cluster_name", "x", "y"]
        result.docs[cols].rename(columns={
            "id": "番号", "title": "名称", "applicant_first": "筆頭出願人", "year": "出願年", "ipc": "分類",
            "cluster": "クラスタ番号", "cluster_name": "クラスタ名"}).to_csv(out / "documents.csv", index=False,
                                                                       encoding="utf-8-sig")
        summ = result.clusters.drop(columns=["cx", "cy"]).round(
            {"share": 3, "recent_share": 3, "growth": 2, "median_year": 1})
        summ = summ.rename(columns=SUMMARY_COLUMNS)
        summ.columns = [c.replace("N年", f"{cfg.recent_years}年") for c in summ.columns]
        summ.to_csv(out / "clusters.csv", index=False, encoding="utf-8-sig")
        written += [out / "documents.csv", out / "clusters.csv"]

    if not args.no_dashboard:
        print("ダッシュボードと集計表を作っています")
        dash_docs = result.docs if result is not None else docs
        clusters = None
        if result is not None:
            clusters = [{"id": int(c), "name": n, "color": NOISE_COLOR if c < 0 else PALETTE[int(c) % len(PALETTE)]}
                        for c, n in zip(result.clusters["cluster"], result.clusters["name"])]
        title = args.dashboard_title or f"{args.title}｜統計ダッシュボード"
        written.append(write_dashboard(dash_docs, out / "dashboard.html", title, args.source_note,
                                       args.recent_years, clusters, links_for("dashboard.html"), year_label))
        written += write_stats(dash_docs, out / "stats", args.recent_years, args.top_n, year_label)

    if not args.no_text:
        print("言語処理（ワードクラウド・共起ネットワーク・オントロジー）を作っています")
        tcfg = TextMiningConfig(recent_years=args.recent_years, use_claims=args.use_claims, font_path=args.font or None,
                                network_terms=args.network_terms, extra_stopwords=load_stopwords(args.stopwords),
                                seed=args.seed)
        if find_japanese_font(tcfg.font_path) is None:
            print("  注意: 日本語のフォントが見つからないため、ワードクラウドは描きません（--font で指定できます）")
        title = args.text_title or f"{args.title}｜言語処理"
        path, tres = write_textmining(docs, out / "textmining.html", title, args.source_note,
                                      links_for("textmining.html"), tcfg, year_label)
        written.append(path)
        written += write_textmining_csv(tres, out / "textmining")
        net = tres["network"]
        print(f"  語 {tres['n_vocab']} 種・共起ネットワーク {len(net['nodes'])} 語 {len(net['edges'])} 本"
              f"・まとまり {len(net['communities'])}・上下関係 {tres['ontology']['n_isa']}")

    print(f"\n出力（{time.time() - t0:.0f} 秒）:")
    for w in written:
        print(f"  {w}")
    return 0
