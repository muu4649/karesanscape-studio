"""サマリア（Summaria-MCP）の search_patents の結果（JSON）を、patentmap で読める CSV にまとめる。

使い方:
    python3 scripts/summaria_json_to_csv.py 出力.csv 結果1.json 結果2.json ...
    python3 scripts/summaria_json_to_csv.py --format karesanscape 出力.csv 結果1.json ...

- --format karesanscape: KareSanScape Studio の「新規プロジェクト」が列を自動で対応づけられる形にする
  （公報番号・発明の名称・要約・課題・解決手段・出願人・出願日・IPC・FI。課題と解決手段は要約の
  【課題】【解決手段】から切り出す。取り込みでは使わない列として 出願番号・公開日・法的状態・サマリアのリンク も付ける）。

- fields=standard（または full）で取得した結果を想定する。番号・名称・出願人・出願日・公開日・
  IPC・FI・法的状態と、要約の冒頭（snippet。一覧用に切り詰められたもの）を列にする。
- 同じ文献（出願番号＋先頭の公報番号）が複数の結果にあれば 1 件にする（ページを重ねて取ったときのため）。
- IPC と FI はサマリアが階層ごとに展開した記号（例: H04L, H04L12, H04L12/42, H04L12/437）で返るので、
  グループ記号（H04L12/437 → "H04L 12/437"）だけを残す。上位のグループ（H04L12/42）も残るため、
  グループ単位の件数は上下の階層で重なる。サブクラス・メイングループ単位の集計には影響しない。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

_GROUP = re.compile(r"^([A-H]\d{2}[A-Z])(\d+)/(\d+)$")
_SUBCLASS = re.compile(r"^[A-H]\d{2}[A-Z]$")


def ipc_codes(tokens: Optional[Iterable[str]]) -> List[str]:
    """階層展開された IPC の記号から、グループ記号を "H04L 12/437" の形で取り出す。

    グループ記号が 1 つも無ければ、サブクラス（H04L）だけを返す。
    """
    out: List[str] = []
    for t in tokens or []:
        m = _GROUP.match(t)
        if m:
            code = f"{m.group(1)} {m.group(2)}/{m.group(3)}"
            if code not in out:
                out.append(code)
    if not out:
        out = [t for t in tokens or [] if _SUBCLASS.match(t)]
    return out


def fi_codes(tokens: Optional[Iterable[str]]) -> List[str]:
    """FI の記号のうち、展開記号・分冊識別記号の付かないグループ記号だけを返す。"""
    return [t for t in tokens or [] if _GROUP.match(t)]


def clean_snippet(text: Optional[str]) -> str:
    """要約の抜粋から HTML のタグと「(57)【要約】」を取り除く。"""
    s = re.sub(r"<SUB>(.*?)</SUB>", r"\1", text or "")
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("(57)【要約】", "")
    # 頭の「【要約】」「（修正有）」と、抜粋の切れ目に残る「57)」「)」を除く（登録公報の抜粋は「【要約】 （修正有）」で始まる）
    s = re.sub(r"^\s*(?:\(?5?7?\))?\s*【要約】\s*(?:（修正有）)?", "", s)
    return re.sub(r"\s+", " ", s).strip()


def doc_to_row(doc: Dict) -> Dict[str, str]:
    """サマリアの 1 文献を CSV の 1 行にする。"""
    pubs = doc.get("publication_no") or [""]
    return {
        "公報番号": pubs[0],
        "全公報番号": ";".join(pubs),
        "出願番号": doc.get("application_no") or "",
        "発明の名称": doc.get("title") or "",
        "要約": clean_snippet(doc.get("abstract") or doc.get("snippet")),
        "出願人": ";".join(doc.get("applicants") or []),
        "出願日": doc.get("application_date") or "",
        "公開日": doc.get("publication_date") or "",
        "IPC": ";".join(ipc_codes(doc.get("ipc"))),
        "FI": ";".join(fi_codes(doc.get("fi"))),
        "法的状態": doc.get("legal_status") or "",
    }


_PROBLEM = re.compile(r"【課題】(.*?)(?=【解決手段】|【選択図】|$)", re.S)
_SOLUTION = re.compile(r"【解決手段】(.*?)(?=【選択図】|$)", re.S)


def split_abstract(abstract: str) -> Dict[str, str]:
    """要約を【課題】と【解決手段】に分ける（見出しが無ければ空）。抜粋が途中で切れていれば、切れたところまで。"""
    def grab(rx: re.Pattern) -> str:
        m = rx.search(abstract)
        return m.group(1).strip(" 。") + "。" if m and m.group(1).strip(" 。") else ""
    return {"課題": grab(_PROBLEM), "解決手段": grab(_SOLUTION)}


def to_karesanscape(df: pd.DataFrame) -> pd.DataFrame:
    """KareSanScape Studio が列を自動で対応づけられる形にする（列の名前は engine.GUESS に合わせる）。"""
    parts = df["要約"].map(split_abstract).apply(pd.Series)
    out = pd.DataFrame({
        "公報番号": df["公報番号"], "発明の名称": df["発明の名称"], "要約": df["要約"],
        "課題": parts["課題"], "解決手段": parts["解決手段"], "出願人": df["出願人"], "出願日": df["出願日"],
        "IPC": df["IPC"], "FI": df["FI"],
        "出願番号": df["出願番号"], "公開日": df["公開日"], "法的状態": df["法的状態"],
        "サマリアのリンク": "https://patent-i.com/summaria/upload/" + df["公報番号"],
    })
    out.loc[df["公報番号"] == "", "サマリアのリンク"] = ""
    return out


def merge_results(paths: Iterable[Path]) -> pd.DataFrame:
    """複数の結果ファイルを読み、重複を除いて 1 つの表にする。"""
    rows: Dict[str, Dict[str, str]] = {}
    for p in paths:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        for doc in data.get("docs", []):
            row = doc_to_row(doc)
            rows[row["出願番号"] + "|" + row["公報番号"]] = row
    if not rows:
        raise ValueError("文献が 1 件もありません（search_patents の結果の JSON を渡してください）")
    return pd.DataFrame(list(rows.values())).sort_values(["出願日", "公報番号"]).reset_index(drop=True)


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="サマリアの検索結果（JSON）を patentmap 用の CSV にまとめる")
    p.add_argument("--format", choices=["patentmap", "karesanscape"], default="patentmap",
                   help="patentmap（既定）か、KareSanScape Studio の取り込み用（karesanscape）")
    p.add_argument("out", type=Path, help="書き出す CSV")
    p.add_argument("inputs", type=Path, nargs="+", help="search_patents の結果の JSON（複数可）")
    args = p.parse_args(argv)
    try:
        df = merge_results(args.inputs)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    if args.format == "karesanscape":
        df = to_karesanscape(df)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"{len(df)} 件 → {args.out}（IPC の無い文献 {int((df['IPC'] == '').sum())} 件）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
