"""特許庁の「IPC分類表（日本語版）」の Excel から、IPC の説明の辞書（CSV.gz）を作る。

出典: 特許庁「IPC分類表及び更新情報（日本語版）」2026.01 ＜EXCEL＞
      https://www.jpo.go.jp/system/patent/gaiyo/bunrui/ipc/ipc8wk.html
      （ipc_ver2026_a-h_section_excel.zip を展開した IPC_Ver2026-[A-H]section.xls）

使い方:
    python scripts/build_ipc_dict.py <展開したフォルダ> patentmap/data/ipc_ja.csv.gz

各行は「記号, 階層, ドットの数, 説明」。記号は patentmap の集計と同じ形にそろえる
（セクション H / クラス H04 / サブクラス H04M / メイングループ H04B 7/00 / グループ H04L 12/437）。
＜注＞・＜索引＞などの行は除く。
"""
from __future__ import annotations

import argparse
import csv
import gzip
import re
import sys
import unicodedata
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import xlrd

_CODE = re.compile(r"^([A-H])(\d{2})?([A-Z])?(?:\s*(\d{1,4})/(\d{2,6}))?$")
_VERSION_TAG = re.compile(r"\s*\[[0-9.,\s]+\]\s*$")   # 末尾の [2009.01] や [3] などの版の印


def normalize_title(raw: str) -> str:
    """全角の英数字を半角にし、区切りは日本語の「；」「、」にそろえ、末尾の版の印を除く。"""
    s = _VERSION_TAG.sub("", unicodedata.normalize("NFKC", raw).strip()).strip()
    return s.replace(";", "；").replace(",", "、")


def normalize_code(raw: str) -> Optional[Tuple[str, str]]:
    """分類表の記号を (記号, 階層) にする。記号でなければ None。"""
    m = _CODE.match(unicodedata.normalize("NFKC", raw).strip())
    if not m or not raw.strip():
        return None
    sec, cls, sub, mg, sg = m.groups()
    if mg:
        level = "maingroup" if set(sg) == {"0"} else "group"
        return f"{sec}{cls}{sub} {int(mg)}/{sg}", level
    if sub:
        return f"{sec}{cls}{sub}", "subclass"
    if cls:
        return f"{sec}{cls}", "class"
    return sec, "section"


def read_scheme(folder: Path) -> Iterator[Tuple[str, str, int, str]]:
    """展開したフォルダの .xls を読み、(記号, 階層, ドットの数, 説明) を返す。"""
    files = sorted(folder.glob("*.xls"))
    if not files:
        raise FileNotFoundError(f".xls がありません: {folder}")
    for f in files:
        sheet = xlrd.open_workbook(str(f)).sheet_by_index(0)
        for r in range(1, sheet.nrows):
            parsed = normalize_code(str(sheet.cell_value(r, 1)))
            if parsed is None:
                continue
            code, level = parsed
            dots = len(str(sheet.cell_value(r, 2)).strip())
            yield code, level, dots, normalize_title(str(sheet.cell_value(r, 3)))


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="特許庁の IPC 分類表（Excel）から説明の辞書を作る")
    p.add_argument("folder", type=Path, help="ipc_ver2026_a-h_section_excel.zip を展開したフォルダ")
    p.add_argument("out", type=Path, help="書き出す .csv.gz")
    args = p.parse_args(argv)
    rows = list(read_scheme(args.folder))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["code", "level", "dots", "title"])
        w.writerows(rows)
    counts = {lv: sum(1 for r in rows if r[1] == lv) for lv in ("section", "class", "subclass", "maingroup", "group")}
    print(f"{len(rows)} 件 → {args.out}  {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
