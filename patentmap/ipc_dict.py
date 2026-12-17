"""IPC の記号の説明（特許庁の IPC 分類表 日本語版 2026.01 から作った辞書）。

辞書は patentmap/data/ipc_ja.csv.gz。作り方は scripts/build_ipc_dict.py を参照。
説明は版（2026.01）の時点のもの。古い版にしか無い記号（廃止・移動した記号）は説明が見つからない。
"""
from __future__ import annotations

import csv
import gzip
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional

DICT_PATH = Path(__file__).with_name("data") / "ipc_ja.csv.gz"
SOURCE = "特許庁「IPC分類表（日本語版）」2026.01（https://www.jpo.go.jp/system/patent/gaiyo/bunrui/ipc/ipc8wk.html）"


@lru_cache(maxsize=1)
def load_titles(path: Optional[str] = None) -> Dict[str, str]:
    """記号 → 説明（原文のまま）の辞書を読む。辞書が無ければ空の辞書を返す。"""
    p = Path(path) if path else DICT_PATH
    if not p.exists():
        return {}
    with gzip.open(p, "rt", encoding="utf-8") as fp:
        return {row["code"]: row["title"] for row in csv.DictReader(fp)}


def _strip_parens(text: str) -> str:
    """括弧（参照先の記号や「…が優先」などの注記）を、入れ子も含めて除く。"""
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\([^()]*\)", "", text)
    return re.sub(r"\s+", " ", text).strip(" ；、")


def short_title(title: str, limit: int = 0) -> str:
    """一覧・グラフ用の短い説明。括弧の注記を除き、limit 文字を超えれば「…」で切る。"""
    s = _strip_parens(title) or title
    if limit and len(s) > limit:
        s = s[: limit - 1] + "…"
    return s


def describe(code: str, limit: int = 0) -> str:
    """記号の短い説明。辞書に無ければ空文字。"""
    t = load_titles().get(code)
    return short_title(t, limit) if t else ""


def describe_many(codes: Iterable[str], limit: int = 0) -> Dict[str, str]:
    """複数の記号の短い説明（辞書にある記号だけ）。"""
    titles = load_titles()
    return {c: short_title(titles[c], limit) for c in codes if c in titles}
