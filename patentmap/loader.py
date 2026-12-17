"""特許データ（CSV / TSV / Excel）の読み込みと、列名の自動対応付け。

J-PlatPat・PatSnap・サマリアなど、出力元ごとに列名が違うため、
候補の列名から「番号・名称・要約・請求項・出願人・日付・分類」を推定し、
標準の列名（id, title, abstract, claims, applicant, date, ipc）に揃える。
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# 標準の列名 → 出力元で使われる列名の候補（先にあるものを優先）
COLUMN_CANDIDATES: Dict[str, List[str]] = {
    "id": [
        "公報番号", "文献番号", "公開番号", "公開公報番号", "公表番号", "登録番号",
        "出願番号", "publication number", "publication no", "patent number", "application number", "application no",
        "公開・公告番号", "番号", "id",
    ],
    "title": ["発明の名称", "名称", "タイトル", "title", "invention title", "標題"],
    "abstract": ["要約", "要約書", "抄録", "abstract", "要約(課題)", "要約（課題）", "概要"],
    "claims": [
        "請求項", "請求の範囲", "特許請求の範囲", "独立請求項", "第1請求項", "請求項1",
        "claims", "first claim", "claim",
    ],
    "applicant": [
        "出願人", "筆頭出願人", "出願人/権利者", "出願人・権利者", "権利者",
        "applicant", "applicants", "assignee", "current assignee", "原始出願人",
    ],
    "date": [
        "出願日", "優先日", "最先優先日", "公開日", "発行日",
        "application date", "filing date", "priority date", "publication date",
    ],
    "ipc": ["筆頭ipc", "ipc", "筆頭fi", "fi", "国際特許分類", "cpc", "ipc分類"],
    "status": ["法的状態", "ステータス", "権利状態", "審査状況", "legal status", "status"],
}

STANDARD_COLUMNS = ["id", "title", "abstract", "claims", "applicant", "date", "ipc", "status"]

_APPLICANT_SPLIT = re.compile(r"\s*(?:;|；|\||｜|\n|、|，|,(?=\s*[^\s]))\s*")


def _norm(name: str) -> str:
    """列名を比較用に正規化する（全角→半角、小文字、空白除去）。"""
    s = unicodedata.normalize("NFKC", str(name)).lower().replace("_", " ")
    return re.sub(r"\s+", " ", s).strip()


def detect_columns(columns: List[str], overrides: Optional[Dict[str, str]] = None) -> Dict[str, Optional[str]]:
    """列名の一覧から、標準の列名ごとに対応する元の列名を返す。

    完全一致を先に探し、無ければ候補を含む列名（部分一致）を探す。
    overrides に指定がある項目は、それを優先する。
    """
    overrides = overrides or {}
    normed = {_norm(c): c for c in columns}
    used: set = set()
    mapping: Dict[str, Optional[str]] = {}

    for key in STANDARD_COLUMNS:
        if overrides.get(key):
            if overrides[key] not in columns:
                raise KeyError(f"指定した列 '{overrides[key]}' がデータにありません（{key}）")
            mapping[key] = overrides[key]
            used.add(overrides[key])
            continue
        found: Optional[str] = None
        cands = [_norm(c) for c in COLUMN_CANDIDATES[key]]
        for cand in cands:  # 完全一致
            if cand in normed and normed[cand] not in used:
                found = normed[cand]
                break
        if found is None:  # 部分一致
            for cand in cands:
                if len(cand) < 2:
                    continue
                for nc, orig in normed.items():
                    if cand in nc and orig not in used:
                        found = orig
                        break
                if found:
                    break
        mapping[key] = found
        if found:
            used.add(found)
    return mapping


def read_table(path: Path) -> pd.DataFrame:
    """CSV / TSV / Excel を読む。CSV は文字コードと区切り文字を順に試す。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, dtype=str)

    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "cp932", "utf-16"):
        for sep in ("\t", ",") if suffix == ".tsv" else (",", "\t"):
            try:
                df = pd.read_csv(path, dtype=str, encoding=enc, sep=sep)
            except (UnicodeDecodeError, UnicodeError, pd.errors.ParserError) as e:
                last_err = e
                continue
            if df.shape[1] >= 2:
                return df
    raise ValueError(f"{path} を読めませんでした（文字コード・区切り文字を確認してください）: {last_err}")


def parse_year(value) -> Optional[int]:
    """日付の文字列から年を取り出す（2019/01/23・20190123・2019-01・H31 以外の西暦表記に対応）。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    s = unicodedata.normalize("NFKC", str(value)).strip()
    m = re.search(r"(19|20)\d{2}", s)
    if not m:
        return None
    return int(m.group(0))


def split_applicants(value) -> List[str]:
    """出願人の欄を 1 社ずつに分ける（同じ名前は 1 回だけ、並び順は保つ）。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    out: List[str] = []
    for p in _APPLICANT_SPLIT.split(str(value)):
        p = p.strip()
        if p and p not in out:
            out.append(p)
    return out


def load_aliases(path: Optional[Path]) -> Dict[str, str]:
    """出願人の名寄せ表（1 列目: 元の表記、2 列目: まとめる先の名前）を読む。"""
    if not path:
        return {}
    df = read_table(Path(path))
    if df.shape[1] < 2:
        raise ValueError(f"{path}: 名寄せ表は 2 列（元の表記, まとめる先）にしてください")
    pairs = df.iloc[:, :2].dropna()
    return {str(a).strip(): str(b).strip() for a, b in pairs.itertuples(index=False) if str(a).strip()}


def first_applicant(value) -> str:
    """複数の出願人が並ぶ欄から、筆頭の出願人を返す。"""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    parts = [p for p in _APPLICANT_SPLIT.split(str(value)) if p.strip()]
    return parts[0].strip() if parts else ""


def standardize(df: pd.DataFrame, overrides: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """元のデータを標準の列に揃え、重複と空の行を落とす。

    Returns:
        (標準化したデータ, 使った列の対応)
    """
    mapping = detect_columns(list(df.columns), overrides)
    if not mapping["title"] and not mapping["abstract"]:
        raise ValueError(
            "発明の名称・要約のどちらの列も見つかりません。"
            "--col-title / --col-abstract で列名を指定してください。"
            f"（データの列: {list(df.columns)}）"
        )
    out = pd.DataFrame(index=df.index)
    for key in STANDARD_COLUMNS:
        src = mapping[key]
        out[key] = df[src].fillna("").astype(str).str.strip() if src else ""

    if not mapping["id"]:
        out["id"] = [f"DOC{i + 1:05d}" for i in range(len(out))]
    out["year"] = out["date"].map(parse_year)
    out["applicant_first"] = out["applicant"].map(first_applicant)

    text_len = (out["title"] + out["abstract"] + out["claims"]).str.len()
    out = out[text_len > 0]
    out = out.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
    return out, mapping


def load_patents(path: Path, overrides: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """ファイルを読み、標準の列に揃えて返す。"""
    raw = read_table(path)
    return standardize(raw, overrides)
