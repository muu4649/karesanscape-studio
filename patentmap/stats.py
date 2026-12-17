"""基礎的な統計（年推移・出願人・IPC・共同出願・法的状態）の集計。

集計の単位は「文献 1 件」です。
- 出願人: 共同出願は、それぞれの出願人に 1 件ずつ数える（筆頭だけの件数も別に出す）
- IPC: 1 件の文献に複数の分類があれば、それぞれに 1 件ずつ数える（同じ階層で同じ分類は 1 回だけ）
- 直近 N 年: データの中で最も新しい出願年を含む N 年間。その前の N 年と比べて「伸び」を出す
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd

from .loader import split_applicants
from .ipc_dict import describe

# IPC のセクション（特許庁の和文の名前）
IPC_SECTIONS: Dict[str, str] = {
    "A": "生活必需品", "B": "処理操作；運輸", "C": "化学；冶金", "D": "繊維；紙",
    "E": "固定構造物", "F": "機械工学；照明；加熱；武器；爆破", "G": "物理学", "H": "電気",
}
IPC_LEVELS = ["section", "class", "subclass", "maingroup"]
LEVEL_NAMES = {"section": "セクション", "class": "クラス", "subclass": "サブクラス", "maingroup": "メイングループ"}

# 例: 「H04W16/28」「H04W 16/28」「G06Q  30/02,310」「H04W」
_IPC = re.compile(r"([A-H])\s?(\d{2})\s?([A-Z])(?:\s*(\d{1,4})\s*/\s*(\d{1,6}))?")
INCOMPLETE_YEARS = 2  # 公開まで約 1 年 6 か月かかるため、件数が少なく出る直近の年数


def parse_ipc(value) -> List[str]:
    """分類の欄から IPC / FI の記号を取り出し、「H04W 16/28」の形に揃える（記号が無ければ空）。

    FI の付加記号（「,310」「A」など）は落とす。グループの無い記号は「H04W」のまま返す。
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    s = unicodedata.normalize("NFKC", str(value)).upper()
    out: List[str] = []
    for m in _IPC.finditer(s):
        sec, cls, sub, grp, sg = m.groups()
        code = f"{sec}{cls}{sub}" + (f" {int(grp)}/{sg}" if grp else "")
        if code not in out:
            out.append(code)
    return out


def ipc_level(code: str, level: str) -> Optional[str]:
    """IPC の記号を指定の階層に丸める（メイングループは「H04W 16/00」の形。グループが無ければ None）。"""
    if level == "section":
        return code[0]
    if level == "class":
        return code[:3]
    if level == "subclass":
        return code[:4]
    if level == "maingroup":
        m = re.match(r"^([A-H]\d{2}[A-Z]) (\d+)/", code)
        return f"{m.group(1)} {m.group(2)}/00" if m else None
    raise ValueError(f"IPC の階層が違います: {level}（{', '.join(IPC_LEVELS)}）")


def prepare(docs: pd.DataFrame, aliases: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """集計用の列（出願人の一覧・筆頭出願人・IPC の一覧）を足す。aliases で出願人を名寄せする。"""
    aliases = aliases or {}
    out = docs.copy()

    def norm_apps(v) -> List[str]:
        res: List[str] = []
        for a in split_applicants(v):
            a = aliases.get(a, a)
            if a not in res:
                res.append(a)
        return res

    out["applicants_list"] = out["applicant"].map(norm_apps)
    out["applicant_first"] = out["applicants_list"].map(lambda xs: xs[0] if xs else "")
    out["ipc_list"] = out["ipc"].map(parse_ipc) if "ipc" in out.columns else [[] for _ in range(len(out))]
    if "status" not in out.columns:
        out["status"] = ""
    return out


def _window(docs: pd.DataFrame, recent_years: int):
    years = docs["year"].dropna()
    if not len(years):
        return None
    mx = int(years.max())
    return (mx - recent_years, mx), (mx - 2 * recent_years, mx - recent_years)


def _recent_prev(years: Iterable, window) -> tuple:
    if window is None:
        return None, None
    (r0, r1), (p0, p1) = window
    ys = [int(y) for y in years if not pd.isna(y)]
    return sum(r0 < y <= r1 for y in ys), sum(p0 < y <= p1 for y in ys)


def _growth(recent, prev):
    return (recent / prev) if (recent is not None and prev) else None


def year_counts(docs: pd.DataFrame, incomplete_years: int = INCOMPLETE_YEARS) -> pd.DataFrame:
    """年ごとの件数・累積・出願人の数・共同出願の件数（年の無い文献は除く）。

    incomplete_years: 未公開分があり件数が少なく出る直近の年数（年が公開日なら 0）。
    """
    d = docs.dropna(subset=["year"])
    if not len(d):
        return pd.DataFrame(columns=["year", "n", "cumulative", "applicants", "joint", "incomplete"])
    y0, y1 = int(d["year"].min()), int(d["year"].max())
    rows = []
    cum = 0
    for y in range(y0, y1 + 1):
        sub = d[d["year"] == y]
        cum += len(sub)
        apps = {a for xs in sub["applicants_list"] for a in xs}
        rows.append({"year": y, "n": len(sub), "cumulative": cum, "applicants": len(apps),
                     "joint": int((sub["applicants_list"].map(len) >= 2).sum()),
                     "incomplete": y > y1 - incomplete_years})
    return pd.DataFrame(rows)


def applicant_ranking(docs: pd.DataFrame, recent_years: int = 3) -> pd.DataFrame:
    """出願人ごとの件数（共同出願を含む）・筆頭の件数・シェア・初出年・最新年・直近と伸び・主な IPC。"""
    window = _window(docs, recent_years)
    rows: Dict[str, Dict] = {}
    for apps, yr, ipcs in zip(docs["applicants_list"], docs["year"], docs["ipc_list"]):
        for k, a in enumerate(apps):
            r = rows.setdefault(a, {"n": 0, "n_first": 0, "joint": 0, "years": [], "ipc": Counter()})
            r["n"] += 1
            r["n_first"] += int(k == 0)
            r["joint"] += int(len(apps) >= 2)
            r["years"].append(yr)
            r["ipc"].update({c[:4] for c in ipcs})
    total = len(docs)
    out = []
    for a, r in rows.items():
        ys = [int(y) for y in r["years"] if not pd.isna(y)]
        recent, prev = _recent_prev(r["years"], window)
        out.append({
            "applicant": a, "n": r["n"], "n_first": r["n_first"], "share": r["n"] / total if total else 0,
            "joint": r["joint"], "first_year": min(ys) if ys else None, "last_year": max(ys) if ys else None,
            "recent_n": recent, "prev_n": prev, "growth": _growth(recent, prev),
            "top_ipc": "、".join(f"{c}({n})" for c, n in r["ipc"].most_common(3)),
        })
    df = pd.DataFrame(out, columns=["applicant", "n", "n_first", "share", "joint", "first_year", "last_year",
                                    "recent_n", "prev_n", "growth", "top_ipc"])
    return df.sort_values(["n", "applicant"], ascending=[False, True]).reset_index(drop=True)


def ipc_counts(docs: pd.DataFrame, level: str = "subclass", recent_years: int = 3) -> pd.DataFrame:
    """IPC の階層ごとの件数・シェア・初出年・直近と伸び（1 件の文献は同じ分類に 1 回だけ数える）。"""
    window = _window(docs, recent_years)
    years: Dict[str, List] = {}
    for ipcs, yr in zip(docs["ipc_list"], docs["year"]):
        for c in {ipc_level(x, level) for x in ipcs} - {None}:
            years.setdefault(c, []).append(yr)
    total = len(docs)
    out = []
    for c, ys_raw in years.items():
        ys = [int(y) for y in ys_raw if not pd.isna(y)]
        recent, prev = _recent_prev(ys_raw, window)
        out.append({"code": c, "title": describe(c), "section_name": IPC_SECTIONS.get(c[0], ""), "n": len(ys_raw),
                    "share": len(ys_raw) / total if total else 0,
                    "first_year": min(ys) if ys else None, "last_year": max(ys) if ys else None,
                    "recent_n": recent, "prev_n": prev, "growth": _growth(recent, prev)})
    df = pd.DataFrame(out, columns=["code", "title", "section_name", "n", "share", "first_year", "last_year",
                                    "recent_n", "prev_n", "growth"])
    return df.sort_values(["n", "code"], ascending=[False, True]).reset_index(drop=True)


def _label_codes(m: pd.DataFrame, axis: int = 0, limit: int = 30) -> pd.DataFrame:
    """行列の IPC の見出しを「H04M：電話通信」の形にする（辞書に無い記号はそのまま）。"""
    def lab(c):
        d = describe(str(c), limit)
        return f"{c}：{d}" if d else c
    return m.rename(index=lab) if axis == 0 else m.rename(columns=lab)


def _year_matrix(keys_per_doc: List[Iterable[str]], years: pd.Series, top: List[str]) -> pd.DataFrame:
    ys = years.dropna().astype(int)
    if not len(ys):
        return pd.DataFrame(index=top)
    cols = list(range(int(ys.min()), int(ys.max()) + 1))
    m = pd.DataFrame(0, index=top, columns=cols)
    wanted = set(top)
    for keys, y in zip(keys_per_doc, years):
        if pd.isna(y):
            continue
        for k in set(keys) & wanted:
            m.loc[k, int(y)] += 1
    return m


def applicant_year_matrix(docs: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """上位の出願人 × 出願年 の件数。"""
    names = applicant_ranking(docs)["applicant"].head(top).tolist()
    return _year_matrix(list(docs["applicants_list"]), docs["year"], names)


def ipc_year_matrix(docs: pd.DataFrame, level: str = "subclass", top: int = 12) -> pd.DataFrame:
    """上位の IPC × 出願年 の件数。"""
    codes = ipc_counts(docs, level)["code"].head(top).tolist()
    keys = [{ipc_level(x, level) for x in ipcs} - {None} for ipcs in docs["ipc_list"]]
    return _year_matrix(keys, docs["year"], codes)


def applicant_ipc_matrix(docs: pd.DataFrame, level: str = "subclass", top_app: int = 10,
                         top_ipc: int = 10) -> pd.DataFrame:
    """上位の出願人 × 上位の IPC の件数。"""
    names = applicant_ranking(docs)["applicant"].head(top_app).tolist()
    codes = ipc_counts(docs, level)["code"].head(top_ipc).tolist()
    m = pd.DataFrame(0, index=names, columns=codes)
    na, nc = set(names), set(codes)
    for apps, ipcs in zip(docs["applicants_list"], docs["ipc_list"]):
        cs = {ipc_level(x, level) for x in ipcs} & nc
        for a in set(apps) & na:
            for c in cs:
                m.loc[a, c] += 1
    return m


def coapplicant_pairs(docs: pd.DataFrame) -> pd.DataFrame:
    """共同出願の組み合わせ（2 者ずつ）の件数。"""
    cnt: Counter = Counter()
    years: Dict[tuple, List] = {}
    for apps, yr in zip(docs["applicants_list"], docs["year"]):
        for a, b in combinations(sorted(set(apps)), 2):
            cnt[(a, b)] += 1
            years.setdefault((a, b), []).append(yr)
    rows = []
    for (a, b), n in cnt.items():
        ys = [int(y) for y in years[(a, b)] if not pd.isna(y)]
        rows.append({"applicant_a": a, "applicant_b": b, "n": n,
                     "first_year": min(ys) if ys else None, "last_year": max(ys) if ys else None})
    df = pd.DataFrame(rows, columns=["applicant_a", "applicant_b", "n", "first_year", "last_year"])
    return df.sort_values(["n", "applicant_a", "applicant_b"], ascending=[False, True, True]).reset_index(drop=True)


def status_counts(docs: pd.DataFrame) -> pd.DataFrame:
    """法的状態ごとの件数（列が無い・空なら空の表）。"""
    s = docs["status"].fillna("").astype(str).str.strip()
    s = s[s != ""]
    if not len(s):
        return pd.DataFrame(columns=["status", "n", "share"])
    vc = s.value_counts()
    return pd.DataFrame({"status": vc.index, "n": vc.values, "share": vc.values / len(docs)})


def summary(docs: pd.DataFrame, recent_years: int = 3) -> Dict[str, object]:
    """全体の要約の数字。"""
    yc = year_counts(docs)
    window = _window(docs, recent_years)
    recent, prev = _recent_prev(docs["year"], window)
    apps = {a for xs in docs["applicants_list"] for a in xs}
    peak = yc.loc[yc["n"].idxmax()] if len(yc) else None
    return {
        "documents": int(len(docs)),
        "applicants": len(apps),
        "joint_rate": float((docs["applicants_list"].map(len) >= 2).mean()) if len(docs) else 0.0,
        "year_min": int(yc["year"].min()) if len(yc) else None,
        "year_max": int(yc["year"].max()) if len(yc) else None,
        "peak_year": int(peak["year"]) if peak is not None else None,
        "peak_n": int(peak["n"]) if peak is not None else None,
        "recent_n": recent, "prev_n": prev, "growth": _growth(recent, prev),
        "with_ipc": int((docs["ipc_list"].map(len) > 0).sum()),
        "no_year": int(docs["year"].isna().sum()),
    }


def write_stats(docs: pd.DataFrame, out_dir: Path, recent_years: int = 3, top: int = 15,
                year_label: str = "出願年") -> List[Path]:
    """集計表を CSV（Excel で開ける BOM 付き UTF-8）で書き出す。書いたファイルの一覧を返す。

    year_label: 年の列の名前（年を公開日から取ったときは「公開年」）。
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = f"{recent_years}年"
    common = {"recent_n": f"直近{n}の件数", "prev_n": f"その前の{n}の件数", "growth": "伸び（直近/その前）",
              "share": "構成比", "n": "件数", "first_year": "初出年", "last_year": "最新年"}
    files: List[Path] = []

    def save(df: pd.DataFrame, name: str, cols: Dict[str, str], index: bool = False) -> None:
        p = out_dir / name
        df = df.round({"share": 3, "growth": 2}) if not index else df
        df.rename(columns=cols).to_csv(p, index=index, encoding="utf-8-sig")
        files.append(p)

    s = summary(docs, recent_years)
    save(pd.DataFrame([{"項目": k, "値": v} for k, v in s.items()]), "summary.csv", {})
    incomplete = INCOMPLETE_YEARS if year_label == "出願年" else 0
    save(year_counts(docs, incomplete), "yearly.csv", {"year": year_label, "n": "件数", "cumulative": "累積",
                                            "applicants": "出願人の数", "joint": "共同出願の件数",
                                            "incomplete": "未公開分あり"})
    save(applicant_ranking(docs, recent_years), "applicants.csv",
         dict(common, applicant="出願人", n_first="筆頭の件数", joint="共同出願の件数", top_ipc="主なIPC（サブクラス）"))
    save(applicant_year_matrix(docs, top), "applicant_year.csv", {}, index=True)
    save(coapplicant_pairs(docs), "coapplicants.csv", {"applicant_a": "出願人A", "applicant_b": "出願人B",
                                                       "n": "件数", "first_year": "初出年", "last_year": "最新年"})
    if s["with_ipc"]:
        for level in ("section", "subclass", "maingroup"):
            save(ipc_counts(docs, level, recent_years), f"ipc_{level}.csv",
                 dict(common, code=f"IPC（{LEVEL_NAMES[level]}）", title="説明（IPC 2026.01）", section_name="セクション名"))
        save(_label_codes(ipc_year_matrix(docs, "subclass", top), axis=0), "ipc_year.csv", {}, index=True)
        save(_label_codes(applicant_ipc_matrix(docs, "subclass", top, top), axis=1), "applicant_ipc.csv", {}, index=True)
    st = status_counts(docs)
    if len(st):
        save(st, "status.csv", {"status": "法的状態", "n": "件数", "share": "構成比"})
    return files
