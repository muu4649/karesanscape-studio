"""クラスタの命名（c-TF-IDF）。

クラスタ内の多くの文献に出て、他のクラスタには少ない語ほど高い点になる。
score(t, c) = df(t, c) / n_c × log(1 + A / df(t))
  df(t, c): クラスタ c で語 t を含む文献数、n_c: クラスタ c の文献数、
  df(t): 全体で語 t を含む文献数、A: クラスタあたりの平均文献数
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Sequence, Tuple

NOISE = -1


def ctfidf_terms(token_lists: Sequence[Sequence[str]], labels: Sequence[int], top_n: int = 10,
                 min_df: int = 2) -> Dict[int, List[Tuple[str, float]]]:
    """クラスタごとに、特徴を表す語と点を上位 top_n 件返す（未分類 -1 は除く）。"""
    cluster_df: Dict[int, Counter] = {}
    cluster_n: Counter = Counter()
    global_df: Counter = Counter()
    for tokens, lab in zip(token_lists, labels):
        uniq = set(tokens)
        global_df.update(uniq)
        if lab == NOISE:
            continue
        cluster_df.setdefault(lab, Counter()).update(uniq)
        cluster_n[lab] += 1

    if not cluster_n:
        return {}
    avg = sum(cluster_n.values()) / len(cluster_n)
    result: Dict[int, List[Tuple[str, float]]] = {}
    for lab, counts in cluster_df.items():
        n_c = cluster_n[lab]
        scored = []
        for term, df_tc in counts.items():
            if global_df[term] < min_df and n_c >= min_df:
                continue
            score = (df_tc / n_c) * math.log(1 + avg / global_df[term])
            scored.append((term, score))
        scored.sort(key=lambda x: (-x[1], x[0]))
        result[lab] = scored[: top_n * 3]  # 重なりを除く前に多めに持つ
    return result


def pick_label_terms(scored: List[Tuple[str, float]], k: int = 3, prefer_ratio: float = 0.6) -> List[str]:
    """上位から語を選ぶ。

    - 語を含む長い語（加盟 → 加盟店）の点が prefer_ratio 倍以上あれば、長い語を使う（複合語のほうが意味が通る）。
    - 既に選んだ語と包含関係にある語（基地局 / 無線基地局）は飛ばす。
    """
    picked: List[str] = []
    pool = scored[:40]
    for term, score in scored:
        longer = [(t, s) for t, s in pool if t != term and term in t and s >= score * prefer_ratio]
        if longer:
            term = max(longer, key=lambda x: x[1])[0]
        if any(term in p or p in term for p in picked):
            continue
        picked.append(term)
        if len(picked) >= k:
            break
    return picked


def make_labels(terms: Dict[int, List[Tuple[str, float]]], k: int = 3) -> Dict[int, str]:
    """クラスタ番号 → 名前（例: 「基地局・ビーム・HAPS」）。"""
    return {lab: "・".join(pick_label_terms(sc, k)) or f"クラスタ{lab + 1}" for lab, sc in terms.items()}
