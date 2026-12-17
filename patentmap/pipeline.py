"""ベクトル化 → 2 次元の地図 → クラスタ → 命名 → 集計 の一連の処理。"""
from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .labeling import NOISE, ctfidf_terms, make_labels
from .textproc import PatentTokenizer, build_document_text


@dataclass
class MapConfig:
    """地図づくりの設定。"""

    method: str = "hdbscan"          # hdbscan / kmeans
    n_clusters: int = 15             # kmeans のときのクラスタ数
    min_cluster_size: int = 0        # hdbscan の最小クラスタ件数（0 なら件数から自動）
    embedder: str = "tfidf"          # tfidf / st:<sentence-transformers のモデル名>
    use_claims: bool = False         # 請求項も文に含めるか
    title_weight: int = 2            # 名称のくり返し回数
    n_neighbors: int = 15            # UMAP の近傍数（大きいほど全体の配置を重視）
    min_dist: float = 0.05           # UMAP の点の詰まり具合（小さいほど島がくっきり）
    svd_dim: int = 100               # TF-IDF を圧縮する次元
    seed: int = 42
    recent_years: int = 3            # 「直近」とみなす年数
    assign_noise: bool = False       # 未分類の点を最寄りのクラスタに入れるか
    cluster_selection: str = "auto"  # hdbscan の選び方 auto / eom / leaf
    label_terms: int = 3             # クラスタ名に使う語の数
    extra_stopwords: Set[str] = field(default_factory=set)


@dataclass
class MapResult:
    docs: pd.DataFrame                           # 文献ごと: x, y, cluster, cluster_label を追加
    clusters: pd.DataFrame                       # クラスタごとの集計
    terms: Dict[int, List[Tuple[str, float]]]    # クラスタごとの特徴語と点
    config: MapConfig


def _log(msg: str, logger: Optional[Callable[[str], None]]) -> None:
    if logger:
        logger(msg)


def embed_tfidf(token_lists: List[List[str]], svd_dim: int, seed: int) -> np.ndarray:
    """TF-IDF → SVD → 長さ 1 に正規化したベクトル。"""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize

    n = len(token_lists)
    min_df = 2 if n >= 50 else 1
    vec = TfidfVectorizer(analyzer=lambda x: x, min_df=min_df, max_df=0.5, sublinear_tf=True,
                          max_features=30000)
    try:
        X = vec.fit_transform(token_lists)
    except ValueError:  # max_df で語が残らないほど少ないとき
        vec = TfidfVectorizer(analyzer=lambda x: x, min_df=1, sublinear_tf=True)
        X = vec.fit_transform(token_lists)
    dim = max(2, min(svd_dim, X.shape[1] - 1, n - 1))
    Z = TruncatedSVD(n_components=dim, random_state=seed).fit_transform(X)
    return normalize(Z)


def embed_sentence_transformer(texts: List[str], model_name: str) -> np.ndarray:
    """sentence-transformers の文ベクトル（モデルが手元に無ければ取得が要る）。"""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return model.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)


def project_2d(vectors: np.ndarray, n_neighbors: int, min_dist: float, seed: int) -> np.ndarray:
    """UMAP で 2 次元に落とし、0〜100 の範囲に揃える。"""
    import umap

    n = vectors.shape[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reducer = umap.UMAP(n_components=2, n_neighbors=max(2, min(n_neighbors, n - 1)),
                            min_dist=min_dist, metric="cosine", random_state=seed)
        xy = reducer.fit_transform(vectors)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    return (xy - lo) / span * 100.0


def cluster_points(xy: np.ndarray, cfg: MapConfig) -> np.ndarray:
    """地図上の座標でクラスタを作る（地図の島とクラスタを一致させるため）。"""
    n = xy.shape[0]
    if cfg.method == "kmeans":
        from sklearn.cluster import KMeans

        k = max(2, min(cfg.n_clusters, n))
        return KMeans(n_clusters=k, n_init=10, random_state=cfg.seed).fit_predict(xy)

    # scikit-learn 1.3 以降に入っている HDBSCAN を使う（別の hdbscan パッケージは要らない）
    from sklearn.cluster import HDBSCAN

    mcs = cfg.min_cluster_size or max(8, n // 60)

    def run(method: str) -> np.ndarray:
        return HDBSCAN(min_cluster_size=mcs, min_samples=max(3, mcs // 3),
                       cluster_selection_method=method, copy=True).fit_predict(xy)

    if cfg.cluster_selection in ("eom", "leaf"):
        labels = run(cfg.cluster_selection)
    else:
        # 実データは島が地続きになりやすく、eom だと「ほぼ全部で 1 個」になることがある。
        # 最大クラスタが半分を超える、またはクラスタが 4 個未満なら leaf（細かい葉を取る）に切り替える。
        labels = run("eom")
        sizes = Counter(l for l in labels if l != NOISE)
        if len(sizes) < 4 or max(sizes.values(), default=n) > n * 0.5:
            labels = run("leaf")
    if cfg.assign_noise and (labels != NOISE).any():
        labels = _assign_noise(xy, labels)
    return labels


def _assign_noise(xy: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """未分類の点を、最も近いクラスタ所属の点のクラスタに入れる。"""
    from sklearn.neighbors import NearestNeighbors

    mask = labels != NOISE
    nn = NearestNeighbors(n_neighbors=1).fit(xy[mask])
    _, idx = nn.kneighbors(xy[~mask])
    out = labels.copy()
    out[~mask] = labels[mask][idx[:, 0]]
    return out


def relabel_by_size(labels: np.ndarray) -> np.ndarray:
    """件数の多い順に 0, 1, 2 … と振り直す（未分類 -1 はそのまま）。"""
    counts = Counter(l for l in labels if l != NOISE)
    order = {old: new for new, (old, _) in enumerate(counts.most_common())}
    return np.array([order.get(l, NOISE) for l in labels])


def summarize(docs: pd.DataFrame, terms: Dict[int, List[Tuple[str, float]]], names: Dict[int, str],
              recent_years: int) -> pd.DataFrame:
    """クラスタごとの件数・特徴語・主な出願人・直近比率・代表文献をまとめる。"""
    years = docs["year"].dropna()
    max_year = int(years.max()) if len(years) else None
    rows = []
    for lab in sorted(set(docs["cluster"])):
        sub = docs[docs["cluster"] == lab]
        cx, cy = float(sub["x"].median()), float(sub["y"].median())
        dist = (sub["x"] - cx) ** 2 + (sub["y"] - cy) ** 2
        reps = sub.loc[dist.nsmallest(3).index, "title"].tolist()
        yrs = sub["year"].dropna()
        recent = prev = None
        if max_year is not None and len(yrs):
            recent = int(((yrs > max_year - recent_years) & (yrs <= max_year)).sum())
            prev = int(((yrs > max_year - 2 * recent_years) & (yrs <= max_year - recent_years)).sum())
        apps = [a for a in sub["applicant_first"] if a]
        rows.append({
            "cluster": int(lab),
            "name": names.get(lab, "未分類") if lab != NOISE else "未分類",
            "n": int(len(sub)),
            "share": len(sub) / len(docs),
            "terms": "、".join(t for t, _ in terms.get(lab, [])[:10]),
            "top_applicants": "、".join(f"{a}({c})" for a, c in Counter(apps).most_common(3)),
            "median_year": float(yrs.median()) if len(yrs) else None,
            "recent_n": recent,
            "prev_n": prev,
            "recent_share": (recent / len(yrs)) if (recent is not None and len(yrs)) else None,
            "growth": (recent / prev) if (recent is not None and prev) else None,
            "cx": cx,
            "cy": cy,
            "representatives": " ／ ".join(reps),
        })
    df = pd.DataFrame(rows)
    return df.sort_values(["cluster"], key=lambda s: s.where(s >= 0, 10 ** 9)).reset_index(drop=True)


def build_map(docs: pd.DataFrame, cfg: Optional[MapConfig] = None,
              logger: Optional[Callable[[str], None]] = print) -> MapResult:
    """標準化済みの文献データから、地図・クラスタ・集計を作る。"""
    cfg = cfg or MapConfig()
    if len(docs) < 10:
        raise ValueError(f"文献が {len(docs)} 件しかありません。10 件以上必要です。")
    docs = docs.copy().reset_index(drop=True)

    texts = [
        build_document_text(t, a, c if cfg.use_claims else "", cfg.title_weight)
        for t, a, c in zip(docs["title"], docs["abstract"], docs["claims"])
    ]
    _log(f"[1/5] 語を取り出しています（{len(texts)} 件）", logger)
    tok = PatentTokenizer(extra_stopwords=cfg.extra_stopwords)
    token_lists = [tok.tokenize(t) for t in texts]

    _log(f"[2/5] ベクトル化（{cfg.embedder}）", logger)
    if cfg.embedder.startswith("st:"):
        vectors = embed_sentence_transformer(texts, cfg.embedder[3:])
    else:
        vectors = embed_tfidf(token_lists, cfg.svd_dim, cfg.seed)

    _log("[3/5] 2 次元の地図を作っています（UMAP）", logger)
    xy = project_2d(vectors, cfg.n_neighbors, cfg.min_dist, cfg.seed)
    docs["x"], docs["y"] = xy[:, 0], xy[:, 1]

    _log(f"[4/5] クラスタリング（{cfg.method}）", logger)
    labels = relabel_by_size(cluster_points(xy, cfg))
    docs["cluster"] = labels

    _log("[5/5] クラスタの命名と集計", logger)
    terms = ctfidf_terms(token_lists, labels)
    names = make_labels(terms, cfg.label_terms)
    docs["cluster_name"] = [names.get(l, "未分類") for l in labels]
    clusters = summarize(docs, terms, names, cfg.recent_years)
    n_noise = int((labels == NOISE).sum())
    _log(f"      クラスタ {len(names)} 個、未分類 {n_noise} 件（{n_noise / len(docs):.0%}）", logger)
    return MapResult(docs=docs, clusters=clusters, terms=terms, config=cfg)
