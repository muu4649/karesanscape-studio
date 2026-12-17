"""特許文の語の取り出し（janome による形態素解析と複合語の結合）。"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

# 特許文に共通して出るが、技術の中身を表さない語
PATENT_STOPWORDS: Set[str] = {
    "本発明", "発明", "提供", "課題", "解決", "手段", "方法", "装置", "システム", "前記",
    "構成", "実施", "形態", "実施形態", "実施例", "目的", "効果", "場合", "複数", "所定",
    "対象", "当該", "上記", "以下", "以上", "一方", "他方", "機能", "処理", "情報", "制御",
    "データ", "選択図", "可能", "必要", "利用", "使用", "技術", "特徴", "結果", "こと", "もの",
    "ため", "よう", "それぞれ", "各種", "少なくとも", "記憶媒体", "プログラム", "コンピュータ",
    "サーバ", "端末装置", "情報処理装置", "情報処理方法", "情報処理システム", "制御装置",
    "制御方法", "取得", "出力", "入力", "生成", "特定", "判定", "決定", "実行", "設定", "送信",
    "受信", "管理", "表示", "記憶", "算出", "検出", "変更", "提示", "第", "部", "時", "際", "等",
    "ユーザ", "利用者", "前記ユーザ", "システム全体", "改善", "向上", "低減", "実現",
    # 請求項の構成要素名（「〜部」）と、どの技術にも出る動作語
    "取得部", "制御部", "処理部", "記憶部", "判定部", "出力部", "送信部", "受信部", "生成部",
    "設定部", "表示部", "算出部", "検出部", "決定部", "特定部", "管理部", "通信部", "入力部",
    "対応", "要求", "状態", "通知", "識別", "情報処理", "所定時間", "場所",
}

# 複合語に入れる名詞の細分類
_NOUN_HEAD = {"一般", "固有名詞", "サ変接続", "形容動詞語幹"}
_NOUN_TAIL = {"接尾"}  # 「送信部」「制御器」の「部」「器」は前の名詞にだけ付ける
_ASCII_TERM = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-\.]*[A-Za-z][A-Za-z0-9\-]*|[A-Za-z]{2,}")
_ONLY_SYMBOL = re.compile(r"^[\W\d_]+$")
_ASCII_STOPWORDS = {"OF", "THE", "AND", "FOR", "TO", "IN", "ON", "BY", "WITH"}
_DEMONSTRATIVE_PREFIX = ("前記", "当該", "上記", "該")


def normalize_text(text: str) -> str:
    """全角英数を半角にし、括弧書きの符号（例: 「端末（10）」の 10）を消す。"""
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[\(（]\s*[0-9A-Za-z,、\-\s]{1,12}\s*[\)）]", " ", s)
    return s


def load_stopwords(path: Optional[Path]) -> Set[str]:
    """1 行 1 語のファイルから追加の不要語を読む（# で始まる行は注釈）。"""
    if not path:
        return set()
    words = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        w = line.strip()
        if w and not w.startswith("#"):
            words.add(unicodedata.normalize("NFKC", w))
    return words


class PatentTokenizer:
    """特許文から語（複合語・英字語）を取り出す。

    例: 「無線基地局が端末へビームを送信する」 → ["無線基地局", "無線", "基地局", "端末", "ビーム"]
    複合語に加えて、2 文字以上の構成語も返す（TF-IDF の疎らさを和らげるため）。
    """

    def __init__(self, extra_stopwords: Optional[Iterable[str]] = None, emit_parts: bool = True):
        from janome.tokenizer import Tokenizer

        self._tok = Tokenizer()
        self.stopwords = set(PATENT_STOPWORDS) | set(extra_stopwords or [])
        self.emit_parts = emit_parts

    def _keep(self, word: str) -> bool:
        if len(word) < 2 or word in self.stopwords or word in _ASCII_STOPWORDS:
            return False
        if word.startswith(_DEMONSTRATIVE_PREFIX) or word.endswith("手順"):
            return False  # 「前記判断手段」「取得手順」のような請求項の言い回し
        if _ONLY_SYMBOL.match(word):
            return False
        return True

    def tokenize(self, text: str) -> List[str]:
        """語の一覧（複合語と、2 文字以上の構成語）。"""
        out: List[str] = []
        for compound, parts, _ in self.tokenize_structured(text):
            if self._keep(compound):
                out.append(compound)
            if self.emit_parts and len(parts) > 1:
                out.extend(p for p in parts if self._keep(p))
        return out

    def tokenize_structured(self, text: str) -> List[Tuple[str, List[str], List[str]]]:
        """複合語ごとに (複合語, 構成語の並び, 構成語の品詞細分類の並び) を返す（語の取捨は呼び出し側で行う）。

        例: 「小型無線基地局」 → ("小型無線基地局", ["小型", "無線", "基地局"], ["一般", "一般", "一般"])
        英字の語は ("LTE", ["LTE"], ["英字"]) の形で返す。オントロジー（上位語・下位語）の組み立てに使う。
        """
        s = normalize_text(text)
        out: List[Tuple[str, List[str], List[str]]] = []

        # 英字を含む語（5G, LTE, IoT, HAPS など）は先に取り出す
        for m in _ASCII_TERM.finditer(s):
            w = m.group(0).upper() if len(m.group(0)) <= 5 else m.group(0).lower()
            out.append((w, [w], ["英字"]))
        s = _ASCII_TERM.sub(" ", s)

        buf: List[str] = []
        pos_buf: List[str] = []

        def flush():
            if buf:
                out.append(("".join(buf), list(buf), list(pos_buf)))
            buf.clear()
            pos_buf.clear()

        for token in self._tok.tokenize(s):
            pos = token.part_of_speech.split(",")
            surface = token.surface
            if pos[0] == "名詞" and pos[1] in _NOUN_HEAD:
                buf.append(surface)
                pos_buf.append(pos[1])
            elif pos[0] == "名詞" and pos[1] in _NOUN_TAIL and buf:
                buf[-1] += surface  # 「基地」+「局」→「基地局」を 1 つの構成語にする
                pos_buf[-1] = "一般"  # 接尾が付くと物を表す語になる（「送信」+「部」→「送信部」）
            elif pos[0] == "接頭詞" and pos[1] == "名詞接続":
                flush()
                buf.append(surface)
                pos_buf.append("接頭")
            else:
                flush()
        flush()
        return out

    def keep(self, word: str) -> bool:
        """語を残すか（短すぎる語・不要語・記号だけの語・請求項の言い回しを除く）。"""
        return self._keep(word)


def build_document_text(title: str, abstract: str, claims: str = "", title_weight: int = 2) -> str:
    """ベクトル化に使う文を作る。名称は短いが要点なので、title_weight 回くり返して重みを上げる。"""
    parts = [title] * max(1, title_weight) + [abstract]
    if claims:
        parts.append(claims)
    return "。".join(p for p in parts if p)
