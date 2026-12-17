"""処理の流れ図（Python 側の 7 段階と、ブラウザ側の描画）を PNG で描く。

使い方: python3 docs/tools/draw_pipeline.py
"""
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

IMG = Path(__file__).resolve().parents[1] / "img"
FONT_B = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
FONT_R = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"

INK, MUTED, LINE = (30, 41, 59), (100, 116, 139), (203, 213, 225)
PY_FILL, PY_EDGE = (240, 249, 255), (56, 189, 248)
JS_FILL, JS_EDGE = (240, 253, 244), (74, 222, 128)
OUT_FILL, OUT_EDGE = (255, 247, 237), (251, 146, 60)

# (題, モジュール, 本文の行)
PY_STAGES: List[Tuple[str, str, List[str]]] = [
    ("1 読み込み", "loader.py", ["CSV / TSV / Excel", "文字コード自動判定", "列名を自動で対応", "年・筆頭出願人を作る", "重複番号を除く"]),
    ("2 語の抽出", "textproc.py", ["janome で名詞", "連続名詞→複合語", "構成語も残す", "不要語・請求項の", "言い回しを除く"]),
    ("3 ベクトル化", "pipeline.py", ["TF-IDF", "（sublinear, min_df 2,", "max_df 0.5）", "→ SVD 100 次元", "→ 長さ 1 に正規化"]),
    ("4 地図化", "pipeline.py", ["UMAP 2 次元", "cosine, 近傍 15,", "min_dist 0.05", "0〜100 に揃える", "seed 42 で固定"]),
    ("5 クラスタ", "pipeline.py", ["HDBSCAN（地図上）", "最小件数 max(8, n/60)", "粗すぎれば leaf に", "切り替える", "外れは「未分類」"]),
    ("6 命名・集計", "labeling.py", ["c-TF-IDF の上位語", "複合語を優先し", "包含する語は除く", "直近 3 年の比率・伸び", "代表文献 3 件"]),
]
OUTS: List[Tuple[str, str]] = [
    ("patent_map.html", "地図（1 ファイル、オフライン可）"),
    ("clusters.csv", "クラスタごとの集計"),
    ("documents.csv", "文献ごとの座標とクラスタ"),
]
JS_STAGES: List[Tuple[str, List[str]]] = [
    ("埋め込みデータ", ["座標・クラスタ・年", "名称 120 字・要約 400 字", "クラスタの集計"]),
    ("絞り込み", ["出願年の範囲", "未分類の表示", "キーワード（AND）"]),
    ("地形を計算", ["ガウス核の密度", "120×120 の格子", "絞った文献だけで"]),
    ("描画", ["等高線＋点（WebGL）", "ラベルは重ならない", "位置へずらす"]),
    ("一覧・詳細", ["件数・伸び・直近比率", "年ごとの件数の棒", "表示中の CSV 保存"]),
]


def main() -> None:
    W, H = 2400, 1010
    im = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f_h = ImageFont.truetype(FONT_B, 34)
    f_t = ImageFont.truetype(FONT_B, 28)
    f_m = ImageFont.truetype(FONT_R, 21)
    f_b = ImageFont.truetype(FONT_R, 23)

    def arrow(x0: int, y0: int, x1: int, y1: int) -> None:
        d.line((x0, y0, x1, y1), fill=MUTED, width=4)
        if x1 > x0:
            d.polygon([(x1, y1), (x1 - 14, y1 - 9), (x1 - 14, y1 + 9)], fill=MUTED)
        else:
            d.polygon([(x1, y1), (x1 - 9, y1 - 14), (x1 + 9, y1 - 14)], fill=MUTED)

    # Python 側
    d.text((40, 28), "Python 側（python -m patentmap 入力.csv）", font=f_h, fill=INK)
    bw, gap, top, bh = 280, 40, 100, 330
    x = 40
    for i, (title, mod, lines) in enumerate(PY_STAGES):
        d.rounded_rectangle((x, top, x + bw, top + bh), radius=14, fill=PY_FILL, outline=PY_EDGE, width=3)
        d.text((x + 20, top + 18), title, font=f_t, fill=INK)
        d.text((x + 20, top + 60), mod, font=f_m, fill=MUTED)
        d.line((x + 20, top + 96, x + bw - 20, top + 96), fill=LINE, width=2)
        for k, ln in enumerate(lines):
            d.text((x + 20, top + 112 + k * 40), ln, font=f_b, fill=INK)
        if i < len(PY_STAGES) - 1:
            arrow(x + bw + 6, top + bh // 2, x + bw + gap - 6, top + bh // 2)
        x += bw + gap
    # 出力
    ox = x
    arrow(ox - gap + 6, top + bh // 2, ox - 6, top + bh // 2)
    ow = W - 40 - ox
    d.text((ox, top - 2), "7 出力（cli.py / visualize.py）", font=f_m, fill=MUTED)
    for k, (name, desc) in enumerate(OUTS):
        y = top + 30 + k * 102
        d.rounded_rectangle((ox, y, ox + ow, y + 88), radius=12, fill=OUT_FILL, outline=OUT_EDGE, width=3)
        d.text((ox + 18, y + 12), name, font=f_t, fill=INK)
        d.text((ox + 18, y + 52), desc, font=f_m, fill=MUTED)

    # ブラウザ側
    y2 = 560
    d.line((40, y2 - 40, W - 40, y2 - 40), fill=LINE, width=2)
    d.text((40, y2), "ブラウザ側（patent_map.html を開いてからの処理。操作のたびに「絞り込み」から描き直す）", font=f_h, fill=INK)
    jw, jgap, jtop, jh = 400, 70, y2 + 80, 250
    x = 40
    for i, (title, lines) in enumerate(JS_STAGES):
        d.rounded_rectangle((x, jtop, x + jw, jtop + jh), radius=14, fill=JS_FILL, outline=JS_EDGE, width=3)
        d.text((x + 22, jtop + 20), title, font=f_t, fill=INK)
        d.line((x + 22, jtop + 66, x + jw - 22, jtop + 66), fill=LINE, width=2)
        for k, ln in enumerate(lines):
            d.text((x + 22, jtop + 84 + k * 42), ln, font=f_b, fill=INK)
        if i < len(JS_STAGES) - 1:
            arrow(x + jw + 8, jtop + jh // 2, x + jw + jgap - 8, jtop + jh // 2)
        x += jw + jgap
    # 戻りの矢印（操作 → 絞り込み）
    lx0, lx1 = 40 + (jw + jgap) * 1 + jw // 2, 40 + (jw + jgap) * 4 + jw // 2
    ly = jtop + jh + 50
    d.line((lx1, jtop + jh + 6, lx1, ly), fill=MUTED, width=4)
    d.line((lx1, ly, lx0, ly), fill=MUTED, width=4)
    d.line((lx0, ly, lx0, jtop + jh + 20), fill=MUTED, width=4)
    d.polygon([(lx0, jtop + jh + 6), (lx0 - 9, jtop + jh + 20), (lx0 + 9, jtop + jh + 20)], fill=MUTED)
    d.text(((lx0 + lx1) // 2 - 330, ly + 10), "年・キーワード・色分け・表示の切替・クラスタの選択を変えるたび", font=f_b, fill=MUTED)

    im.save(IMG / "pipeline.png", optimize=True)
    print(IMG / "pipeline.png", im.size)


if __name__ == "__main__":
    main()
