"""画面写真（02_cluster_selected.png）に番号と枠を付け、下に凡例を足した説明図を作る。

使い方: python3 docs/patentmap/tools/annotate_ui.py
"""
from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw, ImageFont

IMG = Path(__file__).resolve().parents[1] / "img"
FONT_B = "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"
FONT_R = "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc"
MARK = (255, 77, 109)

# (番号, 枠 (x0, y0, x1, y1), 番号の位置, 名前, 説明)  座標は 2400×1500 の画像上
PARTS: List[Tuple[int, Tuple[int, int, int, int], Tuple[int, int], str, str]] = [
    (1, (14, 16, 540, 90), (566, 52), "見出し", "題名と出典の注記"),
    (2, (1566, 10, 2382, 100), (1556, 128), "KPI", "文献数・表示中・クラスタ数・未分類率・出願年の範囲"),
    (3, (505, 632, 628, 714), (476, 690), "地形と点", "点が文献 1 件。淡い等高線は文献の密度"),
    (4, (480, 590, 656, 632), (455, 611), "クラスタ名", "番号＋短い名前。引き出し線で島の中心へ。クリックで選ぶ"),
    (5, (1828, 122, 2392, 342), (1796, 232), "絞り込み", "出願年の範囲とキーワード（AND）。一致件数を表示"),
    (6, (1828, 350, 2392, 516), (1796, 433), "表示", "色分け・地形のなめらかさ・表示の切替・リセット・CSV"),
    (7, (1818, 526, 2398, 578), (1796, 552), "並べ替え", "クラスタ一覧を件数・伸び・直近比率の順に"),
    (8, (1818, 582, 2398, 738), (1796, 660), "クラスタ一覧", "地図と同じ番号、件数の横棒、伸び、直近 3 年の比率"),
    (9, (1818, 742, 2398, 1390), (1796, 1066), "詳細", "件数の要約・年ごとの棒・特徴語・出願人・代表文献"),
    (10, (1818, 1390, 2398, 1496), (1796, 1443), "注意", "未公開分と、伸び・直近比率の集計範囲"),
]


def main() -> None:
    base = Image.open(IMG / "02_cluster_selected.png").convert("RGB")
    w, h = base.size
    legend_h = 330
    out = Image.new("RGB", (w, h + legend_h), (255, 255, 255))
    out.paste(base, (0, 0))
    d = ImageDraw.Draw(out)
    fb = ImageFont.truetype(FONT_B, 26)
    fl = ImageFont.truetype(FONT_B, 28)
    fr = ImageFont.truetype(FONT_R, 26)
    fs = ImageFont.truetype(FONT_B, 20)

    def badge(cx: int, cy: int, n: int) -> None:
        r = 21
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=MARK, outline=(255, 255, 255), width=2)
        t = str(n)
        f = fb if n < 10 else fs  # 2 桁は小さい字で丸に収める
        tw = d.textlength(t, font=f)
        d.text((cx - tw / 2, cy - (16 if n < 10 else 12)), t, font=f, fill=(255, 255, 255))

    for n, box, pos, _, _ in PARTS:
        d.rounded_rectangle(box, radius=6, outline=MARK, width=4)
        badge(*pos, n)

    # 凡例（2 列）
    d.line((0, h + 1, w, h + 1), fill=(203, 213, 225), width=2)
    col_w = w // 2
    for i, (n, _, _, name, desc) in enumerate(PARTS):
        col, row = divmod(i, 5)
        x, y = 40 + col * col_w, h + 34 + row * 58
        badge(x + 21, y + 18, n)
        d.text((x + 58, y), name, font=fl, fill=(31, 41, 55))
        d.text((x + 58 + 230, y + 2), desc, font=fr, fill=(75, 85, 99))
    out.save(IMG / "ui_annotated.png", optimize=True)
    print(IMG / "ui_annotated.png", out.size)


if __name__ == "__main__":
    main()
