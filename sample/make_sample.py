"""動作確認用の架空の特許データを作る（実在の文献・出願人ではない）。

通信事業者が出しそうな 10 の技術テーマから、名称と要約を組み合わせて作る。
テーマごとに出願の多い年をずらし、伸びている／減っているクラスタが地図に出るようにする。

    python sample/make_sample.py            # sample/sample_patents.csv（約 900 件）
    python sample/make_sample.py -n 3000    # 件数を変える
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

THEMES = [
    # (テーマの語, 出願の山の年, 件数の重み)
    (["基地局", "ビームフォーミング", "アンテナ素子", "5G", "ミリ波", "ビーム", "無線端末"], 2019, 1.3),
    (["成層圏", "飛行体", "HAPS", "上空基地局", "セル", "フィーダリンク", "地上局"], 2022, 1.0),
    (["衛星", "低軌道衛星", "衛星通信", "地上局", "ドップラー", "ハンドオーバ", "通信衛星"], 2023, 0.8),
    (["ネットワークスライス", "コアネットワーク", "仮想化", "スライス", "QoS", "経路", "トラフィック"], 2020, 1.0),
    (["決済", "ポイント", "加盟店", "QR", "電子マネー", "会員", "クーポン"], 2018, 1.1),
    (["対話", "音声認識", "言語モデル", "応答文", "発話", "生成AI", "質問"], 2024, 0.9),
    (["車両", "自動運転", "V2X", "走行", "路側機", "遠隔監視", "運行"], 2021, 0.9),
    (["位置情報", "測位", "GNSS", "補正情報", "人流", "滞在", "移動経路"], 2020, 0.8),
    (["蓄電池", "電力", "充電", "発電量", "電力需要", "電池", "給電"], 2022, 0.7),
    (["ロボット", "人型ロボット", "感情", "表情", "動作", "接客", "カメラ画像"], 2016, 0.8),
]
APPLICANTS = ["サンプル通信株式会社", "架空モバイル株式会社", "テスト電機株式会社", "ダミー研究所"]
PARTNERS = ["架空工業大学", "テスト電機株式会社", "ダミー研究所", "サンプル自動車株式会社"]
# テーマごとの IPC（この順に THEMES と対応。架空のデータ用に、テーマに近い分類を選んだもの）
THEME_IPC = [
    ["H04W 16/28", "H04B 7/06", "H01Q 3/26"],
    ["H04B 7/185", "H04W 84/06", "B64C 39/02"],
    ["H04B 7/185", "H04W 36/00", "H04B 7/19"],
    ["H04L 41/00", "H04W 28/24", "H04L 47/80"],
    ["G06Q 20/32", "G06Q 30/02", "G06Q 20/40"],
    ["G06F 40/35", "G10L 15/22", "G06N 3/08"],
    ["G08G 1/16", "H04W 4/40", "B60W 60/00"],
    ["G01S 19/40", "H04W 4/02", "G06Q 50/10"],
    ["H02J 7/00", "H01M 10/44", "H02J 3/00"],
    ["B25J 11/00", "B25J 13/08", "G06N 3/00"],
]
TITLE_TPL = ["{a}を用いた{b}の{c}", "{a}及び{b}に関する{c}", "{a}における{b}{c}"]
ABST_TPL = [
    "【課題】{a}において{b}を効率よく行う。【解決手段】{c}は、{a}から{d}を取得し、{e}に基づいて{b}を調整する。",
    "【課題】{b}の精度を高める。【解決手段】{a}と{d}とを対応づけ、{e}を推定する{c}を提供する。",
    "【課題】{a}の負荷を抑えつつ{b}を実現する。【解決手段】{d}の状態に応じて{e}を切り替える。",
]
KINDS = ["装置", "システム", "方法", "プログラム", "制御装置"]


def make(n: int, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    weights = [w for _, _, w in THEMES]
    rows = []
    for i in range(n):
        ti = rng.choices(range(len(THEMES)), weights=weights)[0]
        words, peak, _ = THEMES[ti]
        # たまに隣のテーマの語を混ぜる（境界のあいまいな文献を作る）
        mix = THEMES[(ti + 1) % len(THEMES)][0] if rng.random() < 0.15 else words
        w = rng.sample(words, 4) + [rng.choice(mix)]
        year = int(min(2025, max(2012, round(rng.gauss(peak, 2.2)))))
        ipcs = rng.sample(THEME_IPC[ti], rng.choice([1, 2, 2, 3]))
        applicant = rng.choices(APPLICANTS, weights=[6, 2, 1, 1])[0]
        if rng.random() < 0.12:  # 共同出願
            partner = rng.choice([p for p in PARTNERS if p != applicant])
            applicant = f"{applicant};{partner}"
        age = 2025 - year
        status = rng.choices(["登録", "審査中", "取下", "拒絶"],
                             weights=[5, 1, 1, 1] if age >= 4 else [1, 6, 0.3, 0.2])[0]
        rows.append({
            "公報番号": f"特開{year + 1}-{100000 + i:06d}",
            "発明の名称": rng.choice(TITLE_TPL).format(a=w[0], b=w[1], c=rng.choice(KINDS)),
            "要約": rng.choice(ABST_TPL).format(a=w[0], b=w[1], c=rng.choice(KINDS), d=w[2], e=w[3] + "と" + w[4]),
            "出願人": applicant,
            "出願日": f"{year}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}",
            "IPC": ";".join(ipcs),
            "法的状態": status,
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=900)
    ap.add_argument("-o", type=Path, default=Path(__file__).with_name("sample_patents.csv"))
    args = ap.parse_args()
    make(args.n).to_csv(args.o, index=False, encoding="utf-8-sig")
    print(f"{args.o} に {args.n} 件を書きました（架空のデータ）")


if __name__ == "__main__":
    main()
