"""地図とダッシュボードの HTML を状態ごとに撮影し、docs/patentmap/img/ に PNG で保存する（headless Chrome を使う）。

使い方: python3 -m patentmap sample/sample_patents.csv -o out --title "サンプル: 通信分野の特許（架空 900 件）"
        python3 docs/patentmap/tools/capture_ui.py [地図の HTML] [ダッシュボードの HTML]
        既定: out/patent_map.html と out/dashboard.html（架空のサンプル 900 件）
状態ごとに、HTML の末尾へ操作の JavaScript を足したコピーを一時フォルダに作って撮る。
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IMG = ROOT / "docs" / "patentmap" / "img"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# 状態名 → 読み込み後に実行する JavaScript（地図の中の関数・状態 st を直接呼ぶ）
STATES = {
    "01_overview": "",
    "02_cluster_selected": "selectCluster(3);",
    "03_keyword": '$("q").value="基地局"; st.q=["基地局"]; render(true);',
    "04_year_filter": 'st.y0=2019; st.y1=2026; $("y0").value=2019; $("y1").value=2026; render(true);',
    "05_color_year": 'st.colorBy="year"; $("colorBy").value="year"; render(true);',
    "06_growth_sort_doc": ('document.querySelectorAll(".tabs button").forEach(x=>x.classList.remove("on"));'
                           'document.querySelector(\'.tabs button[data-sort="growth"]\').classList.add("on");'
                           'st.sort="growth"; render(true);'
                           'showDoc(D.c.findIndex(c=>c===5));'),
}

# ダッシュボード: 状態名 → (JavaScript, 窓の高さ, 倍率)。全体図は縦に長く撮る
DASH_STATES = {
    "11_dashboard_top": ("", 1000, 1.5),
    "12_dashboard_full": ("", 4150, 1.0),
    "13_dashboard_filtered": ('st.app = "テスト電機"; st.ipc = "H04B"; sync(); render();', 1000, 1.5),
}


def shoot(src: str, states: dict, tmp_dir: Path) -> None:
    """src の HTML を、states の状態ごとに撮る。"""
    for name, spec in states.items():
        js, height, scale = spec if isinstance(spec, tuple) else (spec, 1000, 1.5)
        page = tmp_dir / f"{name}.html"
        page.write_text(src.replace("</body>", f"<script>setTimeout(()=>{{{js}}},300);</script></body>", 1),
                        encoding="utf-8")
        png = IMG / f"{name}.png"
        subprocess.run([CHROME, "--headless=new", "--hide-scrollbars", "--use-angle=swiftshader",
                        "--enable-unsafe-swiftshader", f"--user-data-dir={tmp_dir / 'profile'}",
                        f"--window-size=1600,{height}", f"--force-device-scale-factor={scale}",
                        "--virtual-time-budget=8000", f"--screenshot={png}", page.as_uri()],
                       check=True, capture_output=True, timeout=180)
        print(f"{png.name}: {png.stat().st_size // 1024} KB")


def main() -> None:
    map_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out" / "patent_map.html"
    dash_path = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out" / "dashboard.html"
    IMG.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        shoot(map_path.read_text(encoding="utf-8"), STATES, Path(tmp))
        if dash_path.exists():
            shoot(dash_path.read_text(encoding="utf-8"), DASH_STATES, Path(tmp))
        else:
            print(f"{dash_path} が無いので、ダッシュボードは撮りません")


if __name__ == "__main__":
    main()
