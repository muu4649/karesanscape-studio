"""patentmap: 特許の俯瞰マップ（クラスタリングと可視化）と統計ダッシュボードのツール。"""
from .dashboard import write_dashboard
from .loader import load_patents, standardize
from .pipeline import MapConfig, MapResult, build_map
from .stats import prepare, write_stats
from .visualize import write_html

__all__ = ["load_patents", "standardize", "MapConfig", "MapResult", "build_map", "write_html",
           "prepare", "write_stats", "write_dashboard"]
__version__ = "0.3.1"
