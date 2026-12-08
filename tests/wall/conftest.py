"""牌山重建测试的公共设置：辅助模块 wall_ref_impl（纯 Python 参考实现）放在同一目录，需要加进搜索路径。"""
from __future__ import annotations

import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
