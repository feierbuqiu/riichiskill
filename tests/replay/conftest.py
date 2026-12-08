"""牌谱重放测试的公共设置。

helper 模块叫 replay_ref（纯 Python 参考实现）、replay_gen（随机合法对局生成器）、replay_cmp（比对工具），
名字带前缀，避免与别的模块的测试辅助文件重名。
"""
from __future__ import annotations

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


@pytest.fixture(scope="session")
def ws():
    from riichiskill.replay import api
    return api.default_workspace()
