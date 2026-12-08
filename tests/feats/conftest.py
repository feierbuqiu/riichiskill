"""派生特征（ETL-4）测试的公共设置。

合成对局的生成器与解析工具借用牌谱重放测试里的 replay_gen / replay_cmp（名字带前缀，不会重名）；
手工构造小局的工具在本目录的 feats_craft.py。
"""
from __future__ import annotations

import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPLAY_TESTS = HERE.parent / "replay"
for p in (HERE, REPLAY_TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


@pytest.fixture(scope="session")
def ws():
    from riichiskill.replay import api
    return api.default_workspace()
