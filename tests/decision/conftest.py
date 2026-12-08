"""DEC-1 测试的公共设置：把本目录放进 sys.path（引用 ref_kernel），重放缓存不在本机时相关测试跳过。"""
from __future__ import annotations

import os
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HOME = os.path.expanduser("~/riichiskill")
HAVE_DATA = all(os.path.isdir(os.path.join(HOME, d)) for d in ("replay", "feats", "catalog"))
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="本机没有重放缓存 / feats / 目录库")
