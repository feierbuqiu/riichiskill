"""MS-5（玉之间旧格式对局上的牌运修正）测试的公共设置。

NUMBA_CACHE_DIR 必须在导入任何 numba 代码之前设好，并且落在 ~/riichiskill/ms/runs/ms5/ 之下（不许落在项目文件夹里）。
读真实数据的测试在对应的产出文件不存在时跳过；需要显卡的测试在没有显卡时跳过。测试里不碰 accounts.parquet，不出现任何昵称或账号编号。
"""
from __future__ import annotations

import os
import pathlib
import sys

import pytest

RUN = pathlib.Path(os.path.expanduser("~/riichiskill/ms/runs/ms5"))
if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = str(RUN / "numba_cache")
os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY", str(RUN / "hypo"))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SCRIPTS = PROJECT / "scripts" / "ms" / "luck5"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import riichiskill.ms.replay  # noqa: E402,F401  (先设好 NUMBA_CACHE_DIR 的检查)
from riichiskill.ms.luck import b5common as C  # noqa: E402


def have_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


needs_gpu = pytest.mark.skipif(not have_gpu(), reason="没有显卡")


def load_script(name: str):
    """按文件名导入 scripts/ms/luck5/<name>.py（文件名以数字开头，不能直接 import）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ms5_script_" + name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: 要跑显卡与内核的长测试，平时可用 -m 'not slow' 跳过")


def shards(tag: str) -> list:
    import glob
    return sorted(f for f in glob.glob(str(C.RUN / "apply" / f"{tag}_*_s*.npz")) if ".tmp" not in f)
