"""MS-4（雀魂上的牌运修正）测试的公共设置。

NUMBA_CACHE_DIR 必须在导入任何 numba 代码之前设好，并且落在 ~/riichiskill/ms/runs/ms4/ 之下（不许落在天凤缓存目录或项目文件夹里）。
读真实数据的测试在对应的产出文件不存在时跳过（它们检查的是 run 里算出的导出表、分片、网络文件）；
需要显卡的测试在没有显卡时跳过。测试里不碰 accounts.parquet，不出现任何昵称。
"""
from __future__ import annotations

import os
import pathlib
import sys

import pytest

RUN = pathlib.Path(os.path.expanduser("~/riichiskill/ms/runs/ms4"))
if "NUMBA_CACHE_DIR" not in os.environ:
    os.environ["NUMBA_CACHE_DIR"] = str(RUN / "numba_cache")
os.environ.setdefault("HYPOTHESIS_STORAGE_DIRECTORY", str(RUN / "hypo"))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SCRIPTS = PROJECT / "scripts" / "ms" / "luck"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import riichiskill.ms.replay  # noqa: E402,F401  (先设好 NUMBA_CACHE_DIR 的检查)
from riichiskill.ms.luck import common as C  # noqa: E402

ROOM_YEARS = C.ROOM_YEARS


def have_gpu() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


needs_gpu = pytest.mark.skipif(not have_gpu(), reason="没有显卡")


def export_path(tag: str, room: str, year: int) -> pathlib.Path:
    return C.RUN / "corrections" / f"{tag}_{room}_{year}.parquet"


@pytest.fixture(scope="session")
def a0_exports():
    """A0 的导出表路径 {(房间, 年份): 路径}；一个也没有就跳过。"""
    d = {ry: export_path("A0", *ry) for ry in ROOM_YEARS if export_path("A0", *ry).exists()}
    if not d:
        pytest.skip("没有 A0 的导出表（先跑 20_export.py）")
    return d


@pytest.fixture(scope="session", params=["A0", "A1"])
def exports(request):
    """A0（天凤的网络原样）与 A1（交叉拟合的微调网络 + 素点列）的导出表路径 {(房间, 年份): 路径}；某个标签一个也没有就跳过。"""
    d = {ry: export_path(request.param, *ry) for ry in ROOM_YEARS if export_path(request.param, *ry).exists()}
    if not d:
        pytest.skip(f"没有 {request.param} 的导出表")
    return d


def load_script(name: str):
    """按文件名导入 scripts/ms/luck/<name>.py（文件名以数字开头，不能直接 import）。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location("ms4_script_" + name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: 要跑显卡与内核的长测试（天凤复现等），平时可用 -m 'not slow' 跳过")
