"""派生特征（DATA-4 / ETL-4）：每个事件之后四家的向听数、有效进张、听牌面、振听标记与宝牌枚数。

* `YearFeats`（reader.py）：按年份、事件区间或半庄读取（内存映射）。
* `build.py`：从重放缓存（`~/riichiskill/replay/<年份>/`）生成 `~/riichiskill/feats/<年份>/`，按分片断点续跑。
* `kernel.py`：增量内核（Numba）；`reference.py`：与内核完全独立的“每个事件全部重算”参考实现。
* `checks.py`：验收用的逐小局扫描（和了者、立直者、分布直方图）；`probe.py`：荒牌流局时“听牌面的牌种自己持有四枚”的探查。
* 编码见 `consts.py` 开头。只处理 2009–2024 年，2025 年及以后是封存数据，由重放缓存的接口拒绝。
"""
import os as _os

# Numba 编译缓存放进 WSL 自己的文件系统，不写进项目文件夹
_os.environ.setdefault("NUMBA_CACHE_DIR", _os.path.expanduser("~/riichiskill/feats/.numba_cache"))

from .consts import FORMAT_VERSION  # noqa: E402,F401
from .reader import FEATS_ROOT, YearFeats, decode_words, unpack_mask  # noqa: E402,F401
