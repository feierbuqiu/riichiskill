"""牌谱重放：解析、状态机、随机节点抽取、校准统计与缓存（CORE-1 / ETL-2）。"""
import os as _os

# Numba 的编译缓存放进 WSL 自己的文件系统，不写进项目文件夹（也避开跨系统的慢速盘）
_os.environ.setdefault("NUMBA_CACHE_DIR", _os.path.expanduser("~/riichiskill/replay/.numba_cache"))
