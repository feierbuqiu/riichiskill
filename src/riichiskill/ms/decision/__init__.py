"""雀魂的派生特征、座位级打法计数表、从打法读实力的试验（MS-3）。

这个目录只放 MS-3 自己的代码：天凤那套（riichiskill.feats、riichiskill.decision、riichiskill.replay）和雀魂的重放缓存、目录库
都只读，需要不同行为就在这里包一层或另写。

注意：必须在导入 riichiskill.replay、riichiskill.feats 之前设好 NUMBA_CACHE_DIR，否则它们的 __init__ 会把编译缓存默认放进
天凤一侧的目录（只读区域）。本文件在被导入时先设好。
"""
import os as _os

_DEFAULT_NUMBA = _os.path.expanduser("~/riichiskill/ms/runs/ms3/numba_cache")
_os.environ.setdefault("NUMBA_CACHE_DIR", _DEFAULT_NUMBA)
