"""DEC-2：逐手评价（决策层第三级）与新的评价办法（雀魂一侧：账号层、推断、评价）。

这个目录只放 DEC-2 自己的代码：天凤那套（riichiskill.replay、riichiskill.feats、riichiskill.hand、riichiskill.luck2）、
MS-3 的 riichiskill.ms.decision、MS-4 的 riichiskill.ms.luck、雀魂的重放缓存与目录库都只读，需要不同行为就在这里包一层或另写。

注意：必须在导入 riichiskill.replay、riichiskill.feats 之前设好 NUMBA_CACHE_DIR，否则它们的 __init__ 会把编译缓存默认放进
天凤一侧的目录（只读区域）。本文件在被导入时先设好（默认放进 DEC-2 自己的运行目录）。
"""
import os as _os

_DEFAULT_NUMBA = _os.path.expanduser("~/riichiskill/ms/runs/dec2/numba_cache")
_os.environ.setdefault("NUMBA_CACHE_DIR", _DEFAULT_NUMBA)
