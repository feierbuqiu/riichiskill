"""雀魂牌谱的重放（MS-2）：把天凤那套重放管线（riichiskill.replay）搬到雀魂玉之间、王座之间 2019–2024 年的包上。

这个目录只做薄薄的一层：读包（pack）、清点事件类型与键（scan）、按包重放核对并写缓存（run）、朴素重放（naive）。
解析器和引擎直接用 riichiskill.replay 里的，不改。

注意：必须在导入 riichiskill.replay 之前设好 NUMBA_CACHE_DIR，否则 riichiskill.replay 的 __init__ 会把编译缓存
默认放进天凤缓存目录（只读区域）。本文件在被导入时先设好。
"""
import os as _os

_DEFAULT_NUMBA = _os.path.expanduser("~/riichiskill/ms/runs/ms2/.numba_cache")
_os.environ.setdefault("NUMBA_CACHE_DIR", _DEFAULT_NUMBA)
