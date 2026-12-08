"""牌山重建（任务 CORE-6）：由天凤牌谱里的洗牌种子重建每一局 136 枚牌的完整顺序。

算法（用 2009–2024 年全部带种子的牌谱逐枚自证，细节见 kernels.py 与 docs 之外的报告）：
    1. 种子：base64 格式为 624 个小端 32 位整数，早期十六进制格式为 32 个 32 位整数；用 MT19937 的 init_by_array 初始化。
    2. 每局（每个 INIT 标签，含连庄与流局）从同一个 MT 流里顺次取 288 个 32 位数，分成 9 块（每块 32 个数，按小端字节），
       每块做 SHA-512，摘要按小端读成 16 个 32 位数，共 144 个数 rnd。
    3. 牌山 w = [0..135]；对 i = 0..134：j = i + rnd[i] % (136 − i)，交换 w[i] 与 w[j]。
    4. 骰子 = (rnd[135] % 6, rnd[136] % 6)。
    5. 发牌从最高下标往下：亲家得 w[135..132]，下一家 w[131..128]……每家三轮四枚、最后每家一枚；
       之后的摸牌依次是 w[83]、w[82]……；王牌是 w[0..13]，宝牌、里宝、岭上牌的位置见 layout.py。

Numba 的编译缓存放进 ~/riichiskill/wall/.numba_cache。
"""
import os as _os

_os.environ.setdefault("NUMBA_CACHE_DIR", _os.path.expanduser("~/riichiskill/wall/.numba_cache"))
_os.makedirs(_os.environ["NUMBA_CACHE_DIR"], exist_ok=True)

from .layout import (DEAL_POS, FMT_B64, FMT_HEX32, LAYOUTS, LIVE_FIRST, Layout, hand_positions,  # noqa: E402
                     live_position)
from .api import (SeedError, parse_seed_attr, rebuild_kyoku, rebuild_walls, walls_from_key)  # noqa: E402

__all__ = [
    "DEAL_POS", "FMT_B64", "FMT_HEX32", "LAYOUTS", "LIVE_FIRST", "Layout", "SeedError", "hand_positions",
    "live_position", "parse_seed_attr", "rebuild_kyoku", "rebuild_walls", "walls_from_key",
]
