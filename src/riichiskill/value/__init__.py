"""名次预测器 G（小局边界）：输入“一局刚结束”的状态，输出终局名次的 24 种排列的概率。

接口见 riichiskill.value.grp（load_grp、make_states）；排列编号规则见 riichiskill.value.perms。
"""
from .features import STATE_COLS, make_states
from .grp import GRP, load_grp
from .perms import PERMS, expected_rank, seat_rank_probs, terminal_probs

__all__ = ["GRP", "load_grp", "make_states", "STATE_COLS", "PERMS", "seat_rank_probs", "terminal_probs",
           "expected_rank"]
