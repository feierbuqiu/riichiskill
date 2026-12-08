"""外部审阅（2026-12-07）指出的三处实现问题的修正检验。

1. 庄家第一摸的时期只按对局日期判定（fine.era_of_game_id），不看任何一张牌；旧的整局判定（kyoku_eras）会随后面小局的牌改变前面小局的处理。
2. 配牌权重：指定牌是五、四副手牌里有同花色红黑不同的五时，整个配牌节点停用（apply.deal_ambiguous）。
   在三种可能的转换规则（并列随机取、赤五优先、普通五优先）下，其余节点的权重都是精确的条件概率：蒙特卡洛 z 接近 0。
3. 素点起家项只有一个入口（export.start_pts_means），四个座位合计为 0。
"""
import numpy as np
import pytest

from riichiskill.luck2 import feat as FT
from riichiskill.ms.luck import apply as A
from riichiskill.ms.luck import export as E
from riichiskill.ms.replay import fine as F


# ---------- 1. 时期按日期判定 ----------

def test_era_by_date_boundaries():
    assert F.era_of_game_id("230523_aaaa") == F.ERA_DESIGNATED
    assert F.era_of_game_id(b"230524_aaaa") == F.ERA_UNSURE
    assert F.era_of_game_id("230525_aaaa") == F.ERA_REAL
    assert F.era_of_game_id("190823_aaaa") == F.ERA_DESIGNATED
    assert F.era_of_game_id("260115_aaaa") == F.ERA_REAL
    assert F.era_of_game_id("240301_aaaa", fmt="B") == F.ERA_DESIGNATED
    e = F.eras_for_ids(["230523_x", "230524_x", "230525_x"], "A")
    assert e.dtype == np.int8 and e.tolist() == [0, 2, 1]


def test_old_format_tables_are_always_designated():
    """B 通道（旧格式）的对局表：不论日期，庄家第一摸一律是指定牌。曾经的漏洞：对局表按 A 通道的日期规则判定，2023-05-25 以后的旧格式对局被当成真实摸牌。"""
    from types import SimpleNamespace
    from riichiskill.ms.luck import data as D
    yc = SimpleNamespace(game_ids=["210101_x", "230524_x", "240601_x"])
    assert D.game_eras(yc, fmt="B").tolist() == [0, 0, 0]
    assert D.game_eras(yc).tolist() == [0, 2, 1]
    import inspect
    from riichiskill.ms.luck import b5data as BD
    assert 'game_eras(yc, fmt="B")' in inspect.getsource(BD.build_b_table)


def test_era_depends_on_no_tile():
    """审阅的反例：两份对局第一局完全相同、只改第二局的一张牌。新规则的输入只有对局编号与流格式，结果不可能随牌改变。"""
    import inspect
    params = list(inspect.signature(F.era_of_game_id).parameters)
    assert params == ["game_id", "fmt"]
    assert F.era_of_game_id("240101_same") == F.era_of_game_id("240101_same")


# ---------- 2. 赤五与普通五并列 ----------

def test_red_five_example_from_review_is_excluded():
    """审阅的例子：指定牌是赤五索，A 另含普通五索、B 不含五索。生产函数原来给 A、B 各 1/2（转换规则不同则应为 1/3），现在整个节点停用。"""
    RED5S, N5S = 36, 22
    filler = [0, 1, 2, 9, 10, 11, 18, 19, 20, 3, 12, 21]                 # 一二三万、一二三筒、一二三索、四万、四筒、四索
    A_hand = filler + [N5S]                                               # 含普通五索
    B_hand = filler + [3]                                                 # 不含五索（第 13 张是四万）
    C_hand = [27] * 3 + [28] * 3 + [29] * 3 + [30] * 3 + [31]             # 字牌：最大牌种大于五索，不能是庄家
    D_hand = [32] * 3 + [33] * 3 + [31] * 3 + [30] + [29] + [28] + [27]
    hands = np.array([[A_hand, B_hand, C_hand, D_hand]], np.int64)
    w = A.deal_weights(hands, np.array([0]), np.array([RED5S]), np.array([True]))[0]
    assert A.deal_ambiguous(hands, np.array([RED5S]))[0]
    assert w[0] == 1.0 and np.all(w[1:] == 0.0)
    # 没有红黑不同的五：不停用
    hands2 = hands.copy()
    hands2[0, 0, -1] = 3
    assert not A.deal_ambiguous(hands2, np.array([RED5S]))[0]


def _reduced_wall():
    """去掉字牌与六到九索的牌山（92 枚），让“庄家 14 张里最大的牌种是五索”经常出现。赤五三枚都保留。"""
    t = []
    for k in range(23):
        t += [k] * (3 if k in (4, 13, 22) else 4)
    t += [34, 35, 36]
    return np.array(t, np.int64)


def _simulate(n, seed, rule):
    """随机配牌后，转换工具从庄家 14 张里取最大牌种的一枚当作第一摸；同牌种里取哪一枚按 rule：
    random（并列随机）、red_last（有赤五就取赤五）、red_first（有普通五就取普通五）。"""
    rng = np.random.default_rng(seed)
    wall = rng.permuted(np.tile(_reduced_wall(), (n, 1)), axis=1)
    hands = wall[:, :52].reshape(n, 4, 13).copy()
    oya = rng.integers(0, 4, n)
    d14 = np.concatenate([hands[np.arange(n), oya], wall[:, 52:53]], axis=1)
    k34 = A.T34[d14]
    cand = k34 == k34.max(axis=1, keepdims=True)
    red = d14 >= 34
    noise = rng.random(d14.shape)
    if rule == "random":
        score = cand * (1.0 + noise)
    elif rule == "red_last":
        score = cand * (1.0 + red + 0.5 * noise)
    else:
        score = cand * (2.0 - red + 0.5 * noise)
    j = score.argmax(axis=1)
    t_first = d14[np.arange(n), j]
    rest = np.array([np.delete(d14[i], j[i]) for i in range(n)])
    hands[np.arange(n), oya] = rest
    return hands, oya, t_first


def _z_fives(hands, oya, t_first, w):
    """统计量：庄家手牌里五索（type34 = 22，含赤五）的枚数。按权重取的期望与实际之差的 z。"""
    s = (A.T34[hands] == 22).sum(2).astype(float)
    hid = FT.PERMS[:, oya].T
    sh = np.take_along_axis(s, hid, axis=1)
    p = w / w.sum(1, keepdims=True)
    mean = (p * sh).sum(1)
    var = (p * (sh - mean[:, None]) ** 2).sum(1)
    act = s[np.arange(len(oya)), oya]
    return float((act - mean).sum() / np.sqrt(var.sum()))


@pytest.mark.parametrize("rule", ["random", "red_last", "red_first"])
def test_deal_weights_exact_under_any_tie_rule(rule):
    hands, oya, tf = _simulate(30000, 7, rule)
    W = A.deal_weights(hands, oya, tf, np.ones(len(oya), bool)).astype(float)
    assert (W[:, 0] > 0).all()
    amb = A.deal_ambiguous(hands, tf)
    assert 0.02 < amb.mean() < 0.6                                        # 简化牌山上停用的节点足够多，检验才有力
    assert abs(_z_fives(hands, oya, tf, W)) < 3.5


def test_old_weights_fail_under_random_tie_rule():
    """反例对照：不停用并列节点（旧权重）时，在“并列随机取”的转换规则下五索枚数明显偏离。"""
    hands, oya, tf = _simulate(30000, 7, "random")
    W = A.deal_weights(hands, oya, tf, np.ones(len(oya), bool)).astype(float)
    amb = A.deal_ambiguous(hands, tf)
    # 重建旧权重：并列节点也按 相容 × 1/(1+c) 取
    old = W.copy()
    h34 = A.T34[hands]
    mx = h34.max(axis=2)
    ct = (hands == tf[:, None, None]).sum(axis=2)
    hid = FT.PERMS[:, oya].T
    ok = np.take_along_axis(mx, hid, axis=1) <= A.T34[tf][:, None]
    old[amb] = (ok * (1.0 / (1.0 + np.take_along_axis(ct, hid, axis=1))))[amb]
    assert abs(_z_fives(hands[amb], oya[amb], tf[amb], old[amb])) > 4.0


# ---------- 3. 素点起家项只有一个入口，四座合计为 0 ----------

def test_start_pts_single_entry_is_centred(monkeypatch):
    raw = np.array([[0.5, 0.2, -0.3, -0.45], [0.6, 0.1, -0.2, -0.55]])   # 四座平均分别为 −0.0125、−0.0125
    monkeypatch.setattr(E, "_raw_start_pts_means", lambda: raw)
    m = E.start_pts_means()
    assert np.allclose(m.sum(1), 0.0)
    gt = {"fold": np.array([0, 1, 1, 0], np.int8)}
    sp = E.start_pts(gt, np.arange(4))
    assert np.allclose(sp.sum(1), 0.0)
    assert np.allclose(sp[0], m[1]) and np.allclose(sp[1], m[0])
