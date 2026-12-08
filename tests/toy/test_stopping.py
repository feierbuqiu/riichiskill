"""停手规则蒙特卡洛：Wald 恒等式、每玩家均值的偏差、修正后的偏差更小、修正项的两个恒等式。"""
import numpy as np

from riichiskill.toy import estimator as ES
from riichiskill.toy.policies import leaf_weights, random_profile
from riichiskill.toy.stopping import stopping_demo


def test_stopping_demo(en2):
    en = en2
    ns = ES.random_nodes(en)
    w = leaf_weights(en, random_profile(2, 1005))
    Ri = en.R[:, 0]
    mu, sd = ES.wsum(w, Ri), float(np.sqrt(ES.wvar(w, Ri)))
    T = ES.corrections(ns, ES.v_exact(ns, w, Ri))
    ctl = stopping_demo(w, Ri, T, None, 30, 150_000, 1)
    r = stopping_demo(w, Ri, T, -2 * sd, 30, 150_000, 2)
    # 不停手：每玩家均值无偏
    assert abs(ctl["per_player_mean"][0] - mu) < 4 * ctl["per_player_mean"][1]
    # 停手：每玩家均值明显偏低（> 20 个标准误），合并均值（Wald）无偏
    assert mu - r["per_player_mean"][0] > 20 * r["per_player_mean"][1]
    assert abs(r["pooled_mean"][0] - mu) < 4 * r["pooled_mean"][1]
    # 修正后每玩家均值的偏差更小
    assert abs(r["corr_per_player_mean"][0] - mu) < 0.5 * abs(r["per_player_mean"][0] - mu)
    # 修正项的两个恒等式（可选停止下仍成立）
    for k in ("sum_corrections", "cross_term"):
        assert abs(r[k][0]) < 4 * r[k][1], (k, r[k])
