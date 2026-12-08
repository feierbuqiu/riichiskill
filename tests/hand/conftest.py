import numpy as np
import pytest

from riichiskill.hand.randhands import random_hands


@pytest.fixture(scope="session")
def sample():
    """2 万手随机手牌：(counts, n_meld, mode)。"""
    return random_hands(20000, 12345)


@pytest.fixture(scope="session")
def sample13(sample):
    """其中 13−3m 枚的手牌。"""
    cnt, meld, mode = sample
    n = cnt.sum(axis=1).astype(int)
    sel = n == 13 - 3 * meld.astype(int)
    return cnt[sel], meld[sel], mode[sel]


@pytest.fixture(scope="session")
def sample14(sample):
    """其中 14−3m 枚的手牌。"""
    cnt, meld, mode = sample
    n = cnt.sum(axis=1).astype(int)
    sel = n == 14 - 3 * meld.astype(int)
    return cnt[sel], meld[sel], mode[sel]
