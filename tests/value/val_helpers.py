"""VAL-1 测试用的小工具：随机状态、随机权重的模型。"""
import numpy as np

from riichiskill.value.features import DEFAULT_SPEC
from riichiskill.value.grp import GRP


def random_states(n, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.integers(-5, 90, size=(n, 4)) * 500
    tie = rng.random(n) < 0.2                      # 掺一些同分
    pts[tie, 1] = pts[tie, 0]
    tie2 = rng.random(n) < 0.1
    pts[tie2, 3] = pts[tie2, 2]
    ridx = rng.integers(0, 16, size=n)
    s = np.zeros((n, 8), np.float32)
    s[:, 0] = ridx
    s[:, 1] = rng.integers(0, 20, size=n)
    s[:, 2] = rng.integers(0, 10, size=n)
    s[:, 3] = ridx % 4
    s[:, 4:] = pts
    return s


def random_grp(seed=0, width=32, depth=2, spec=DEFAULT_SPEC, name="G1"):
    rng = np.random.default_rng(seed)
    dims = [spec.dim] + [width] * depth + [24]
    layers = []
    for i in range(len(dims) - 1):
        w = rng.normal(0, 1.0 / np.sqrt(dims[i]), size=(dims[i + 1], dims[i])).astype(np.float32)
        b = rng.normal(0, 0.1, size=dims[i + 1]).astype(np.float32)
        layers.append((w, b))
    return GRP(name, layers, spec, {"note": "random weights for tests"})
