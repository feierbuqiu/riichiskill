"""名次预测器 G（小局边界）的模型文件与推理接口。

G 给“一局刚结束、下一局还没开始”的状态估终局名次：输入状态数组，输出 24 种名次排列的概率。

用法
----
    from riichiskill.value.grp import load_grp, make_states
    g = load_grp("G3")                       # "G1" | "G2" | "G3"
    P = g.perm_probs(states)                 # (n, 24)，纯 numpy 推理（不依赖显卡）
    P2 = g.perm_probs(states, backend="torch", device="cuda")   # torch 路径，结果与 numpy 路径一致
    M = g.seat_rank_probs(states)            # (n, 4, 4)：M[i, 座位, 名次]，每行每列之和为 1
    v = g.value(states, terminal=mask, final_ranks=ranks)       # 终局状态直接取真实排列的独热向量

状态数组（STATE_COLS）：形状 (n, 8)，列依次为
    round_idx 局序 0..15（场风×4 + 局数−1），honba 本场，kyotaku 场上供托数（立直棒根数），
    oya 亲家座位（绝对编号，0 号是起家），pts0..3 四家点数（绝对座位）。
`make_states(bakaze, kyoku, honba, kyotaku, oya, pts)` 把天凤小局表的各列拼成这个数组。

排列编号（固定）：PERMS = list(itertools.permutations(range(4)))（字典序，24 个）；
PERMS[p][s] 是座位 s 的名次（0 = 一位 … 3 = 四位），即“各座位的名次”。见 riichiskill.value.perms。

模型文件：<目录>/<名字>/weights.npz（W0,b0,…，最后一层是 24 维 logits）和 meta.json。
查找顺序：load_grp 的 root 参数、环境变量 RIICHISKILL_GRP_ROOT、~/riichiskill/runs/grp、项目里的 results/grp/models。
两条推理路径读同一份 weights.npz：numpy 路径用 float32 矩阵乘与 SiLU；torch 路径用同样的权重建 nn.Sequential。
softmax 与概率换算一律用 float64。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .features import (DEFAULT_SPEC, FEATURE_GROUPS, N_STATE, STATE_COLS, FeatureSpec, as_state_array,  # noqa: F401
                       build_features, make_states)
from .perms import (N_PERM, PERMS, SEAT_RANK_MATRIX, expected_rank, perm_index, seat_rank_probs,  # noqa: F401
                    terminal_probs)

FORMAT_VERSION = 1
MODEL_NAMES = ("G1", "G2", "G3")
_PROJECT_MODELS = Path(__file__).resolve().parents[3] / "results" / "grp" / "models"


def default_roots(root: str | os.PathLike | None = None) -> list[Path]:
    roots = []
    if root is not None:
        roots.append(Path(root).expanduser())
    env = os.environ.get("RIICHISKILL_GRP_ROOT")
    if env:
        roots.append(Path(env).expanduser())
    roots.append(Path("~/riichiskill/runs/grp").expanduser())
    roots.append(_PROJECT_MODELS)
    return roots


def softmax64(logits: np.ndarray) -> np.ndarray:
    """逐行 softmax，用 float64。"""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=-1, keepdims=True)
    return z


class GRP:
    def __init__(self, name: str, layers: list, spec: FeatureSpec, meta: dict | None = None):
        """layers：[(W (out, in) float32, b (out,) float32), …]，除最后一层外每层后接 SiLU；最后一层输出 24 维 logits。"""
        self.name = name
        self.layers = [(np.ascontiguousarray(w, dtype=np.float32), np.ascontiguousarray(b, dtype=np.float32))
                       for w, b in layers]
        self.spec = spec
        self.meta = dict(meta or {})
        if self.layers[0][0].shape[1] != spec.dim:
            raise ValueError(f"第一层输入维 {self.layers[0][0].shape[1]} 与特征维 {spec.dim} 不符")
        if self.layers[-1][0].shape[0] != N_PERM:
            raise ValueError("最后一层必须输出 24 维")
        self._torch_cache: dict = {}

    # ------------------------------------------------------------------ 基本信息
    @property
    def n_params(self) -> int:
        return int(sum(w.size + b.size for w, b in self.layers))

    @property
    def width(self) -> int:
        return int(self.layers[0][0].shape[0])

    @property
    def depth(self) -> int:
        return len(self.layers) - 1

    def weights_sha256(self) -> str:
        h = hashlib.sha256()
        for w, b in self.layers:
            h.update(w.tobytes())
            h.update(b.tobytes())
        return h.hexdigest()

    def __repr__(self) -> str:
        return f"GRP({self.name}, 宽 {self.width}, 隐层 {self.depth}, 参数 {self.n_params}, 特征维 {self.spec.dim})"

    # ------------------------------------------------------------------ numpy 路径
    def features(self, states) -> np.ndarray:
        return build_features(as_state_array(states), self.spec)

    def logits_numpy(self, states, chunk: int = 1 << 18) -> np.ndarray:
        """(n, 24) float32 的 logits，纯 numpy。"""
        s = as_state_array(states)
        out = np.empty((s.shape[0], N_PERM), np.float32)
        for a in range(0, s.shape[0], chunk):
            h = build_features(s[a:a + chunk], self.spec)
            for w, b in self.layers[:-1]:
                h = h @ w.T
                h += b
                h *= 0.5 + 0.5 * np.tanh(0.5 * h)             # SiLU(x) = x · sigmoid(x) = x · (1 + tanh(x/2)) / 2
            w, b = self.layers[-1]
            out[a:a + chunk] = h @ w.T + b
        return out

    # ------------------------------------------------------------------ torch 路径
    def torch_module(self, device="cpu"):
        """用同一份权重建 torch 的 nn.Sequential（float32），放到 device 上并设为 eval。"""
        import torch

        key = str(device)
        if key in self._torch_cache:
            return self._torch_cache[key]
        mods = []
        for i, (w, b) in enumerate(self.layers):
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                lin.weight.copy_(torch.from_numpy(w))
                lin.bias.copy_(torch.from_numpy(b))
            mods.append(lin)
            if i < len(self.layers) - 1:
                mods.append(torch.nn.SiLU())
        net = torch.nn.Sequential(*mods).to(device).eval()
        self._torch_cache[key] = net
        return net

    def logits_torch(self, states, device=None, amp: bool = False, chunk: int = 1 << 20) -> np.ndarray:
        """(n, 24) float32 的 logits（numpy 数组），torch 前向。amp=True 时主干用 FP16 自动混合精度（仅 cuda）。"""
        import torch

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        s = as_state_array(states)
        net = self.torch_module(device)
        out = np.empty((s.shape[0], N_PERM), np.float32)
        with torch.no_grad():
            for a in range(0, s.shape[0], chunk):
                x = torch.from_numpy(s[a:a + chunk]).to(device)
                f = build_features(x, self.spec)
                if amp and str(device).startswith("cuda"):
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        lg = net(f)
                    lg = lg.float()
                else:
                    lg = net(f)
                out[a:a + chunk] = lg.cpu().numpy()
        return out

    # ------------------------------------------------------------------ 统一入口
    def logits(self, states, backend: str = "numpy", device=None, amp: bool = False) -> np.ndarray:
        if backend == "numpy":
            return self.logits_numpy(states)
        if backend == "torch":
            return self.logits_torch(states, device=device, amp=amp)
        raise ValueError("backend 必须是 'numpy' 或 'torch'")

    def perm_probs(self, states, backend: str = "numpy", device=None, amp: bool = False) -> np.ndarray:
        """(n, 24) 排列概率（float64，每行和为 1）。"""
        return softmax64(self.logits(states, backend, device, amp))

    def seat_rank_probs(self, states, backend: str = "numpy", device=None, amp: bool = False) -> np.ndarray:
        """(n, 4, 4) 座位 × 名次概率 M[i, 座位, 名次]（名次 0 = 一位）：每行之和为 1，每列之和为 1。"""
        return seat_rank_probs(self.perm_probs(states, backend, device, amp))

    def expected_rank(self, states, backend: str = "numpy", device=None, amp: bool = False) -> np.ndarray:
        """(n, 4) 各座位的平均顺位（1..4 的尺度；四个座位之和恒为 10）。"""
        return expected_rank(self.seat_rank_probs(states, backend, device, amp))

    def value(self, states, terminal=None, final_ranks=None, backend: str = "numpy", device=None,
              amp: bool = False) -> np.ndarray:
        """G 的取值（(n, 24) 排列概率）。terminal：(n,) 布尔，为真的行表示对局已经结束，
        这时 G 直接取 final_ranks（(n, 4)，各座位的名次 0..3）对应排列的独热向量，states 里这些行的内容不被使用。"""
        s = np.asarray(states)
        if s.ndim == 1:
            s = s[None, :]
        n = s.shape[0]
        if terminal is None:
            return self.perm_probs(s, backend, device, amp)
        term = np.asarray(terminal, dtype=bool)
        if term.shape != (n,):
            raise ValueError("terminal 的形状应为 (n,)")
        out = np.empty((n, N_PERM), np.float64)
        if (~term).any():
            out[~term] = self.perm_probs(s[~term], backend, device, amp)
        if term.any():
            if final_ranks is None:
                raise ValueError("有终局状态时必须给 final_ranks")
            fr = np.asarray(final_ranks)
            if fr.ndim == 1:
                fr = fr[None, :]
            if fr.shape[0] == n:
                fr = fr[term]
            elif fr.shape[0] != int(term.sum()):
                raise ValueError("final_ranks 的行数应等于 n 或终局状态数")
            out[term] = terminal_probs(fr)
        return out

    # ------------------------------------------------------------------ 存取
    def save(self, directory: str | os.PathLike) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        arrs = {}
        for i, (w, b) in enumerate(self.layers):
            arrs[f"W{i}"] = w
            arrs[f"b{i}"] = b
        np.savez(d / "weights.npz", **arrs)
        meta = dict(self.meta)
        meta.update(format_version=FORMAT_VERSION, name=self.name, state_cols=list(STATE_COLS),
                    feature_spec=self.spec.to_json(), n_layers=len(self.layers), width=self.width,
                    n_params=self.n_params, weights_sha256=self.weights_sha256(),
                    perm_convention="PERMS=list(itertools.permutations(range(4))); PERMS[p][s]=座位 s 的名次（0=一位…3=四位）",
                    activation="SiLU")
        with open(d / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)
        return d

    @staticmethod
    def load(directory: str | os.PathLike) -> "GRP":
        d = Path(directory)
        with open(d / "meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError("模型文件的格式版本不符")
        z = np.load(d / "weights.npz")
        n = int(meta["n_layers"])
        layers = [(z[f"W{i}"], z[f"b{i}"]) for i in range(n)]
        g = GRP(meta["name"], layers, FeatureSpec.from_json(meta["feature_spec"]), meta)
        if "weights_sha256" in meta and meta["weights_sha256"] != g.weights_sha256():
            raise ValueError(f"{d} 的权重哈希与 meta.json 不符")
        return g


_LOADED: dict = {}


def load_grp(name: str, root: str | os.PathLike | None = None, cache: bool = True) -> GRP:
    """载入 "G1" / "G2" / "G3"（训练期分别为 2009–2016、2009–2020、2009–2022）。"""
    if name not in MODEL_NAMES:
        raise ValueError(f"name 必须是 {MODEL_NAMES} 之一")
    key = (name, str(root))
    if cache and key in _LOADED:
        return _LOADED[key]
    tried = []
    for r in default_roots(root):
        d = r / name
        tried.append(str(d))
        if (d / "meta.json").exists() and (d / "weights.npz").exists():
            g = GRP.load(d)
            if cache:
                _LOADED[key] = g
            return g
    raise FileNotFoundError(f"找不到模型 {name}；查过：{tried}")
