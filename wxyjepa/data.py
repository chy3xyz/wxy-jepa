"""通用环境适配层与严格按 episode 切分（train/val/test）的轨迹缓冲区。

特点：
- 不依赖任何模块级全局变量（可并发实例化多个不同环境与设备）；
- 支持按 episode 粒度零泄漏切分 train / val / test；
- 支持将轨迹缓冲区序列化为 `.npz` 离线文件并重新加载。
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from .domain import Domain
from .model import N_DO


class EnvironmentAdapter(ABC):
    """通用环境抽象基类：业务接入 Gymnasium / MuJoCo / 真机时实现此接口即可。"""

    @property
    @abstractmethod
    def obs_shape(self) -> Tuple[int, int, int]:
        """返回 (C, H, W) 观测形状。"""

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """连续动作维度。"""

    @property
    @abstractmethod
    def u_max(self) -> float:
        """动作幅度上界（对称区间 [-u_max, u_max]）。"""

    @abstractmethod
    def reset(self, rng: np.random.Generator) -> Dict[str, Any]:
        """重置环境，返回包含 obs, goal_obs, state, goal 等信息的字典。"""

    @abstractmethod
    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], bool]:
        """执行连续动作，返回 (step_info, reached_goal)。"""


class DomainAdapter(EnvironmentAdapter):
    """内置 2D Push (32×32) / PushT (96×96) 域的适配器包装。"""

    def __init__(self, name: str = "push"):
        self.domain = Domain(name)
        self._state: Optional[np.ndarray] = None
        self._goal: Optional[np.ndarray] = None
        self._theta: float = 0.0

    @property
    def obs_shape(self) -> Tuple[int, int, int]:
        return (self.domain.cin, self.domain.obs, self.domain.obs)

    @property
    def action_dim(self) -> int:
        return 2

    @property
    def u_max(self) -> float:
        return float(self.domain.U_MAX)

    def action_table(self) -> np.ndarray:
        return np.stack([self.domain.do_to_action(i) for i in range(self.domain.N_DO)]).astype(np.float32)

    def reset(self, rng: np.random.Generator) -> Dict[str, Any]:
        st, goal, th = self.domain.random_start(rng)
        self._state = st.copy()
        self._goal = goal.copy()
        self._theta = float(th)
        obs = self.domain.obs_of(self._state, self._theta).squeeze(0)
        g_state = np.concatenate([self._state[0:2], self._goal])
        goal_obs = self.domain.obs_of(g_state, self._theta, self._goal).squeeze(0)
        return dict(obs=obs, goal_obs=goal_obs, state=self._state.copy(), goal=self._goal.copy(), theta=self._theta)

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], bool]:
        if self._state is None or self._goal is None:
            raise RuntimeError("请先调用 reset() 再调用 step()")
        u = np.asarray(action, dtype=np.float64).clip(-self.u_max, self.u_max)
        self._state = self.domain.step_state(self._state, u)
        obs = self.domain.obs_of(self._state, self._theta).squeeze(0)
        g_state = np.concatenate([self._state[0:2], self._goal])
        goal_obs = self.domain.obs_of(g_state, self._theta, self._goal).squeeze(0)
        reached = bool(np.linalg.norm(self._state[2:4] - self._goal) < self.domain.GOAL_TOL)
        return dict(obs=obs, goal_obs=goal_obs, state=self._state.copy(), goal=self._goal.copy(), theta=self._theta), reached


@dataclass
class EpisodeBuffer:
    """按 episode 组织的轨迹缓冲区，支持零泄漏 train/val/test 切分与 .npz 离线读写。"""

    domain: Domain
    s: torch.Tensor
    s2: torch.Tensor
    a: torch.Tensor
    do: torch.Tensor
    contact: torch.Tensor
    goal: torch.Tensor
    theta: torch.Tensor
    ep_len: int = 40

    def __post_init__(self) -> None:
        self.n = int(self.s.shape[0])
        self.n_episodes = self.n // self.ep_len
        self.s_goal = torch.cat([self.s[:, 0:2], self.goal], -1)
        do_np = self.do.cpu().numpy().astype(np.int64)
        prev = np.full(self.n, N_DO, dtype=np.int64)
        prev[1:] = do_np[:-1]
        prev[np.arange(self.n) % self.ep_len == 0] = N_DO
        self.prev_do = torch.as_tensor(prev, dtype=torch.long)

        a_np = self.a.cpu().numpy().astype(np.float32)
        prev_a = np.zeros_like(a_np)
        prev_a[1:] = a_np[:-1]
        prev_a[np.arange(self.n) % self.ep_len == 0] = 0.0
        self.prev_a = torch.as_tensor(prev_a, dtype=torch.float32)

    @classmethod
    def collect(cls, domain: Domain, n_episodes: int = 300, ep_len: int = 40, seed: int = 0) -> "EpisodeBuffer":
        d = domain.collect(n_episodes=n_episodes, ep_len=ep_len, seed=seed)
        return cls(
            domain=domain,
            s=torch.as_tensor(d["s"], dtype=torch.float32),
            s2=torch.as_tensor(d["s2"], dtype=torch.float32),
            a=torch.as_tensor(d["a"], dtype=torch.float32),
            do=torch.as_tensor(d["do"], dtype=torch.long),
            contact=torch.as_tensor(d["contact"], dtype=torch.float32),
            goal=torch.as_tensor(d["goal"], dtype=torch.float32),
            theta=torch.as_tensor(d.get("theta", np.zeros(len(d["s"]))), dtype=torch.float32),
            ep_len=ep_len,
        )

    def _slice_episodes(self, ep_indices: np.ndarray) -> "EpisodeBuffer":
        idx = np.concatenate([np.arange(e * self.ep_len, (e + 1) * self.ep_len) for e in ep_indices])
        t_idx = torch.as_tensor(idx, dtype=torch.long)
        return EpisodeBuffer(
            domain=self.domain,
            s=self.s[t_idx],
            s2=self.s2[t_idx],
            a=self.a[t_idx],
            do=self.do[t_idx],
            contact=self.contact[t_idx],
            goal=self.goal[t_idx],
            theta=self.theta[t_idx],
            ep_len=self.ep_len,
        )

    def split(
        self,
        val_ratio: float = 0.1,
        test_ratio: float = 0.0,
        seed: int = 0,
    ) -> Tuple["EpisodeBuffer", Optional["EpisodeBuffer"], Optional["EpisodeBuffer"]]:
        """按整条 episode 切分 train / val / test，保证零跨切分状态泄漏。"""
        if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1.0:
            raise ValueError(f"非法切分比例: val_ratio={val_ratio}, test_ratio={test_ratio}")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(self.n_episodes)
        n_val = int(round(self.n_episodes * val_ratio)) if val_ratio > 0 else 0
        n_test = int(round(self.n_episodes * test_ratio)) if test_ratio > 0 else 0
        if val_ratio > 0 and n_val == 0 and self.n_episodes >= 3:
            n_val = 1
        if test_ratio > 0 and n_test == 0 and self.n_episodes - n_val >= 2:
            n_test = 1
        n_train = self.n_episodes - n_val - n_test
        if n_train < 1:
            raise ValueError(f"episode 数量 ({self.n_episodes}) 不足以按 val={val_ratio}, test={test_ratio} 切分")

        train_buf = self._slice_episodes(perm[:n_train])
        val_buf = self._slice_episodes(perm[n_train : n_train + n_val]) if n_val > 0 else None
        test_buf = self._slice_episodes(perm[n_train + n_val :]) if n_test > 0 else None
        return train_buf, val_buf, test_buf

    def batch(self, bs: int, rng: np.random.Generator, device: torch.device) -> Dict[str, torch.Tensor]:
        idx = torch.as_tensor(rng.integers(0, self.n, bs), dtype=torch.long)
        th = self.theta[idx].numpy()
        o = self.domain.obs_of(self.s[idx].numpy(), th).to(device)
        o2 = self.domain.obs_of(self.s2[idx].numpy(), th).to(device)
        og = self.domain.obs_of(self.s_goal[idx].numpy(), th).to(device)
        return dict(
            o=o,
            o2=o2,
            og=og,
            a=self.a[idx].to(device),
            do=self.do[idx].to(device),
            prev=self.prev_do[idx].to(device),
            prev_a=self.prev_a[idx].to(device),
            contact=self.contact[idx].to(device),
            s=self.s[idx].to(device),
            s2=self.s2[idx].to(device),
            goal=self.goal[idx].to(device),
            s_goal=self.s_goal[idx].to(device),
        )

    def batch_seq(
        self,
        bs: int,
        seq_len: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        """在单条 episode 内部安全采样 `bs` 段长度为 `seq_len` 的连续子序列（绝不跨 episode 边界）。

        若部分 episode 短于 `seq_len`，优先从长度 >= `seq_len` 的 episode 采样；
        若所有 episode 均短于 `seq_len`，则在末尾重复最后一帧以优雅兼容微型测试缓冲区。
        """
        if bs <= 0 or seq_len <= 0:
            raise ValueError(f"bs 和 seq_len 必须为正整数，收到: bs={bs}, seq_len={seq_len}")
        if self.n <= 0:
            raise ValueError("EpisodeBuffer 为空，无法采样序列")

        episodes = [(e * self.ep_len, (e + 1) * self.ep_len) for e in range(self.n_episodes)]
        if self.n > self.n_episodes * self.ep_len:
            episodes.append((self.n_episodes * self.ep_len, self.n))

        eligible = [(st, en) for (st, en) in episodes if (en - st) >= seq_len]
        idx_np = np.empty((bs, seq_len), dtype=np.int64)
        done_np = np.zeros((bs, seq_len), dtype=np.float32)

        if eligible:
            ep_choices = rng.integers(0, len(eligible), size=bs)
            for i, ep_i in enumerate(ep_choices):
                st, en = eligible[int(ep_i)]
                t0 = int(rng.integers(st, en - seq_len + 1))
                seq_idx = np.arange(t0, t0 + seq_len, dtype=np.int64)
                idx_np[i] = seq_idx
                done_np[i] = (seq_idx == (en - 1)).astype(np.float32)
        else:
            ep_choices = rng.integers(0, len(episodes), size=bs)
            for i, ep_i in enumerate(ep_choices):
                st, en = episodes[int(ep_i)]
                last = en - 1
                seq_idx = np.minimum(st + np.arange(seq_len, dtype=np.int64), last)
                idx_np[i] = seq_idx
                done_np[i] = (seq_idx == last).astype(np.float32)

        idx_t = torch.as_tensor(idx_np, dtype=torch.long)
        flat_idx = idx_t.reshape(-1)
        th_flat = self.theta[flat_idx].numpy()
        o_flat = self.domain.obs_of(self.s[flat_idx].numpy(), th_flat)
        o2_flat = self.domain.obs_of(self.s2[flat_idx].numpy(), th_flat)

        c, h, w = o_flat.shape[1:]
        o = o_flat.view(bs, seq_len, c, h, w).to(device)
        o2 = o2_flat.view(bs, seq_len, c, h, w).to(device)

        ep_first_idx = idx_t[:, 0]
        og = self.domain.obs_of(
            self.s_goal[ep_first_idx].numpy(),
            self.theta[ep_first_idx].numpy(),
        ).to(device)

        return dict(
            o=o,
            a=self.a[idx_t].to(device),
            o2=o2,
            g=self.goal[idx_t].to(device),
            og=og,
            done=torch.as_tensor(done_np, dtype=torch.float32, device=device),
        )

    def save_npz(self, path: str) -> None:
        np.savez_compressed(
            path,
            env=np.array(self.domain.name),
            ep_len=np.array(self.ep_len, dtype=np.int64),
            s=self.s.cpu().numpy(),
            s2=self.s2.cpu().numpy(),
            a=self.a.cpu().numpy(),
            do=self.do.cpu().numpy(),
            contact=self.contact.cpu().numpy(),
            goal=self.goal.cpu().numpy(),
            theta=self.theta.cpu().numpy(),
        )

    @classmethod
    def load_npz(cls, path: str) -> "EpisodeBuffer":
        z = np.load(path, allow_pickle=False)
        dom = Domain(str(z["env"]))
        return cls(
            domain=dom,
            s=torch.as_tensor(z["s"], dtype=torch.float32),
            s2=torch.as_tensor(z["s2"], dtype=torch.float32),
            a=torch.as_tensor(z["a"], dtype=torch.float32),
            do=torch.as_tensor(z["do"], dtype=torch.long),
            contact=torch.as_tensor(z["contact"], dtype=torch.float32),
            goal=torch.as_tensor(z["goal"], dtype=torch.float32),
            theta=torch.as_tensor(z["theta"], dtype=torch.float32),
            ep_len=int(z["ep_len"]),
        )
