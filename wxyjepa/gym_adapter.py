"""Gymnasium / 自定义图像环境通用适配器（零强制第三方依赖，duck-typing 兼容）。

支持任意符合 Gymnasium 接口的环境：
  - reset(seed=...) -> (obs, info)
  - step(action)    -> (obs, reward, terminated, truncated, info)
  - action_space.low / action_space.high

自动处理：
  1. (H, W, C) uint8/float 图像 -> (C, H, W) float32 [0, 1] 并双线性缩放到目标分辨率 (obs_size, obs_size)；
  2. 内部动作空间 [-u_max, u_max]^{a_dim} <-> 环境原生 [low, high]^{a_dim} 线性映射。
"""

from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import EnvironmentAdapter


def _image_to_chw_tensor(img: Any, target_hw: int) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    if arr.ndim == 2:
        t = torch.from_numpy(arr).unsqueeze(0)
    elif arr.ndim == 3 and arr.shape[-1] in (1, 2, 3, 4) and arr.shape[0] not in (1, 2, 3, 4):
        t = torch.from_numpy(arr).permute(2, 0, 1)
    elif arr.ndim == 3:
        t = torch.from_numpy(arr)
    else:
        raise ValueError(f"无法将形状 {arr.shape} 转换为 (C, H, W) 图像张量")
    if t.shape[-2:] != (target_hw, target_hw):
        t = F.interpolate(t.unsqueeze(0), size=(target_hw, target_hw), mode="bilinear", align_corners=False).squeeze(0)
    return t.contiguous()


class GymAdapter(EnvironmentAdapter):
    """通用 Gymnasium / Gym 图像环境适配器。"""

    def __init__(
        self,
        gym_env: Any,
        *,
        obs_size: int = 96,
        cin: int = 3,
        u_max: float = 1.0,
        goal_obs_fn: Optional[Callable[[Any, Dict[str, Any]], Any]] = None,
    ):
        self.env = gym_env
        self._obs_size = int(obs_size)
        self._cin = int(cin)
        self._u_max = float(u_max)
        self._goal_obs_fn = goal_obs_fn

        low = np.asarray(gym_env.action_space.low, dtype=np.float32).reshape(-1)
        high = np.asarray(gym_env.action_space.high, dtype=np.float32).reshape(-1)
        self._low = low
        self._high = high
        self._a_dim = int(low.shape[0])
        self._goal_obs: Optional[torch.Tensor] = None

    @property
    def obs_shape(self) -> Tuple[int, int, int]:
        return (self._cin, self._obs_size, self._obs_size)

    @property
    def action_dim(self) -> int:
        return self._a_dim

    @property
    def u_max(self) -> float:
        return self._u_max

    def _to_env_action(self, action: np.ndarray) -> np.ndarray:
        a_norm = np.asarray(action, dtype=np.float32).reshape(-1) / self._u_max
        a_norm = np.clip(a_norm, -1.0, 1.0)
        return 0.5 * (a_norm + 1.0) * (self._high - self._low) + self._low

    def reset(self, rng: np.random.Generator) -> Dict[str, Any]:
        seed = int(rng.integers(0, 2**31 - 1))
        out = self.env.reset(seed=seed)
        obs_raw, info = out if isinstance(out, tuple) and len(out) == 2 else (out, {})
        obs = _image_to_chw_tensor(obs_raw, self._obs_size)
        if self._goal_obs_fn is not None:
            g_raw = self._goal_obs_fn(obs_raw, info)
            self._goal_obs = _image_to_chw_tensor(g_raw, self._obs_size)
        elif isinstance(info, dict) and "goal_obs" in info:
            self._goal_obs = _image_to_chw_tensor(info["goal_obs"], self._obs_size)
        else:
            self._goal_obs = obs.clone()
        return dict(obs=obs, goal_obs=self._goal_obs, info=info)

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], bool]:
        env_act = self._to_env_action(action)
        out = self.env.step(env_act)
        if len(out) == 5:
            obs_raw, reward, terminated, truncated, info = out
            done = bool(terminated or truncated)
        else:
            obs_raw, reward, done, info = out
            done = bool(done)
        obs = _image_to_chw_tensor(obs_raw, self._obs_size)
        if isinstance(info, dict) and "goal_obs" in info:
            self._goal_obs = _image_to_chw_tensor(info["goal_obs"], self._obs_size)
        goal_obs = self._goal_obs if self._goal_obs is not None else obs
        return dict(obs=obs, goal_obs=goal_obs, reward=float(reward), info=info), done
