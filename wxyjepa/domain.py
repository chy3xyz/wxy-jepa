"""把视觉域接入统一训练入口：只加渲染分派，不复制训练代码。"""
import numpy as np
import torch

from . import env, env_t


class Domain:
    """一个域 = 环境 + 观测规格 + 渲染分派。训练/评估代码只依赖这个接口。"""

    def __init__(self, name="push"):
        self.name = name
        base = env_t if name == "pusht" else env
        self.m = base
        self.obs = getattr(base, "OBS", 32)
        self.cin = getattr(base, "C", 2)
        self.GOAL_TOL = base.GOAL_TOL
        self.N_DO = base.N_DO
        self.R_A, self.R_B = base.R_A, base.R_B
        self.U_MAX = base.U_MAX

    def random_start(self, rng):
        out = self.m.random_start(rng)
        if self.name == "pusht":
            st, goal, th = out
            return st, goal, th
        st, goal = out
        return st, goal, 0.0

    def obs_of(self, states, theta=None, goal=None):
        """states: np (B,4)/(4,) -> torch (B,C,H,W)。"""
        if self.name == "pusht":
            o = self.m.render_batch(states, theta, goal)
            if np.ndim(o) == 3:                     # 单帧 -> 补 batch 维
                o = o[None]
        else:
            o = self.m.render(states)
        return torch.as_tensor(o, dtype=torch.float32)

    def step_state(self, state, u):
        return self.m.step_state(state, u)

    def contact(self, state):
        return self.m.contact(state)

    def do_to_action(self, i):
        return env.do_to_action(i)

    def collect(self, n_episodes, ep_len=40, seed=0):
        return self.m.collect(n_episodes=n_episodes, ep_len=ep_len, seed=seed)