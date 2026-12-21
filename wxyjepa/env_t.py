"""PushT-Lite：非对称 T 形块 + 96×96 RGB 观测的视觉域。

与 env.py 的差别只在"看什么"：
  · 观测从 32×32×2 变成 96×96×3 的彩色图像
  · 方块换成 T 形（非对称），并且每回合带随机朝向 θ
  · 物理仍是准静态推动：接触时方块跟随推动者位移（用外接圆近似，保证稳定）
  · 任务：把方块推到目标位置（朝向不参与评分，但会破坏像素上的平移不变性）

这样做的目的很明确：**动力学不变，只有表征变难**。于是任何性能下降都能归因到
"象层/义层能否从真实像素里学到与物理一致的抽象"，而不是物理复杂度变化。
"""
import numpy as np

from . import env as base

OBS = 96
C = 3
R_A = base.R_A            # 推动者半径
R_B = 0.075               # T 形外接半径（略大于方形，保证视觉与物理一致）
GOAL_TOL = 0.075
U_MAX = base.U_MAX
N_DIR, AMPS, N_DO = base.N_DIR, base.AMPS, base.N_DO
do_to_action = base.do_to_action
to_do = base.to_do


def step_state(state, u):
    p_a = state[0:2]
    p_b = state[2:4]
    p_a_new = np.clip(p_a + u, R_A, 1.0 - R_A)
    d = np.linalg.norm(p_b - p_a_new)
    p_b_new = p_b.copy()
    if d < R_A + R_B:
        p_b_new = np.clip(p_b + u, R_B, 1.0 - R_B)
    return np.concatenate([p_a_new, p_b_new])


def contact(state):
    return float(np.linalg.norm(state[2:4] - state[0:2]) < R_A + R_B + 0.02)


def random_start(rng):
    p_b = rng.uniform(0.3, 0.7, 2)
    while True:
        goal = rng.uniform(0.15, 0.85, 2)
        if np.linalg.norm(goal - p_b) > 0.3:
            break
    d = p_b - goal
    u = d / (np.linalg.norm(d) + 1e-8)
    perp = np.array([-u[1], u[0]])
    ang = rng.uniform(-0.4, 0.4)
    u2 = u * np.cos(ang) + perp * np.sin(ang)
    p_a = p_b + u2 * (R_A + R_B + rng.uniform(0.0, 0.01))
    p_a = np.clip(p_a, R_A, 1 - R_A)
    theta = rng.uniform(0, 2 * np.pi)
    return np.concatenate([p_a, p_b]), goal, theta


# ------------------------------------------------------------------ 渲染
_T_LEN, _T_WID, _T_THK = 0.075, 0.062, 0.024


def _t_mask(px, py, cx, cy, th):
    """px,py: (H,W) 归一化坐标；返回 T 形内部的布尔掩码（局部坐标 + 旋转）。"""
    dx, dy = px - cx, py - cy
    c, s = np.cos(-th), np.sin(-th)
    lx = dx * c - dy * s
    ly = dx * s + dy * c
    bar = (np.abs(lx) < _T_LEN) & (np.abs(ly - _T_WID * 0.55) < _T_THK / 2)
    stem = (np.abs(lx) < _T_THK / 2) & (ly > -_T_LEN * 0.75) & (ly < _T_WID * 0.55)
    return bar | stem


def render_batch(states, theta=None, goal=None):
    """批量包装：states (B,4) 或 (4,)；theta 标量/(B,)；goal (B,2)/(2,)/None。"""
    st = np.asarray(states, dtype=np.float64)
    one = st.ndim == 1
    st = np.atleast_2d(st)
    B = len(st)
    th = np.full(B, 0.0) if theta is None else np.broadcast_to(np.asarray(theta, np.float64), (B,))
    gl = None if goal is None else np.broadcast_to(np.asarray(goal, np.float64), (B, 2))
    return np.stack([render(st[i], float(th[i]), None if gl is None else gl[i]) for i in range(B)])


def render(state, theta=0.0, goal=None):
    """返回 (3, OBS, OBS) float32 图像，通道为 [R, G, B]。坐标归一化到 [0,1]。"""
    g = (np.arange(OBS) + 0.5) / OBS
    px, py = np.meshgrid(g, g)                     # (H,W)
    img = np.zeros((OBS, OBS, C), dtype=np.float32)
    img[..., :] = 0.90                             # 浅灰桌面

    if goal is not None:
        d_goal = np.hypot(px - goal[0], py - goal[1])
        ring = (d_goal < 0.055) & (d_goal > 0.045)
        img[ring] = [0.15, 0.55, 0.25]

    m = _t_mask(px, py, state[2], state[3], theta)
    img[m] = [0.20, 0.35, 0.75]                    # 蓝色 T 块
    # 顶面高光：让朝向在像素上更可辨（否则对称性太强）
    m2 = _t_mask(px, py, state[2] - 0.006, state[3] - 0.006, theta)
    img[m2 & ~m] = [0.35, 0.50, 0.85]

    d_a = np.hypot(px - state[0], py - state[1])
    img[d_a < R_A] = [0.85, 0.45, 0.15]            # 橙色推动者
    img[d_a < R_A * 0.55] = [0.95, 0.62, 0.30]     # 内部高光（表明它是一个圆盘）

    return np.transpose(img, (2, 0, 1)).astype(np.float32)


def collect(n_episodes=300, ep_len=40, seed=0):
    """采集带 goal 标签的转移（含每回合朝向 theta）。"""
    from .env import _scripted_action
    rng = np.random.default_rng(seed)
    S, S2, A, D, Cc, G, TH = [], [], [], [], [], [], []
    for _ in range(n_episodes):
        st, goal, th = random_start(rng)
        for _t in range(ep_len):
            u = _scripted_action(st, goal, rng)
            st2 = step_state(st, u)
            S.append(st); S2.append(st2); A.append(u)
            D.append(to_do(u)); Cc.append(contact(st)); G.append(goal); TH.append(th)
            st = st2
    return dict(s=np.asarray(S, dtype=np.float32), s2=np.asarray(S2, dtype=np.float32),
                a=np.asarray(A, dtype=np.float32), do=np.asarray(D, dtype=np.int64),
                contact=np.asarray(Cc, dtype=np.float32), goal=np.asarray(G, dtype=np.float32),
                theta=np.asarray(TH, dtype=np.float32))