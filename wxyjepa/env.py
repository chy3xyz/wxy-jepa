"""2D 推块最小域（PushToy）。

观测：32x32x2 图像（通道0 = 推动者圆盘，通道1 = 方块）
状态：s = [p_ax, p_ay, p_bx, p_by] ∈ [0,1]^4
动作：期望位移 u（连续，|u|≤0.08），离散化为 33 个 do 符号（16 方向 × 2 幅度 + 驻留）
真值读出：y = [p_ax, p_ay, p_bx, p_by]（物层物理量，供物理读出头上监督）
"""
import numpy as np
import torch

R_A = 0.06      # 推动者半径
R_B = 0.06      # 方块半边长
U_MAX = 0.08
SIZE = 32
SIGMA = 0.055
GOAL_TOL = 0.07

# 动作字母表：16 个方向 × 2 档幅度 + 1 个「驻留」，共 33 个 do 符号
N_DIR = 16
AMPS = (0.04, 0.08)
N_DO = N_DIR * len(AMPS) + 1
DO_SYMBOLS = [f"push_{i}_{a}" for i in range(N_DIR) for a in range(len(AMPS))] + ["wait"]


def _unit(v, eps=1e-8):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def step_state(state, u):
    """单步物理。state: (4,), u: (2,) -> (4,)"""
    p_a = state[0:2]
    p_b = state[2:4]
    p_a_new = np.clip(p_a + u, R_A, 1.0 - R_A)
    dist = np.linalg.norm(p_b - p_a_new)
    p_b_new = p_b.copy()
    if dist < R_A + R_B:          # 粘着接触（准静态推动）：方块跟随推动者位移
        p_b_new = np.clip(p_b + u, R_B, 1.0 - R_B)
    return np.concatenate([p_a_new, p_b_new])


def contact(state):
    return float(np.linalg.norm(state[2:4] - state[0:2]) < R_A + R_B + 1e-6)


def sticky_friction(p_b_prev, p_b_new, state_prev):
    """方块受摩擦：仅在接触时移动，这里由 step_state 保证。"""
    return p_b_new


_TABLE = np.array(
    [[AMPS[a] * np.cos(2 * np.pi * i / N_DIR), AMPS[a] * np.sin(2 * np.pi * i / N_DIR)]
     for i in range(N_DIR) for a in range(len(AMPS))] + [[0.0, 0.0]], dtype=np.float64)


def to_do(u):
    """连续动作 -> 最近的 do 符号（最近邻量化：方向 22.5°、幅度 2 档）"""
    d = np.linalg.norm(_TABLE - np.asarray(u, dtype=np.float64), axis=1)
    return int(d.argmin())


def do_to_action(idx):
    return _TABLE[int(idx)].copy()


# ---------- 渲染 ----------
_g = (np.arange(SIZE) + 0.5) / SIZE
_GX, _GY = np.meshgrid(_g, _g)          # (S,S)


def render(states):
    """states: (N,4) numpy 或 torch -> (N,2,SIZE,SIZE) float32（向量化）"""
    if not torch.is_tensor(states):
        states = torch.as_tensor(np.asarray(states, dtype=np.float32))
    st = states.reshape(-1, 4).float()
    gx = torch.as_tensor(_GX, dtype=torch.float32).view(1, SIZE, SIZE)
    gy = torch.as_tensor(_GY, dtype=torch.float32).view(1, SIZE, SIZE)
    k = 1.0 / (2 * SIGMA ** 2)
    chans = []
    for c in range(2):
        cx = st[:, 2 * c].view(-1, 1, 1)
        cy = st[:, 2 * c + 1].view(-1, 1, 1)
        chans.append(torch.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) * k))
    return torch.stack(chans, 1)


# ---------- 数据采集 ----------
def _scripted_action(state, goal, rng, noise=0.02, rand_prob=0.1):
    if rng.random() < rand_prob:
        return rng.uniform(-U_MAX, U_MAX, size=2)
    p_a, p_b = state[0:2], state[2:4]
    dg = goal - p_b
    if np.linalg.norm(dg) < 0.03:
        return np.zeros(2)
    target = p_b - _unit(dg) * (R_A + R_B)
    if np.linalg.norm(target - p_a) > 0.04:
        u = U_MAX * _unit(target - p_a)
    else:
        u = U_MAX * _unit(dg)
    u = u + rng.normal(0, noise, size=2)
    return np.clip(u, -U_MAX, U_MAX)


def collect(n_episodes=300, ep_len=40, seed=0):
    """采集"目标导向 + 噪声"的转移，每个转移带其 goal 标签。"""
    rng = np.random.default_rng(seed)
    S, S2, A, D, C, G = [], [], [], [], [], []
    for _ in range(n_episodes):
        st = np.concatenate([rng.uniform(0.15, 0.85, 2), rng.uniform(0.2, 0.8, 2)])
        goal = rng.uniform(0.15, 0.85, 2)
        for _t in range(ep_len):
            u = _scripted_action(st, goal, rng)
            st2 = step_state(st, u)
            S.append(st); S2.append(st2); A.append(u)
            D.append(to_do(u)); C.append(contact(st)); G.append(goal)
            st = st2
    return dict(
        s=np.asarray(S, dtype=np.float32),
        s2=np.asarray(S2, dtype=np.float32),
        a=np.asarray(A, dtype=np.float32),
        do=np.asarray(D, dtype=np.int64),
        contact=np.asarray(C, dtype=np.float32),
        goal=np.asarray(G, dtype=np.float32),
    )


def rollout(init_state, actions, goal):
    """执行动作序列，返回轨迹与是否成功。"""
    st = init_state.copy()
    traj = [st]
    ok = False
    for u in actions:
        st = step_state(st, u)
        traj.append(st)
        if np.linalg.norm(st[2:4] - goal) < GOAL_TOL:
            ok = True
            break
    return np.asarray(traj), ok


def random_start(rng):
    """推动者站在方块的"目标反方向"一侧（桌面操作的标准设定）。

    只保留小角度抖动与横向偏移，任务因此是"沿接触方向把方块推到目标"——
    正是检验（a）动作条件动力学（b）度量是否与任务代价对齐 的最小场景。
    """
    p_b = rng.uniform(0.25, 0.75, 2)
    while True:
        goal = rng.uniform(0.12, 0.88, 2)
        if np.linalg.norm(goal - p_b) > 0.28:
            break
    d = p_b - goal
    u = d / np.linalg.norm(d)
    perp = np.array([-u[1], u[0]])
    ang = rng.uniform(-0.5, 0.5)                      # 约 ±28° 抖动
    u2 = u * np.cos(ang) + perp * np.sin(ang)
    p_a = p_b + u2 * (R_A + R_B + rng.uniform(0.0, 0.015))
    p_a = p_a + perp * rng.uniform(-0.01, 0.01)
    p_a = np.clip(p_a, R_A, 1 - R_A)
    return np.concatenate([p_a, p_b]), goal
