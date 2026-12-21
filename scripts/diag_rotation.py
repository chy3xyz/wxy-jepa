"""表征旋转诊断：判断 Roll 损失对编码器做了什么。

对两个 checkpoint 在同一批观测上的 64 维潜特征 Z1, Z2 计算：
  - linear CKA（整体相似度，对正交变换不敏感）
  - 原始逐维相关 |corr| 均值（对旋转敏感）
  - 正交 Procrustes 残差（Z2 ≈ Z1 R，R^T R = I）：残差小 = 只差一个旋转
  - 与动作代价的 Spearman ρ（义度量 vs 潜欧氏，看潜空间是否还能直接用）

用法：python3 scripts/diag_rotation.py results/model_base_v13check.pt results/model_roll_only.pt [...]
"""
import os, sys, itertools
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wxyjepa.model import WXYJEPA, D
from wxyjepa import env
from wxyjepa.domain import Domain

torch.set_num_threads(2)
DOM = Domain("push")


def load(path):
    m = WXYJEPA(clip_metric=True)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


@torch.no_grad()
def feats(m, obs):
    return m.enc(obs).numpy()


def cka(X, Y):
    X = X - X.mean(0, keepdims=True); Y = Y - Y.mean(0, keepdims=True)
    num = np.linalg.norm(Y.T @ X, "fro") ** 2
    den = np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro")
    return num / den


def procrustes(X, Y):
    """返回 (R^2_with_rotation, R^2_identity)：把 Y 用正交 R 对齐到 X 后能解释的方差比例。"""
    Xc = X - X.mean(0, keepdims=True); Yc = Y - Y.mean(0, keepdims=True)
    U, _, Vt = np.linalg.svd(Yc.T @ Xc)
    R = U @ Vt
    ss_tot = (Xc ** 2).sum()
    ss_rot = ((Yc @ R - Xc) ** 2).sum()
    ss_id = ((Yc - Xc) ** 2).sum()
    return 1 - ss_rot / ss_tot, 1 - ss_id / ss_tot


def main(paths):
    rng = np.random.default_rng(0)
    starts = [DOM.random_start(rng) for _ in range(400)]
    states = np.stack([s for s, _, _ in starts])
    th = np.zeros(len(states))
    obs = DOM.obs_of(states, th)
    Z = {p: feats(load(p), obs) for p in paths}
    for a, b in itertools.combinations(paths, 2):
        X, Y = Z[a], Z[b]
        cr = np.mean([abs(np.corrcoef(X[:, i], Y[:, j])[0, 1]) for i, j in zip(range(D), range(D))])
        r2r, r2i = procrustes(X, Y)
        print(f"{os.path.basename(a)} vs {os.path.basename(b)}: "
              f"CKA={cka(X, Y):.4f}  diag|corr|={cr:.3f}  Procrustes R2(rot)={r2r:.4f} R2(id)={r2i:.4f}")
    for p in paths:
        print(f"  {os.path.basename(p)}: |Z| mean={np.linalg.norm(Z[p], axis=1).mean():.3f}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = ["results/model_base_v13check.pt", "results/model_goal_sadl.pt",
                "results/model_roll_only.pt", "results/model_roll_noreg.pt"]
    main([a for a in args if os.path.exists(a)])
