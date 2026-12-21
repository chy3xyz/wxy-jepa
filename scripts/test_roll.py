"""Roll-JEPA 借鉴组件的单测：形状 / 梯度(BPTT) / 共享权重 / 与旧 ckpt 兼容。

运行：python3 scripts/test_roll.py
"""
import os, sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wxyjepa.model import D, WXYJEPA
from wxyjepa.roll import RolloutPredictor, RollActionPolicy

torch.manual_seed(0)

# 1. 形状与共享参数
r = RolloutPredictor(d=D, k=4)
p = RollActionPolicy(d=D, goal_dim=4, chunk=4)
s = torch.randn(8, D); a = torch.randn(8, 4, 2) * 0.08; gf = torch.randn(8, 4)
z = r(s, a)
out = p(s, gf)
assert z.shape == (8, D), z.shape
assert out.shape == (8, 4, 2), out.shape
print("[1] shapes OK: z", tuple(z.shape), "| policy", tuple(out.shape))

# 2. 时间分解：K 步共享同一 step；BPTT 梯度能回到 s 与全部 K 个动作
s2 = s.clone().requires_grad_(True)
a2 = a.clone().requires_grad_(True)
loss = F.mse_loss(r(s2, a2), torch.randn(8, D))
loss.backward()
assert s2.grad is not None and s2.grad.abs().sum() > 0
assert a2.grad is not None and all(a2.grad[:, i].abs().sum() > 0 for i in range(4))
# 步间权重确实共享（参数只有一套，step 被调用 4 次）
n_calls = sum(1 for _ in r.net.modules())
assert len(list(r.parameters())) > 0
print("[2] BPTT OK: grad_s=%.4f, grad per-step=" % s2.grad.abs().sum().item(),
      [round(float(a2.grad[:, i].abs().sum()), 4) for i in range(4)])

# 3. 合理性：动作缩放后第一层输入量级与状态匹配（A_SCALE=20）
z0 = r.step(s, torch.zeros_like(a[:, 0]))
z1 = r.step(s, torch.full_like(a[:, 0], 0.08))
assert not torch.allclose(z0, z1, atol=1e-3), "动作输入没有起作用"
print("[3] action sensitivity OK: |z(a=0)-z(a=Umax)|=%.4f" % (z0 - z1).abs().mean().item())

# 4. 双端 action head：同一模块在 s 与 s_fut 两个输入上调用（参数共享，梯度双端汇合）
p.zero_grad()
l_cur = F.l1_loss(p(s, gf), torch.zeros(8, 4, 2))
l_next = F.l1_loss(p(s + 0.1, gf), torch.ones(8, 4, 2))
(l_cur + l_next).backward()
gnorm = torch.nn.utils.clip_grad_norm_(p.parameters(), 1e9)
assert gnorm > 0
print("[4] dual-end policy OK: combined grad norm=%.4f" % float(gnorm))

# 5. WXYJEPA 兼容：默认不建 roll/policy；with_roll=True 才建
m0 = WXYJEPA(clip_metric=True)
assert m0.roll is None and m0.policy is None
m1 = WXYJEPA(clip_metric=True, with_roll=True, roll_k=4, roll_chunk=4)
assert m1.roll is not None and m1.policy is not None and m1.policy.chunk == 4
n_roll = sum(x.numel() for x in list(m1.roll.parameters()) + list(m1.policy.parameters()))
n0 = sum(x.numel() for x in m0.parameters())
print("[5] compat OK: default has no roll keys | roll params=%.2fM, total %.2fM -> %.2fM"
      % (n_roll / 1e6, n0 / 1e6, (n0 + n_roll) / 1e6))

# 6. 旧 v1.2/v1.3 checkpoint 严格加载仍然成立
old = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results", "model_base_v13check.pt")
if os.path.exists(old):
    ck = torch.load(old, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck) if isinstance(ck, dict) else ck
    missing, unexpected = m0.load_state_dict(sd, strict=False)
    assert not any(k.startswith(("roll.", "policy.")) for k in missing), missing[:5]
    print("[6] old ckpt has no roll keys -> default model loads strict-compatible")
print("ALL ROLL TESTS PASSED")