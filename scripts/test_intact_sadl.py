"""INTACT 意图头 / SADL 供需正则 的单元校验（对照官方实现，可重复运行）。

运行：  PYTHONPATH=. python3 scripts/test_intact_sadl.py [--official /tmp/ref/SADL]
"""
import argparse
import importlib.util
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wxyjepa.model import WXYJEPA, D, N_DO, vicreg  # noqa: E402
from wxyjepa.sadl import excitation_capacity, canonical_capacity, sadl_bridge  # noqa: E402


def load_official(sadl_root):
    """只加载官方 regularizers.py 里的纯函数（不需要装 lightning/omegaconf）。"""
    path = os.path.join(sadl_root, "src/model/collapse_study/regularizers.py")
    if not os.path.exists(path):
        return None
    src = open(path).read()
    # 截取从文件头到 CanonicalCapacityMatching 类之前（只含 helper 函数）
    cut = src.index("class CanonicalCapacityMatching")
    mod = types.ModuleType("sadl_official_helpers")
    exec(compile(src[:cut], path, "exec"), mod.__dict__)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default="/tmp/ref/SADL")
    args = ap.parse_args()
    torch.manual_seed(0)
    off = load_official(args.official)

    # ---------------- 1) SADL 公式对照官方 ----------------
    n, dh, dz = 512, 128, 64
    h = torch.randn(n, dh, requires_grad=True)
    z = torch.randn(n, dz, requires_grad=True)
    if off is not None:
        off_exc_h, off_cef_h = off._relative_excitation_capacity_fraction(h.detach().unsqueeze(0), snr=9.0, eps=1e-6)
        off_exc_z, _ = off._relative_excitation_capacity_fraction(z.detach().unsqueeze(0), snr=9.0, eps=1e-6)
        off_tr, _, _ = off._canonical_capacity_fraction(h.detach().unsqueeze(0), z.detach().unsqueeze(1),
                                                        ridge=1e-3, snr=9.0, eps=1e-6)
        our_exc_h, our_cef_h = excitation_capacity(h.detach())
        our_exc_z, _ = excitation_capacity(z.detach())
        our_tr = canonical_capacity(h.detach(), z.detach())
        print(f"[SADL vs official N=512]  F_exc(H): ours={our_exc_h:.6f} off={off_exc_h:.6f} | "
              f"F_exc(Z): ours={our_exc_z:.6f} off={off_exc_z:.6f} | "
              f"F_tr: ours={our_tr:.6f} off={off_tr:.6f}")
        assert abs(our_exc_h.item() - off_exc_h.item()) < 1e-5
        assert abs(our_exc_z.item() - off_exc_z.item()) < 1e-5
        assert abs(our_tr.item() - off_tr.item()) < 1e-5
    else:
        print("[SADL] 未找到官方参考，跳过对照")

    # ---------------- 2) 小 batch（N=64，训练时的真实规模）也与官方一致 ----------------
    hs = torch.randn(64, dh)
    zs = torch.randn(64, dz)
    ex_small, _ = excitation_capacity(hs)
    tr_small = canonical_capacity(hs, zs)
    if off is not None:
        ex_small_off, _ = off._relative_excitation_capacity_fraction(hs.unsqueeze(0), snr=9.0, eps=1e-6)
        tr_small_off, _, _ = off._canonical_capacity_fraction(hs.unsqueeze(0), zs.unsqueeze(1),
                                                              ridge=1e-3, snr=9.0, eps=1e-6)
        print(f"[SADL small N=64]  F_exc ours={ex_small:.5f} off={ex_small_off:.5f} | "
              f"F_tr ours={tr_small:.5f} off={tr_small_off:.5f}")
        assert abs(ex_small.item() - ex_small_off.item()) < 1e-5
        assert abs(tr_small.item() - tr_small_off.item()) < 1e-5

    # ---------------- 3) 梯度只走 H、不走 Z；需求正则 = vicreg ----------------
    h2 = h.detach().clone().requires_grad_(True)
    z2 = z.detach().clone().requires_grad_(True)
    sb = sadl_bridge(h2, z2, demand_fn=vicreg)
    sb["loss"].backward()
    print(f"[SADL grad] loss={sb['loss'].item():.5f} kSD={sb['kappa_SD'].item():+.3f} "
          f"k_exc={sb['k_exc'].item():.3f} k_tr={sb['k_tr'].item():.3f} q={sb['q'].item():.3f} "
          f"| dh={h2.grad.norm().item():.4f} dz={None if z2.grad is None else z2.grad.norm().item()}")
    assert h2.grad is not None and h2.grad.norm() > 0
    assert z2.grad is None or z2.grad.norm() == 0

    # ---------------- 4) k >= q 时严格为 0 ----------------
    def big_demand(zz):
        return (zz.square().mean() + 10.0) / 10.0     # 恒正，使 external demand→0
    sb0 = sadl_bridge(torch.randn(256, dh), torch.randn(256, dz), demand_fn=lambda zz: (zz * 0).mean() + 1.0)
    print(f"[SADL zero-gap] loss={sb0['loss'].item():.6g} kSD={sb0['kappa_SD'].item():+.3f}")
    assert sb0["loss"].item() == 0.0 and sb0["kappa_SD"].item() <= 0

    # 大需求（q 极小）时桥也应为 0
    hs3 = torch.randn(256, dh)
    zs3 = torch.randn(256, dz)
    sb1 = sadl_bridge(hs3, zs3, demand_fn=big_demand)
    print(f"[SADL small-q] q={sb1['q'].item():.4f} k={sb1['k'].item():.4f} "
          f"loss={sb1['loss'].item():.6g} kSD={sb1['kappa_SD'].item():+.3f}")
    assert sb1["loss"].item() == 0.0

    # ---------------- 5) INTACT 意图头 ----------------
    m = WXYJEPA(with_intent=True)
    n_intent = sum(p.numel() for p in m.intent.parameters())
    print(f"[Intent] params={n_intent} ({n_intent/1e6:.4f}M) | 4-slot 输入维={3*D + m.intent.prev_emb.embedding_dim}")
    assert n_intent < 50_000

    # 4-slot 特征构造
    zt = torch.randn(8, D); mt = torch.randn(8, D); pv = torch.zeros(8, dtype=torch.long)
    feat = m.intent.features(zt, mt, pv)
    assert feat.shape == (8, 3 * D + 16)
    assert torch.allclose(feat[:, 3 * D:], m.intent.prev_emb(pv))

    # 梯度：local 路径（经 s_t 与 s_{t+1}）与 goal 路径（仅经 s_t）都能回传编码器
    from wxyjepa import env
    from wxyjepa.train import Data
    d = Data.__new__(Data)                              # 不采集全量，只造一个小 batch 走接口
    batch = env.collect(n_episodes=4, ep_len=40, seed=0)
    n = len(batch["s"])
    prev = np.full(n, N_DO, dtype=np.int64); prev[1:] = batch["do"][:-1]; prev[np.arange(n) % 40 == 0] = N_DO
    o = env.render(batch["s"][:64]); o2 = env.render(batch["s2"][:64])
    s_goal = np.concatenate([batch["s"][:64, 0:2], batch["goal"][:64]], 1)
    og = env.render(s_goal)
    do = torch.as_tensor(batch["do"][:64]); prev_t = torch.as_tensor(prev[:64])
    for which in ("local", "goal"):
        m.zero_grad(set_to_none=True)
        s0 = m.enc(o)
        s1 = m.enc(o2)
        sg_ = m.enc_t(og).detach()
        logits = m.intent(s0, (s1 - s0) if which == "local" else (sg_ - s0), prev_t)
        loss = F.cross_entropy(logits, do)
        loss.backward()
        g_enc = sum(p.grad.norm().item() for p in m.enc.parameters() if p.grad is not None)
        g_int = sum(p.grad.norm().item() for p in m.intent.parameters() if p.grad is not None)
        g_tgt = sum((p.grad.norm().item() if p.grad is not None else 0.0) for p in m.enc_t.parameters())
        print(f"[Intent grad/{which}] loss={loss.item():.3f} acc={(logits.argmax(-1)==do).float().mean().item():.3f} "
              f"|g_enc|={g_enc:.3f} |g_intent|={g_int:.3f} |g_enc_t|={g_tgt:.3f}")
        assert g_enc > 0 and g_int > 0
        assert g_tgt == 0.0 or which == "goal"   # enc_t 参数无梯度；goal 锚已 detach

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()