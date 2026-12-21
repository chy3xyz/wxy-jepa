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


def _ref_excitation_capacity(x, snr=9.0, eps=1e-6):
    """自包含参考实现（用对称特征值分解交叉校验 slogdet 实现，不再依赖外部目录）。"""
    flat = x.reshape(-1, x.shape[-1]).double()
    n, d = flat.shape
    c = flat - flat.mean(dim=0, keepdim=True)
    cov = (c.T @ c) / float(n)
    energy = flat.square().mean().clamp_min(eps)
    eig = torch.linalg.eigvalsh(cov / energy).clamp_min(0.0)
    cap = (torch.log1p(snr * eig).sum() / (d * np.log1p(snr))).clamp(0.0, 1.0)
    cef = (cov.diagonal().mean() / energy).clamp(0.0, 1.0)
    return cap.float(), cef.float()


def _ref_canonical_capacity(h, z, ridge=1e-3, snr=9.0, eps=1e-6):
    """自包含参考实现（用广义特征值 / SVD 交叉校验 Cholesky CCA 实现）。"""
    hf = h.reshape(-1, h.shape[-1]).double()
    zf = z.reshape(-1, z.shape[-1]).double()
    n = hf.shape[0]
    hc = hf - hf.mean(dim=0, keepdim=True)
    zc = zf - zf.mean(dim=0, keepdim=True)
    sh = (hc.T @ hc) / float(n)
    sz = (zc.T @ zc) / float(n)
    shz = (hc.T @ zc) / float(n)
    ah = sh + ridge * sh.diagonal().mean().clamp_min(eps) * torch.eye(hf.shape[1], dtype=torch.float64)
    az = sz + ridge * sz.diagonal().mean().clamp_min(eps) * torch.eye(zf.shape[1], dtype=torch.float64)
    eh, uh = torch.linalg.eigh(ah)
    ez, uz = torch.linalg.eigh(az)
    wh = uh @ torch.diag(eh.clamp_min(1e-12).rsqrt()) @ uh.T
    wz = uz @ torch.diag(ez.clamp_min(1e-12).rsqrt()) @ uz.T
    svals = torch.linalg.svdvals(wh @ shz @ wz).clamp(0.0, 1.0)
    rank = min(hf.shape[1], zf.shape[1])
    cap = (torch.log1p(snr * (svals ** 2)).sum() / (rank * np.log1p(snr))).clamp(0.0, 1.0)
    return cap.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", default="")
    args = ap.parse_args()
    torch.manual_seed(0)
    off = load_official(args.official) if args.official else None

    # ---------------- 1) SADL 公式对照（官方或内联独立特征值参考实现） ----------------
    n, dh, dz = 512, 128, 64
    h = torch.randn(n, dh, requires_grad=True)
    z = torch.randn(n, dz, requires_grad=True)
    our_exc_h, our_cef_h = excitation_capacity(h.detach())
    our_exc_z, _ = excitation_capacity(z.detach())
    our_tr = canonical_capacity(h.detach(), z.detach())
    if off is not None:
        ref_exc_h, ref_cef_h = off._relative_excitation_capacity_fraction(h.detach().unsqueeze(0), snr=9.0, eps=1e-6)
        ref_exc_z, _ = off._relative_excitation_capacity_fraction(z.detach().unsqueeze(0), snr=9.0, eps=1e-6)
        ref_tr, _, _ = off._canonical_capacity_fraction(h.detach().unsqueeze(0), z.detach().unsqueeze(1),
                                                        ridge=1e-3, snr=9.0, eps=1e-6)
        src_name = "official"
    else:
        ref_exc_h, ref_cef_h = _ref_excitation_capacity(h.detach())
        ref_exc_z, _ = _ref_excitation_capacity(z.detach())
        ref_tr = _ref_canonical_capacity(h.detach(), z.detach())
        src_name = "inline-ref"
    print(f"[SADL vs {src_name} N=512]  F_exc(H): ours={our_exc_h:.6f} ref={ref_exc_h:.6f} | "
          f"F_exc(Z): ours={our_exc_z:.6f} ref={ref_exc_z:.6f} | "
          f"F_tr: ours={our_tr:.6f} ref={ref_tr:.6f}")
    assert abs(our_exc_h.item() - ref_exc_h.item()) < 1e-5
    assert abs(our_cef_h.item() - ref_cef_h.item()) < 1e-5
    assert abs(our_exc_z.item() - ref_exc_z.item()) < 1e-5
    assert abs(our_tr.item() - ref_tr.item()) < 1e-5

    # ---------------- 2) 小 batch（N=64，训练时的真实规模）也与参考一致 ----------------
    hs = torch.randn(64, dh)
    zs = torch.randn(64, dz)
    ex_small, _ = excitation_capacity(hs)
    tr_small = canonical_capacity(hs, zs)
    if off is not None:
        ex_small_ref, _ = off._relative_excitation_capacity_fraction(hs.unsqueeze(0), snr=9.0, eps=1e-6)
        tr_small_ref, _, _ = off._canonical_capacity_fraction(hs.unsqueeze(0), zs.unsqueeze(1),
                                                              ridge=1e-3, snr=9.0, eps=1e-6)
    else:
        ex_small_ref, _ = _ref_excitation_capacity(hs)
        tr_small_ref = _ref_canonical_capacity(hs, zs)
    print(f"[SADL small N=64]  F_exc ours={ex_small:.5f} ref={ex_small_ref:.5f} | "
          f"F_tr ours={tr_small:.5f} ref={tr_small_ref:.5f}")
    assert abs(ex_small.item() - ex_small_ref.item()) < 1e-5
    assert abs(tr_small.item() - tr_small_ref.item()) < 1e-5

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