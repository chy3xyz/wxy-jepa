"""在线自监督世界模型微调（Online Test-Time / Continual Adaptation）。

利用部署期间收集的无标注交互轨迹 (o_t, pos_t, a_t, o_{t+k}, pos_{t+k})，
在零专家动作标签、零外部奖励条件下，持续在线更新：
1. 物层多预测器集成 (m.pred + m.pred_ens)：自适应新域动力学与反事实认知不确定性校准；
2. 悲观价值头 (m.value_head)：融合无标注本体接触进度 / 潜空间目标推进与反事实负动作悲观间隔，
   在离线 50/50 回放与参数 L2 锚定下持续校准新域价值面、杜绝灾难性遗忘；
3. 可选零梯度通道统计对齐器 (OnlineInputStatAligner)：仅用 6 个滑动通道统计量（RGB 均值/标准差）
   平滑消除全局光照/曝光/色温漂移，完全不碰视觉编码器权重，零表征坍缩与零策略流形漂移。
"""

from collections import deque
import copy
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from .backbones import FrozenDINOv2SpatialBackbone, PretrainedResNetSpatialBackbone, ResNetSpatialBackbone
from .model import WXYJEPA


def _freeze_bn_eval(module: Optional[nn.Module]) -> None:
    """保持所有 BatchNorm 层处于 eval 模式，防止在线小 batch 微调漂移运行统计量。"""
    if module is None:
        return
    for sub in module.modules():
        if isinstance(sub, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            sub.eval()


class OnlineInputStatAligner:
    """零梯度在线 RGB 通道统计对齐器（6 统计量滑动光照/色温校准，Clean 域自动恒等）。"""

    def __init__(
        self,
        ref_mean: np.ndarray,
        ref_std: np.ndarray,
        *,
        momentum: float = 0.02,
        strength: float = 0.80,
        deadzone: float = 0.02,
    ) -> None:
        self.ref_mean = np.asarray(ref_mean, dtype=np.float32).reshape(1, 1, 3)
        self.ref_std = np.maximum(np.asarray(ref_std, dtype=np.float32).reshape(1, 1, 3), 1e-3)
        self.momentum = float(momentum)
        self.strength = float(strength)
        self.deadzone = float(deadzone)
        self.cur_mean = self.ref_mean.copy()
        self.cur_std = self.ref_std.copy()
        self.n_frames: int = 0

    @classmethod
    def from_images(cls, imgs_u8: np.ndarray, **kwargs) -> "OnlineInputStatAligner":
        """从离线参考 uint8 图像集 (N, H, W, 3) 估计标定均值与标准差。"""
        x = imgs_u8.astype(np.float32) / 255.0
        mean = x.mean(axis=(0, 1, 2))
        std = x.std(axis=(0, 1, 2))
        return cls(mean, std, **kwargs)

    def observe(self, img_u8: np.ndarray) -> None:
        """无标注观察一帧部署图像，更新在线滑动 RGB 统计量。"""
        x = img_u8.astype(np.float32) / 255.0
        m = x.mean(axis=(0, 1), keepdims=True)
        s = np.maximum(x.std(axis=(0, 1), keepdims=True), 1e-3)
        if self.n_frames == 0:
            self.cur_mean = m
            self.cur_std = s
        else:
            alpha = max(self.momentum, 1.0 / (self.n_frames + 1.0))
            self.cur_mean = (1.0 - alpha) * self.cur_mean + alpha * m
            self.cur_std = (1.0 - alpha) * self.cur_std + alpha * s
        self.n_frames += 1

    def transform(self, img_u8: np.ndarray) -> np.ndarray:
        """将部署图像按滑动统计平滑拉回离线参考通道分布；若几乎无漂移则恒等返回。"""
        if self.n_frames < 4:
            return img_u8
        drift = float(np.abs(self.cur_mean - self.ref_mean).mean() + np.abs(self.cur_std - self.ref_std).mean())
        if drift < self.deadzone:
            return img_u8
        x = img_u8.astype(np.float32) / 255.0
        scale = np.clip(self.ref_std / np.maximum(self.cur_std, 0.05), 0.5, 2.0)
        aligned = (x - self.cur_mean) * scale + self.ref_mean
        out = np.clip((1.0 - self.strength) * x + self.strength * aligned, 0.0, 1.0)
        return (out * 255.0).round().astype(np.uint8)


class OnlineTransitionBuffer:
    """部署期无标注交互转移环形缓冲区，存储 (o_t, pos_t, a_t, o_next, pos_next, prog)。"""

    def __init__(self, capacity: int = 2000) -> None:
        self.capacity = int(capacity)
        self._buf: Deque[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = deque(
            maxlen=self.capacity
        )

    def __len__(self) -> int:
        return len(self._buf)

    def add(
        self,
        o_t: np.ndarray,
        pos_t: np.ndarray,
        a_t: np.ndarray,
        o_next: np.ndarray,
        pos_next: np.ndarray,
        prog: float = -1.0,
    ) -> None:
        """存入一条无标注交互转移；prog>=0 为纯自监督进度（零外部奖励），-1 表示自动潜距离估计。"""
        self._buf.append(
            (
                np.asarray(o_t, dtype=np.uint8).copy(),
                np.asarray(pos_t, dtype=np.float32).copy(),
                np.asarray(a_t, dtype=np.float32).copy(),
                np.asarray(o_next, dtype=np.uint8).copy(),
                np.asarray(pos_next, dtype=np.float32).copy(),
                float(prog),
            )
        )

    def sample(self, bs: int, rng: np.random.Generator, device: torch.device) -> Dict[str, Tensor]:
        n = len(self._buf)
        if n == 0:
            raise RuntimeError("OnlineTransitionBuffer is empty")
        idx = rng.integers(0, n, size=min(bs, n))
        o_l, p_l, a_l, o2_l, p2_l, pr_l = [], [], [], [], [], []
        for i in idx:
            o, p, a, o2, p2, pr = self._buf[int(i)]
            o_l.append(o)
            p_l.append(p)
            a_l.append(a)
            o2_l.append(o2)
            p2_l.append(p2)
            pr_l.append(pr)
        o_t = torch.from_numpy(np.stack(o_l, axis=0)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
        o2_t = torch.from_numpy(np.stack(o2_l, axis=0)).permute(0, 3, 1, 2).float().div_(255.0).to(device)
        pos_t = torch.from_numpy(np.stack(p_l, axis=0)).to(device)
        pos2_t = torch.from_numpy(np.stack(p2_l, axis=0)).to(device)
        a_t = torch.from_numpy(np.stack(a_l, axis=0)).to(device)
        prog_t = torch.tensor(pr_l, dtype=torch.float32, device=device)
        return dict(o=o_t, pos=pos_t, a=a_t, o2=o2_t, pos2=pos2_t, prog=prog_t)


class OnlineWorldModelAdapter:
    """无标注在线自监督世界模型适配器（默认冻结视觉编码器，专注微调物层预测器集成与悲观价值头）。"""

    def __init__(
        self,
        model: WXYJEPA,
        fusion: Optional[nn.Module] = None,
        *,
        lr_world: float = 2e-4,
        lr_visual_head: float = 3e-5,
        anchor_weight: float = 5e-3,
        distill_weight: float = 2.0,
        adapt_visual_head: bool = False,
        adapt_trunk_last_stage: bool = False,
        capacity: int = 2000,
    ) -> None:
        self.model = model
        self.fusion = fusion
        self.anchor_weight = float(anchor_weight)
        self.distill_weight = float(distill_weight)
        self.adapt_visual_head = bool(adapt_visual_head)
        self.adapt_trunk_last_stage = bool(adapt_trunk_last_stage)
        self.buffer = OnlineTransitionBuffer(capacity=capacity)

        # 冻结只读参考模块：用于自监督 TD 锚定、物理坐标对齐与离线流形蒸馏
        self._ref_value = copy.deepcopy(model.value_head).eval() if model.value_head is not None else None
        self._ref_pred = copy.deepcopy(model.pred).eval()
        self._ref_enc = copy.deepcopy(model.enc).eval() if self.adapt_visual_head else None
        self._ref_fusion = copy.deepcopy(fusion).eval() if (self.adapt_visual_head and fusion is not None) else None
        for ref_mod in (self._ref_value, self._ref_pred, self._ref_enc, self._ref_fusion):
            if ref_mod is not None:
                for p in ref_mod.parameters():
                    p.requires_grad_(False)

        # 收集可在线微调参数：物层预测器集成 + 悲观价值头 (+ 可选轻量视觉适配头)
        world_params: List[nn.Parameter] = list(model.pred.parameters())
        if model.pred_ens is not None:
            world_params += list(model.pred_ens.parameters())
        if model.value_head is not None:
            world_params += list(model.value_head.parameters())

        vis_params: List[nn.Parameter] = []
        if self.adapt_visual_head:
            if isinstance(model.enc, PretrainedResNetSpatialBackbone):
                vis_params += list(model.enc.head_parameters())
                if self.adapt_trunk_last_stage:
                    vis_params += list(model.enc.layer3.parameters()) + list(model.enc.layer4.parameters())
            elif isinstance(model.enc, FrozenDINOv2SpatialBackbone):
                vis_params += list(model.enc.head_parameters())
            elif isinstance(model.enc, ResNetSpatialBackbone):
                vis_params += list(model.enc.kp_conv.parameters()) + list(model.enc.proj.parameters())
            else:
                vis_params += list(model.enc.parameters())
            if fusion is not None:
                vis_params += list(fusion.parameters())

        self._world_params: List[nn.Parameter] = world_params
        self._vis_params: List[nn.Parameter] = vis_params
        self._adapt_params: List[nn.Parameter] = world_params + vis_params
        self._anchor_weights: List[Tensor] = [p.detach().clone().cpu() for p in self._adapt_params]

        param_groups = [{"params": world_params, "lr": float(lr_world)}]
        if vis_params:
            param_groups.append({"params": vis_params, "lr": float(lr_visual_head)})
        self._opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
        self.total_updates: int = 0
        self.rollbacks: int = 0

    def _encode_fused(self, o: Tensor, pos: Tensor, use_target: bool = False) -> Tensor:
        s_img = self.model.enc_t(o) if use_target else self.model.enc(o)
        if self.fusion is not None:
            return self.fusion(s_img, pos)
        return s_img

    @torch.no_grad()
    def _encode_ref(self, o: Tensor, pos: Tensor) -> Tensor:
        assert self._ref_enc is not None
        s_img = self._ref_enc(o)
        if self._ref_fusion is not None:
            return self._ref_fusion(s_img, pos)
        return s_img

    def _anchor_loss(self, device: torch.device) -> Tensor:
        if self.anchor_weight <= 0.0:
            return torch.tensor(0.0, device=device)
        acc = torch.tensor(0.0, device=device)
        n_el = 0
        for p, p0 in zip(self._adapt_params, self._anchor_weights):
            diff = p - p0.to(device=device, dtype=p.dtype)
            acc = acc + diff.pow(2).sum()
            n_el += diff.numel()
        return self.anchor_weight * (acc / max(1, n_el))

    def _snapshot(self) -> Tuple[List[Tensor], List[Tensor]]:
        return (
            [p.detach().clone() for p in self._adapt_params],
            [p.detach().clone() for p in self.model.enc_t.parameters()],
        )

    def _restore(self, snap: Tuple[List[Tensor], List[Tensor]]) -> None:
        adapt_snap, enct_snap = snap
        with torch.no_grad():
            for p, s in zip(self._adapt_params, adapt_snap):
                p.copy_(s)
            for p, s in zip(self.model.enc_t.parameters(), enct_snap):
                p.copy_(s)

    def adapt(
        self,
        *,
        device: torch.device,
        s_goal: Tensor,
        steps: int = 50,
        bs: int = 32,
        offline_sampler: Optional[Callable[[int, np.random.Generator, torch.device], Dict[str, Tensor]]] = None,
        offline_ratio: float = 0.5,
        seed: int = 0,
        safety_gate: bool = True,
    ) -> Dict[str, float]:
        """利用在线无标注缓冲（+可选离线回放）执行纯自监督在线微调。"""
        if len(self.buffer) < 4:
            return {"skipped": 1.0, "buffer_size": float(len(self.buffer))}

        rng = np.random.default_rng(seed + self.total_updates)
        self.model.to(device)
        if self.fusion is not None:
            self.fusion.to(device)
        for ref_mod in (self._ref_value, self._ref_pred, self._ref_enc, self._ref_fusion):
            if ref_mod is not None:
                ref_mod.to(device).eval()
        sg_base = s_goal.to(device).detach()

        # 仅开放 _adapt_params 梯度，严格冻结 enc(默认)/act_idm/meaning/flow/proposal 等锚定模块
        orig_req = {id(p): p.requires_grad for p in self.model.parameters()}
        adapt_ids = {id(p) for p in self._adapt_params}
        for p in self.model.parameters():
            p.requires_grad_(id(p) in adapt_ids)
        if self.fusion is not None:
            for p in self.fusion.parameters():
                p.requires_grad_(id(p) in adapt_ids)

        pre_snap = self._snapshot() if safety_gate else None
        val_batch = self.buffer.sample(min(64, len(self.buffer)), rng, device)
        with torch.no_grad():
            self.model.eval()
            if self.fusion is not None:
                self.fusion.eval()
            s_v = self._encode_fused(val_batch["o"], val_batch["pos"], use_target=False)
            s2_v = self._encode_fused(val_batch["o2"], val_batch["pos2"], use_target=True)
            pre_pred_mse = float(F.mse_loss(self.model.pred(s_v, val_batch["a"]), s2_v).item())
            pre_ens_mse = float((self.model.predict_ensemble(s_v, val_batch["a"]) - s2_v.unsqueeze(0)).pow(2).mean().item())

        self.model.train()
        if self.fusion is not None:
            self.fusion.train()
        _freeze_bn_eval(self.model)
        _freeze_bn_eval(self.fusion)

        last_pred, last_val, last_distill = 0.0, 0.0, 0.0
        for _ in range(steps):
            has_off = offline_sampler is not None and offline_ratio > 0.0
            if has_off:
                bs_off = max(1, int(round(bs * offline_ratio)))
                bs_on = max(1, bs - bs_off)
                b_on = self.buffer.sample(bs_on, rng, device)
                b_off = offline_sampler(bs_off, rng, device)
                o = torch.cat([b_on["o"], b_off["o"]], dim=0)
                pos = torch.cat([b_on["pos"], b_off["pos"]], dim=0)
                a = torch.cat([b_on["a"], b_off["a"]], dim=0)
                o2 = torch.cat([b_on["o2"], b_off["o2"]], dim=0)
                pos2 = torch.cat([b_on["pos2"], b_off["pos2"]], dim=0)
                prog_on = b_on["prog"]
            else:
                b_on = self.buffer.sample(bs, rng, device)
                bs_on = b_on["o"].shape[0]
                o, pos, a, o2, pos2 = b_on["o"], b_on["pos"], b_on["a"], b_on["o2"], b_on["pos2"]
                prog_on = b_on["prog"]

            cur_bs = o.shape[0]
            if self.adapt_visual_head:
                s = self._encode_fused(o, pos, use_target=False)
                s2_on = self._encode_fused(o2, pos2, use_target=False)
            else:
                with torch.no_grad():
                    s = self._encode_fused(o, pos, use_target=False)
                    s2_on = self._encode_fused(o2, pos2, use_target=False)
            with torch.no_grad():
                s2_t = self._encode_fused(o2, pos2, use_target=True)

            # 反事实负动作（批内打乱 + 噪声扰动）
            perm = torch.randperm(cur_bs, device=device)
            half = cur_bs // 2
            a_noisy = (a + 0.30 * torch.randn_like(a)).clamp(-1.0, 1.0)
            a_neg = torch.cat([a[perm[:half]], a_noisy[half:]], dim=0)

            # 1) 物层多预测器集成在 s.detach() 上自监督更新（零视觉表征坍缩风险）
            s_det = s.detach()
            ens_p = self.model.predict_ensemble(s_det, a)
            ens_neg = self.model.predict_ensemble(s_det, a_neg)
            l_pred_list, l_cf_list = [], []
            for mi in range(ens_p.shape[0]):
                err_pos = (ens_p[mi] - s2_t).pow(2).mean(dim=1)
                err_neg = (ens_neg[mi] - s2_t).pow(2).mean(dim=1)
                l_pred_list.append(err_pos.mean())
                l_cf_list.append(F.relu(err_pos - err_neg + 0.08).mean())
            l_pred = torch.stack(l_pred_list).mean()
            l_cf = torch.stack(l_cf_list).mean()

            # 2) 可选视觉适配头（默认关闭以保持策略流形 100% 锁定）
            if self.adapt_visual_head:
                l_vis_fwd = F.mse_loss(self._ref_pred(s[:bs_on], a[:bs_on]), s2_t[:bs_on])
                l_idm = (
                    F.mse_loss(self.model.act_idm(torch.cat([s, s2_on], dim=-1)), a)
                    if self.model.act_idm is not None
                    else s.new_tensor(0.0)
                )
                if has_off and self._ref_enc is not None:
                    ref_s_off = self._encode_ref(o[bs_on:], pos[bs_on:])
                    ref_s2_off = self._encode_ref(o2[bs_on:], pos2[bs_on:])
                    l_distill = 0.5 * (F.mse_loss(s[bs_on:], ref_s_off) + F.mse_loss(s2_on[bs_on:], ref_s2_off))
                else:
                    l_distill = s.new_tensor(0.0)
            else:
                l_vis_fwd = s.new_tensor(0.0)
                l_idm = s.new_tensor(0.0)
                l_distill = s.new_tensor(0.0)

            # 3) 悲观价值头纯自监督校准：
            #    - 离线样本锚定原始参考价值 _ref_value 防遗忘；
            #    - 在线样本融合无标注本体物理阶段进度 prog_on（若未提供则退化为潜距离推进调制）
            #      + 反事实负动作悲观压制，让价值头在新域学会区分真推进与空抓/停滞。
            if self.model.value_head is not None and self._ref_value is not None:
                sg = sg_base.expand(cur_bs, -1)
                with torch.no_grad():
                    v_ref = self._ref_value(s2_t, sg).clamp(0.0, 1.0)
                    v_tgt = v_ref.clone()
                    # 在线样本自监督目标调制
                    has_prog = prog_on >= 0.0
                    d_cur = (s_det[:bs_on] - sg[:bs_on]).pow(2).mean(dim=1).sqrt()
                    d_nxt = (s2_t[:bs_on] - sg[:bs_on]).pow(2).mean(dim=1).sqrt()
                    latent_tgt = (v_ref[:bs_on] + 0.15 * torch.tanh((d_cur - d_nxt) * 4.0)).clamp(0.0, 1.0)
                    proprio_tgt = (0.35 * v_ref[:bs_on] + 0.65 * prog_on.clamp(0.0, 1.0)).clamp(0.0, 1.0)
                    v_tgt[:bs_on] = torch.where(has_prog, proprio_tgt, latent_tgt)
                l_val = self.model.value_head.pessimistic_loss(
                    ens_p[0].detach(), ens_neg[0].detach(), sg, v_tgt, margin=0.25, neg_weight=0.6
                )
            else:
                l_val = s.new_tensor(0.0)

            l_anc = self._anchor_loss(device)
            loss = (
                l_pred
                + 0.25 * l_cf
                + 0.40 * l_vis_fwd
                + 0.60 * l_idm
                + self.distill_weight * l_distill
                + 0.80 * l_val
                + l_anc
            )

            self._opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._adapt_params, 1.0)
            self._opt.step()
            if self.adapt_visual_head:
                self.model.ema_update(0.995)

            last_pred = float(l_pred.item())
            last_val = float(l_val.item())
            last_distill = float(l_distill.item())

        # 安全门控校验：更新后验证前向预测误差若恶化则自动回滚
        rolled_back = False
        with torch.no_grad():
            self.model.eval()
            if self.fusion is not None:
                self.fusion.eval()
            s_v2 = self._encode_fused(val_batch["o"], val_batch["pos"], use_target=False)
            s2_v2 = self._encode_fused(val_batch["o2"], val_batch["pos2"], use_target=True)
            post_pred_mse = float(F.mse_loss(self.model.pred(s_v2, val_batch["a"]), s2_v2).item())
            post_ens_mse = float((self.model.predict_ensemble(s_v2, val_batch["a"]) - s2_v2.unsqueeze(0)).pow(2).mean().item())
            if safety_gate and pre_snap is not None and post_pred_mse > pre_pred_mse * 1.25 + 1e-4:
                self._restore(pre_snap)
                self.rollbacks += 1
                rolled_back = True
                post_pred_mse = pre_pred_mse
                post_ens_mse = pre_ens_mse

        # 恢复原始 requires_grad 并切回 eval
        for p in self.model.parameters():
            if id(p) in orig_req:
                p.requires_grad_(orig_req[id(p)])
        self.model.eval()
        if self.fusion is not None:
            self.fusion.eval()
        self.total_updates += 1

        return {
            "buffer_size": float(len(self.buffer)),
            "pre_pred_mse": round(pre_pred_mse, 5),
            "post_pred_mse": round(post_pred_mse, 5),
            "pre_ens_mse": round(pre_ens_mse, 5),
            "post_ens_mse": round(post_ens_mse, 5),
            "last_pred": round(last_pred, 5),
            "last_val": round(last_val, 5),
            "last_distill": round(last_distill, 5),
            "rolled_back": 1.0 if rolled_back else 0.0,
        }
