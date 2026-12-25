"""端到端集成测试：v2.1 JEPA 生态扩展（PatchViT 骨干、时序预测器 + VICReg/SIGReg、Quasimetric + GoalValueHead、GMM/FlowMatching 多模态提议器 + Bundle 往返）。"""

import tempfile

import numpy as np
import torch

from wxyjepa import (
    CausalTemporalPredictor,
    ContinuousFormLayer,
    DomainAdapter,
    EpisodeBuffer,
    FlowMatchingActionHead,
    GMMActionHead,
    GoalValueHead,
    ModelConfig,
    MultiStepLatentMPC,
    OnlineInputStatAligner,
    OnlineTransitionBuffer,
    OnlineWorldModelAdapter,
    PatchViTBackbone,
    PlanConfig,
    PretrainedResNetSpatialBackbone,
    QuasimetricMeaning,
    ResNetSpatialBackbone,
    SpatialSoftmax,
    TemporalFlowActionHead,
    WXYAgent,
    WXYJEPA,
    WXYPlanner,
    WXYTrainer,
    build_backbone,
    build_model_from_config,
    export_program,
    extract_aloha_contact_phases,
    filter_in_manifold,
    load_bundle,
    save_bundle,
    sigreg_isotropic_loss,
    vicreg_loss,
)


def test_patch_vit_backbone_end_to_end_bundle_roundtrip():
    """PatchViTBackbone 接入 WXYJEPA + Bundle 保存/重载 + WXYAgent 推理全闭环。"""
    cfg = ModelConfig(
        env="pusht",
        cin=3,
        obs=96,
        a_dim=4,
        backbone="patch_vit",
        with_temporal=True,
        with_quasimetric=True,
        with_value_head=True,
        proposal_head="gmm",
        no_priv_state=True,
    ).validate()
    m = build_model_from_config(cfg)
    assert isinstance(m.enc, PatchViTBackbone)
    assert isinstance(m.temporal_pred, CausalTemporalPredictor)
    assert isinstance(m.quasimetric, QuasimetricMeaning)
    assert isinstance(m.value_head, GoalValueHead)
    assert isinstance(m.proposal, GMMActionHead)

    with tempfile.TemporaryDirectory() as td:
        save_bundle(td, m, model_cfg=cfg, plan_cfg=PlanConfig(mode="proposal_guarded", top_k=12))
        m2, cfg2, pcfg2, _ = load_bundle(td, device="cpu", strict=True)
        assert cfg2.backbone == "patch_vit"
        assert cfg2.proposal_head == "gmm"
        assert cfg2.with_quasimetric and cfg2.with_value_head and cfg2.with_temporal

        agent = WXYAgent.from_bundle(td, device="cpu")
        obs = np.random.rand(3, 96, 96).astype(np.float32)
        goal_obs = np.random.rand(3, 96, 96).astype(np.float32)
        res = agent.act(obs, goal_obs, mode="proposal_guarded")
        assert res.action.shape == (4,)
        assert np.all(np.isfinite(res.action))

        res_q = agent.act(obs, goal_obs, mode="quasimetric")
        assert res_q.action.shape == (4,)
        assert np.all(np.isfinite(res_q.action))


def test_temporal_vicreg_sigreg_training_step():
    """CausalTemporalPredictor + VICReg/SIGReg 反坍缩梯度回传测试。"""
    pred = CausalTemporalPredictor(z_dim=64, a_dim=3, d_model=64, n_heads=4, n_layers=1, max_ctx=4)
    s_hist = torch.randn(6, 3, 64, requires_grad=True)
    a_seq = torch.randn(6, 5, 3)
    traj = pred.rollout(s_hist, a_seq)
    assert traj.shape == (6, 5, 64)

    l_vic, _ = vicreg_loss(traj[:, 0], traj[:, 1])
    l_sig, _ = sigreg_isotropic_loss(traj.reshape(-1, 64))
    (l_vic + l_sig).backward()
    assert s_hist.grad is not None and torch.isfinite(s_hist.grad).all()


def test_quasimetric_axioms_and_flow_matching_planner():
    """Quasimetric 严格公理校验 + FlowMatchingActionHead 接入 WXYPlanner 守门推理。"""
    qm = QuasimetricMeaning(z_dim=64)
    x = torch.randn(64, 64)
    y = torch.randn(64, 64)
    z = torch.randn(64, 64)
    with torch.no_grad():
        assert float(qm.dist(x, x).abs().max()) < 1e-6
        assert float(qm.dist(x, y).min()) >= 0.0
        assert float((qm.dist(x, z) - qm.dist(x, y) - qm.dist(y, z)).max()) <= 1e-5
        assert float((qm.dist(x, y) - qm.dist(y, x)).abs().mean()) > 1e-4

    cfg = ModelConfig(cin=2, obs=32, a_dim=2, proposal_head="flow", with_quasimetric=True).validate()
    m = build_model_from_config(cfg)
    assert isinstance(m.proposal, FlowMatchingActionHead)
    planner = WXYPlanner(m, plan_cfg=PlanConfig(mode="proposal_guarded", top_k=10), u_max=0.08, device="cpu")
    obs = torch.rand(1, 2, 32, 32)
    goal_obs = torch.rand(1, 2, 32, 32)
    res = planner.plan_step(obs, goal_obs, state=torch.zeros(1, 4), goal=torch.zeros(1, 2))
    assert res.action.shape == (2,)
    assert np.all(np.abs(res.action) <= 0.08 + 1e-6)


def test_v21_full_trainer_temporal_agent_and_vit_pt2_export():
    """全链路回归：WXYTrainer.fit_all(无像素重构+SIGReg+全部v2.1头) -> WXYAgent(mppi_temporal滑窗) -> PatchViT .pt2导出。"""
    cfg = ModelConfig(
        env="push",
        cin=2,
        obs=32,
        a_dim=2,
        backbone="patch_vit",
        with_temporal=True,
        with_quasimetric=True,
        with_value_head=True,
        proposal_head="gmm",
        no_priv_state=True,
    ).validate()

    buf = EpisodeBuffer.collect(DomainAdapter("push").domain, n_episodes=6, ep_len=12, seed=0)

    trainer = WXYTrainer(cfg, device="cpu", lr=1e-3, seed=0)
    hist = trainer.fit_all(
        buf,
        s1_steps=3,
        s2_steps=3,
        s3_steps=3,
        bs=4,
        dec_w=0.0,
        sigreg_w=0.1,
        slow_feat_w=0.05,
    )
    assert all(np.isfinite(v) for stage in ("s1", "s2", "s3") for v in hist[stage])

    with tempfile.TemporaryDirectory() as td:
        bdir = f"{td}/bundle"
        trainer.export_bundle(bdir, plan_cfg=PlanConfig(mode="mppi_temporal"))
        agent = WXYAgent.from_bundle(bdir, device="cpu")
        obs = torch.rand(2, 32, 32)
        goal_obs = torch.rand(2, 32, 32)
        for _ in range(4):
            r = agent.act(obs, goal_obs, mode="mppi_temporal")
            assert r.action.shape == (2,) and np.all(np.isfinite(r.action))
        assert len(agent._s_hist) == 4
        agent.reset()
        assert len(agent._s_hist) == 0

        pt2_path = f"{td}/vit_qm.pt2"
        _, max_diff = export_program(
            trainer.model,
            pt2_path,
            obs_shape=(2, 32, 32),
            a_dim=2,
            k=8,
            use_quasimetric=True,
            device="cpu",
        )
        assert max_diff < 1e-4


def test_resnet_spatial_backbone_and_spatial_softmax():
    """ResNetSpatialBackbone + SpatialSoftmax 坐标范围校验、模型集成与 Bundle 往返。"""
    sm = SpatialSoftmax(temperature=0.5)
    feat = torch.zeros(1, 2, 5, 5)
    feat[0, 0, 0, 0] = 50.0  # top-left -> (-1, -1)
    feat[0, 1, 4, 4] = 50.0  # bottom-right -> (+1, +1)
    kp = sm(feat)
    assert kp.shape == (1, 4)
    assert torch.allclose(kp[0], torch.tensor([-1.0, 1.0, -1.0, 1.0]), atol=1e-4)

    cfg = ModelConfig(
        env="pusht",
        cin=3,
        obs=84,
        a_dim=2,
        backbone="resnet_spatial",
        proposal_head="gmm",
        with_value_head=True,
    ).validate()
    model = build_model_from_config(cfg)
    assert isinstance(model.enc, ResNetSpatialBackbone)
    x = torch.rand(2, 3, 84, 84)
    z, tokens = model.enc.forward_tokens(x)
    assert z.shape == (2, model.enc.out_dim) and torch.isfinite(z).all()
    assert tokens.ndim == 3 and tokens.shape[0] == 2

    with tempfile.TemporaryDirectory() as td:
        save_bundle(td, model, model_cfg=cfg)
        loaded, loaded_cfg, _, _ = load_bundle(td, device="cpu", strict=True)
        assert loaded_cfg.backbone == "resnet_spatial"
        assert isinstance(loaded.enc, ResNetSpatialBackbone)
        with torch.no_grad():
            assert torch.allclose(model.enc(x), loaded.enc(x), atol=1e-6)


def test_v4_temporal_flow_pessimistic_value_and_predictor_scale():
    """v4 核心改良回归：Predictor action_scale/LayerNorm、d=128 集成、1D Temporal Flow + Heun、流形过滤与悲观价值校准。"""
    m = WXYJEPA(
        cin=6,
        obs=84,
        a_dim=32,
        d=128,
        backbone="resnet_spatial",
        n_ens=3,
        action_scale=1.0,
        pred_hidden=256,
        pred_norm=True,
        with_value_head=True,
        proposal_head="gmm",
        gmm_modes=8,
        gmm_hidden=256,
    )
    assert m.pred.action_scale == 1.0
    assert m.pred_ens is not None and len(m.pred_ens) == 2

    s = torch.randn(4, 128)
    s_g = torch.randn(4, 128)
    a = torch.rand(4, 32) * 2.0 - 1.0
    ens_p = m.predict_ensemble(s, a)
    assert ens_p.shape == (3, 4, 128) and torch.isfinite(ens_p).all()

    p_neg = m.pred(s, -a)
    l_pess = m.value_head.pessimistic_loss(ens_p[0], p_neg, s_g, torch.ones(4) * 0.5, margin=0.25)
    assert torch.isfinite(l_pess) and l_pess.item() >= 0.0

    tflow = TemporalFlowActionHead(z_dim=128, chunk=16, act_dim=2, channels=64, cond_dim=128, use_goal=False)
    loss = tflow.loss(s, s_g, a)
    assert torch.isfinite(loss) and loss.item() > 0.0
    cands = tflow.sample(s[:1], s_g[:1], n_samples=16, n_steps=4, u_max=1.0, solver="heun", noise_scale=0.8)
    assert cands.shape == (1, 16, 32)
    assert float(cands.abs().max()) <= 1.0 + 1e-6

    # 流形过滤应剔除明显离群点
    inliers = torch.zeros(8, 4) + 0.05 * torch.randn(8, 4)
    outliers = torch.ones(2, 4) * 5.0
    mixed = torch.cat([inliers, outliers], dim=0)
    kept = filter_in_manifold(mixed, keep_k=6, knn=3)
    assert kept.shape == (6, 4)
    assert float(kept.abs().max()) < 1.0


def test_pretrained_resnet_spatial_backbone_frozen_bn_and_multiframe():
    """PretrainedResNetSpatialBackbone：单帧/双帧 Siamese、FrozenBN 训练推理一致性、分阶段冻结/解冻。"""
    cfg = ModelConfig(
        env="pusht",
        cin=3,
        obs=160,
        a_dim=14,
        backbone="resnet18_spatial",
    ).validate()
    assert cfg.backbone == "resnet18_spatial"

    # 单帧 + FrozenBN（pretrained=False 保持离线可测）
    bb = build_backbone("resnet18_spatial", cin=3, obs=160, out_dim=192, pretrained=False, freeze_bn=True)
    assert isinstance(bb, PretrainedResNetSpatialBackbone)
    assert all(not isinstance(mod, torch.nn.BatchNorm2d) for mod in bb.modules())

    x = torch.rand(2, 3, 160, 216)
    bb.train()
    z_train, tok_train = bb.forward_tokens(x)
    bb.eval()
    with torch.no_grad():
        z_eval, _ = bb.forward_tokens(x)
    assert z_train.shape == (2, 192) and torch.isfinite(z_train).all()
    assert tok_train.shape == (2, 35, 512)
    assert torch.allclose(z_train, z_eval, atol=1e-6)

    # 验证 linear-probe 冻结与解冻参数分组
    bb.set_trunk_trainable(False)
    assert all(not p.requires_grad for p in bb.trunk_parameters())
    assert all(p.requires_grad for p in bb.head_parameters())
    bb.set_trunk_trainable(True)
    assert any(p.requires_grad for p in bb.trunk_parameters())

    # 双帧 Siamese 共享主干 (cin=6)
    bb2 = PretrainedResNetSpatialBackbone(cin=6, obs=160, out_dim=128, pretrained=False, freeze_bn=True)
    x2 = torch.rand(2, 6, 160, 216)
    z2 = bb2(x2)
    assert z2.shape == (2, 128) and torch.isfinite(z2).all()
    z2.sum().backward()
    assert bb2.conv1.weight.grad is not None and torch.isfinite(bb2.conv1.weight.grad).all()


def test_continuous_form_layer_and_multistep_latent_mpc():
    """3D 连续动作象层（FSQ 阶段符号转移 + 卡死检测）与多步潜空间 MPC 全链路测试。"""
    # 1) 自监督 5 阶段提取
    states = np.zeros((10, 14), dtype=np.float32)
    states[:, 6] = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
    states[:, 13] = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    rem = np.linspace(1.0, 0.0, 10, dtype=np.float32)
    phases = extract_aloha_contact_phases(states, rem)
    assert phases.shape == (10,) and set(phases.tolist()).issubset({0, 1, 2, 3, 4})
    assert phases[0] == 0 and 3 in phases and 4 in phases

    # 2) ContinuousFormLayer 前向与反传
    d, chunk, act_dim = 64, 8, 4
    a_dim = chunk * act_dim
    form = ContinuousFormLayer(z_dim=d, a_dim=a_dim, zd=16, n_phases=5, hidden=64)
    s = torch.randn(6, d)
    s2 = torch.randn(6, d)
    a = torch.rand(6, a_dim) * 2 - 1
    ph = torch.randint(0, 5, (6,))
    ph2 = torch.randint(0, 5, (6,))
    loss, met = form.loss(s, a, s2, ph, ph2, a_neg=-a)
    assert torch.isfinite(loss) and met["loss"] > 0.0
    loss.backward()
    assert all(p.grad is not None for p in form.parameters() if p.requires_grad)

    # 3) MultiStepLatentMPC (H=3 + 符号卡死触发)
    m = WXYJEPA(
        cin=3, obs=32, a_dim=a_dim, d=d, metric="gauge", n_ens=3,
        action_scale=1.0, with_quasimetric=True, with_value_head=True, proposal_head="gmm",
    ).eval()
    flow = TemporalFlowActionHead(z_dim=d, chunk=chunk, act_dim=act_dim, channels=32, cond_dim=64, use_goal=False).eval()
    tpred = CausalTemporalPredictor(z_dim=d, a_dim=a_dim, d_model=64, n_heads=4, n_layers=1, max_ctx=4).eval()
    mpc = MultiStepLatentMPC(
        m, flow, form_layer=form.eval(), temporal_pred=tpred, chunk=chunk, act_dim=act_dim, horizon=3, stall_patience=1
    )

    s_cur = torch.randn(1, d)
    s_g = torch.randn(1, d)
    alpha = m.meaning.alpha(s_cur, m.goal_proj(s_g - s_cur))
    # 连续两次输入相同 s_cur 应触发象层卡死检测
    a1 = mpc.select_action(s_cur, s_g, alpha, exec_steps=4, n_samples=8, keep_k=4, horizon=3)
    a2 = mpc.select_action(s_cur, s_g, alpha, exec_steps=4, n_samples=8, keep_k=4, horizon=3)
    assert a1.shape == (a_dim,) and a2.shape == (a_dim,)
    assert torch.isfinite(a1).all() and torch.isfinite(a2).all()
    assert mpc.stall_triggers >= 1
    mpc.reset()
    assert len(mpc._s_hist) == 0


def test_online_world_model_adapter_self_supervised_update():
    """OnlineWorldModelAdapter：无标注交互缓冲、纯自监督预测/价值更新、冻结锚点与防遗忘正则。"""
    m = WXYJEPA(
        cin=3,
        obs=32,
        a_dim=4,
        d=32,
        metric="gauge",
        backbone="resnet_spatial",
        n_ens=3,
        action_scale=1.0,
        with_causal_self=True,
        with_value_head=True,
        proposal_head="gmm",
    ).eval()

    enc_before = [p.detach().clone() for p in m.enc.parameters()]
    idm_before = [p.detach().clone() for p in m.act_idm.parameters()]
    prop_before = [p.detach().clone() for p in m.proposal.parameters()]

    adapter = OnlineWorldModelAdapter(m, lr_world=2e-3, anchor_weight=1e-3, adapt_visual_head=False)
    rng = np.random.default_rng(0)
    for idx in range(16):
        o = rng.integers(0, 128, size=(32, 32, 3), dtype=np.uint8)
        o2 = rng.integers(128, 255, size=(32, 32, 3), dtype=np.uint8)
        pos = rng.normal(size=(8,)).astype(np.float32)
        pos2 = pos + 0.5
        a = rng.uniform(-1, 1, size=(4,)).astype(np.float32)
        adapter.buffer.add(o, pos, a, o2, pos2, prog=0.8 if idx % 2 == 0 else 0.2)
    assert len(adapter.buffer) == 16

    stats = adapter.adapt(device=torch.device("cpu"), s_goal=torch.zeros(1, 32), steps=20, bs=8, seed=0)
    assert stats["post_pred_mse"] < stats["pre_pred_mse"]
    assert stats["rolled_back"] == 0.0
    # 确认默认冻结的 enc / act_idm / proposal 参数纹丝未动
    for p_old, p_new in zip(enc_before, m.enc.parameters()):
        assert torch.allclose(p_old, p_new)
    for p_old, p_new in zip(idm_before, m.act_idm.parameters()):
        assert torch.allclose(p_old, p_new)
    for p_old, p_new in zip(prop_before, m.proposal.parameters()):
        assert torch.allclose(p_old, p_new)

    # 校验零梯度通道统计对齐器：偏移图像会被拉回参考分布，Clean 域自动恒等
    ref_imgs = np.full((8, 16, 16, 3), 150, dtype=np.uint8)
    aligner = OnlineInputStatAligner.from_images(ref_imgs, momentum=0.5, strength=0.8)
    dark_img = np.full((16, 16, 3), 80, dtype=np.uint8)
    for _ in range(8):
        aligner.observe(dark_img)
    fixed = aligner.transform(dark_img)
    assert float(fixed.mean()) > float(dark_img.mean()) + 30.0


def test_frozen_dinov2_spatial_backbone_interface():
    """FrozenDINOv2SpatialBackbone：冻结主干、空间关键点解码、离线特征预提取一致性。"""
    bb = build_backbone("dinov2_s_spatial", cin=3, obs=160, out_dim=64, pretrained=False)
    assert all(not p.requires_grad for p in bb.backbone.parameters())
    assert all(p.requires_grad for p in bb.head_parameters())
    x = torch.rand(2, 3, 160, 216)
    z1, toks1 = bb.forward_tokens(x)
    assert z1.shape == (2, 64)
    assert toks1.shape == (2, 12 * 16, 384)
    cls_tok, patch_map = bb.extract_dino_features(x)
    assert patch_map.shape == (2, 384, 12, 16)
    z2, toks2 = bb.forward_from_features(cls_tok, patch_map)
    assert torch.allclose(z1, z2, atol=1e-5)
    assert torch.allclose(toks1, toks2, atol=1e-5)







