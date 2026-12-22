"""生产级工程与 SDK 回归测试（Phase 1：配置校验 / Bundle / 并发规划 / 安全护栏 / 零泄漏切分）。"""

from concurrent.futures import ThreadPoolExecutor
import tomllib

import numpy as np
import pytest
import torch

import wxyjepa
from wxyjepa import (
    DomainAdapter,
    EpisodeBuffer,
    ModelConfig,
    PlanConfig,
    SafetyConfig,
    TrainConfig,
    WXYAgent,
    WXYJEPA,
    WXYPlanner,
    load_bundle,
    save_bundle,
)
from wxyjepa.domain import Domain


def test_version_consistency():
    with open("pyproject.toml", "rb") as f:
        proj = tomllib.load(f)
    assert proj["project"]["version"] == wxyjepa.__version__


def test_config_validation_catches_invalid_combinations():
    with pytest.raises(ValueError):
        TrainConfig(multistep_dg=1.0, roll_w=0.0).validate()
    with pytest.raises(ValueError):
        TrainConfig(val_ratio=0.6).validate()
    with pytest.raises(ValueError):
        ModelConfig(metric="invalid").validate()
    with pytest.raises(ValueError):
        PlanConfig(cem_pop=8, cem_elite=16).validate()
    cfg = TrainConfig(env="pusht", metric="gauge", roll_w=1.0, multistep_dg=0.5, s4_stable=True)
    m_cfg = cfg.to_model_config(cin=3, obs=96)
    assert m_cfg.with_roll and m_cfg.metric == "gauge" and m_cfg.obs == 96


def test_bundle_roundtrip_preserves_weights_and_gauge_stats(tmp_path):
    torch.manual_seed(0)
    m = WXYJEPA(
        cin=2,
        obs=32,
        metric="gauge",
        with_intent=True,
        with_cont_act=True,
        with_roll=True,
        n_ens=3,
        with_causal_self=True,
    )
    m.no_priv_state = True
    # 拟合规范化统计
    s_sample = torch.randn(128, 64)
    z_sample = m.fsq.quantize(s_sample)
    m.meaning.update_stats(s_sample, momentum=0.0)
    m.fsq.update_form_stats(z_sample, momentum=0.0)

    bundle_dir = str(tmp_path / "bundle_v2")
    p_cfg = PlanConfig(mode="guarded_form_gauge", safety=SafetyConfig(abstain_threshold=0.75))
    save_bundle(bundle_dir, m, plan_cfg=p_cfg, metadata={"tag": "unit-test"})

    m2, cfg2, p_cfg2, meta = load_bundle(bundle_dir, device="cpu")
    assert meta["tag"] == "unit-test"
    assert cfg2.metric == "gauge" and cfg2.n_ens == 3 and cfg2.no_priv_state is True
    assert p_cfg2.mode == "guarded_form_gauge" and p_cfg2.safety.abstain_threshold == 0.75

    # 验证非持久 gauge_stats buffer 被完整恢复，距离结果严格一致
    d1 = m.fsq.dist_form_gauge(z_sample[:16], z_sample[16:32])
    d2 = m2.fsq.dist_form_gauge(z_sample[:16], z_sample[16:32])
    assert torch.allclose(d1, d2, atol=1e-6)
    dm1 = m.meaning.dist_euclid_gauge(s_sample[:16], s_sample[16:32])
    dm2 = m2.meaning.dist_euclid_gauge(s_sample[:16], s_sample[16:32])
    assert torch.allclose(dm1, dm2, atol=1e-6)


def test_agent_inference_safety_guard_and_concurrency(tmp_path):
    torch.manual_seed(1)
    m = WXYJEPA(cin=2, obs=32, metric="gauge", with_cont_act=True, with_roll=True, n_ens=2)
    s_sample = torch.randn(64, 64)
    m.meaning.update_stats(s_sample, momentum=0.0)
    m.fsq.update_form_stats(m.fsq.quantize(s_sample), momentum=0.0)

    bundle_dir = str(tmp_path / "agent_bundle")
    save_bundle(bundle_dir, m, plan_cfg=PlanConfig(mode="guarded_sigma_roll"))

    agent = WXYAgent.from_bundle(bundle_dir, device="cpu")
    adapter = DomainAdapter("push")
    step0 = adapter.reset(np.random.default_rng(0))
    res = agent.act(step0["obs"], step0["goal_obs"], state=step0["state"], goal=step0["goal"])
    assert not res.abstain
    assert res.action.shape == (2,)
    assert np.all(np.abs(res.action) <= adapter.u_max + 1e-6)
    assert "u_total" in res.uncertainty and res.latency_ms >= 0.0

    # NaN 输入触发安全熔断
    bad_obs = step0["obs"].clone()
    bad_obs[0, 0, 0] = float("nan")
    res_nan = agent.act(bad_obs, step0["goal_obs"])
    assert res_nan.abstain and "invalid_input" in res_nan.reason
    assert np.allclose(res_nan.action, 0.0)

    # 尺寸不匹配触发安全熔断
    res_shape = agent.act(torch.zeros(3, 96, 96), step0["goal_obs"])
    assert res_shape.abstain and "invalid_input" in res_shape.reason

    # 极低阈值触发不确定性拒答与自定义 fallback
    custom_agent = WXYAgent.from_bundle(
        bundle_dir,
        plan_cfg=PlanConfig(mode="cont_guarded", safety=SafetyConfig(abstain_threshold=0.0, fallback="custom")),
        fallback_fn=lambda _: np.array([0.01, -0.01], dtype=np.float32),
    )
    res_fb = custom_agent.act(step0["obs"], step0["goal_obs"])
    assert res_fb.abstain and np.allclose(res_fb.action, [0.01, -0.01])

    # 多线程并发推理无全局状态冲突
    planner_a = WXYPlanner(m, PlanConfig(mode="guarded_form_gauge"))
    planner_b = WXYPlanner(m, PlanConfig(mode="cont_sigma"))

    def _run(pl):
        out = pl.plan_step(step0["obs"], step0["goal_obs"])
        return out.action

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run, planner_a if i % 2 == 0 else planner_b) for i in range(8)]
        acts = [f.result() for f in futs]
    assert len(acts) == 8 and all(a.shape == (2,) for a in acts)
    st = agent.stats()
    assert st["steps"] == 3.0 and st["abstain_count"] == 2.0


def test_episode_buffer_zero_leak_split_and_npz_roundtrip(tmp_path):
    dom = Domain("push")
    buf = EpisodeBuffer.collect(dom, n_episodes=10, ep_len=40, seed=42)
    train_b, val_b, test_b = buf.split(val_ratio=0.2, test_ratio=0.2, seed=7)
    assert train_b.n_episodes == 6 and val_b.n_episodes == 2 and test_b.n_episodes == 2
    assert train_b.n + val_b.n + test_b.n == buf.n

    # .npz 离线保存与加载
    npz_path = str(tmp_path / "traj.npz")
    val_b.save_npz(npz_path)
    loaded = EpisodeBuffer.load_npz(npz_path)
    assert loaded.n == val_b.n and loaded.domain.name == "push"
    assert torch.allclose(loaded.s, val_b.s)
    b = loaded.batch(16, np.random.default_rng(0), torch.device("cpu"))
    assert b["o"].shape == (16, 2, 32, 32)


def test_arbitrary_action_dim_mppi_and_gym_adapter(tmp_path):
    """验证 7-DoF 机械臂连续动作 (a_dim=7) + MPPI_roll + Bundle + GymAdapter 端到端闭环。"""
    torch.manual_seed(3)
    m_cfg = ModelConfig(
        env="pusht",
        cin=3,
        obs=96,
        a_dim=7,
        u_max=1.0,
        metric="gauge",
        with_cont_act=True,
        with_roll=True,
        n_ens=2,
        no_priv_state=True,
    )
    m = wxyjepa.build_model_from_config(m_cfg)
    s_ref = torch.randn(64, 64)
    m.meaning.update_stats(s_ref, momentum=0.0)
    m.fsq.update_form_stats(m.fsq.quantize(s_ref), momentum=0.0)

    bundle_dir = str(tmp_path / "arm7_bundle")
    save_bundle(bundle_dir, m, model_cfg=m_cfg, plan_cfg=PlanConfig(mode="mppi_roll", mppi_pop=16, mppi_iters=2))

    # 构造符合 Gymnasium 接口的模拟 7-DoF 图像环境（128x128 uint8，非对称动作区间）
    class _DummyBox:
        def __init__(self, low, high):
            self.low = np.asarray(low, dtype=np.float32)
            self.high = np.asarray(high, dtype=np.float32)

    class _DummyGymEnv:
        def __init__(self):
            self.action_space = _DummyBox(low=[-2.0] * 7, high=[5.0] * 7)
            self.last_act = None

        def reset(self, seed=None):
            rng = np.random.default_rng(seed)
            obs = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            goal = rng.integers(0, 255, size=(128, 128, 3), dtype=np.uint8)
            return obs, {"goal_obs": goal}

        def step(self, action):
            self.last_act = np.asarray(action, dtype=np.float32)
            obs = np.zeros((128, 128, 3), dtype=np.uint8)
            return obs, 0.0, False, False, {}

    dummy = _DummyGymEnv()
    adapter = wxyjepa.GymAdapter(dummy, obs_size=96, cin=3, u_max=1.0)
    agent = WXYAgent.from_bundle(bundle_dir, device="cpu")
    st = adapter.reset(np.random.default_rng(0))
    res = agent.act(st["obs"], st["goal_obs"])
    assert not res.abstain and res.action.shape == (7,)
    assert np.all(np.abs(res.action) <= 1.0 + 1e-6)
    _, done = adapter.step(res.action)
    assert not done and dummy.last_act.shape == (7,)
    assert np.all(dummy.last_act >= -2.0 - 1e-5) and np.all(dummy.last_act <= 5.0 + 1e-5)


def test_trainer_resume_best_val_and_bundle_export(tmp_path):
    """验证 WXYTrainer 断点续训 Resume、验证集最优权重保存与一键 Bundle 导出。"""
    dom = Domain("push")
    buf = EpisodeBuffer.collect(dom, n_episodes=12, ep_len=40, seed=0)
    train_b, val_b, _ = buf.split(val_ratio=0.25, seed=0)

    m_cfg = ModelConfig(env="push", cin=2, obs=32, a_dim=2, metric="gauge", with_cont_act=True, no_priv_state=True)
    ckpt_file = str(tmp_path / "train_state.pt")
    tr1 = wxyjepa.WXYTrainer(m_cfg, device="cpu", seed=0)
    tr1.fit_stage1(train_b, steps=10, bs=16, val_buf=val_b, eval_every=5, ckpt_path=ckpt_file)
    assert tr1.state.step == 10 and tr1.state.best_val_loss < float("inf")

    # 从断点恢复并续跑到第 20 步
    tr2 = wxyjepa.WXYTrainer.resume_from(ckpt_file, device="cpu", seed=1)
    assert tr2.state.step == 10
    tr2.fit_stage1(train_b, steps=20, bs=16, val_buf=val_b, eval_every=5, ckpt_path=ckpt_file)
    assert tr2.state.step == 20 and len(tr2.state.history["s1"]) == 20

    tr2.fit_stage2_and_3(train_b, s2_steps=10, s3_steps=10, bs=16)
    bundle_dir = str(tmp_path / "trainer_bundle")
    tr2.export_bundle(bundle_dir, plan_cfg=PlanConfig(mode="mppi"))
    agent = WXYAgent.from_bundle(bundle_dir, device="cpu")
    st0 = DomainAdapter("push").reset(np.random.default_rng(0))
    res = agent.act(st0["obs"], st0["goal_obs"])
    assert not res.abstain and res.action.shape == (2,)


def test_exported_program_and_latency_benchmark(tmp_path):
    """验证 PyTorch 2.x ExportedProgram (.pt2) 独立导出、eager/exported 精度对齐与延迟压测工具。"""
    torch.manual_seed(0)
    m = WXYJEPA(cin=3, obs=96, a_dim=2, metric="gauge", with_roll=True)
    m.no_priv_state = True
    s_ref = torch.randn(64, 64)
    m.meaning.update_stats(s_ref, momentum=0.0)
    m.fsq.update_form_stats(m.fsq.quantize(s_ref), momentum=0.0)

    exp_path = str(tmp_path / "wxy_step.pt2")
    _, max_diff = wxyjepa.export_program(m, exp_path, obs_shape=(3, 96, 96), a_dim=2, k=8, use_roll=True)
    assert max_diff < 1e-4, f"ExportedProgram numerical drift too large: {max_diff}"

    reloaded = torch.export.load(exp_path).module()
    obs = torch.rand(1, 3, 96, 96)
    g_obs = torch.rand(1, 3, 96, 96)
    cands = torch.randn(1, 8, 2) * 0.05
    lat = wxyjepa.benchmark_latency(lambda: reloaded(obs, g_obs, cands), n_warmup=5, n_runs=20)
    assert lat["p50_ms"] > 0 and lat["hz"] > 0


