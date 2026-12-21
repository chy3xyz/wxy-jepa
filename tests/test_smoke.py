"""Fast CPU smoke tests for WXY-JEPA core tensor contracts."""

import torch

from wxyjepa.model import D, ZD, N_ATOM, N_DO, WXYJEPA, MeaningSpace, do_onehot


def test_forward_shapes_and_value_ranges():
    torch.manual_seed(0)
    m = WXYJEPA()
    m.eval()
    o = torch.randn(2, 2, 32, 32)
    with torch.no_grad():
        s = m.enc(o)
        assert s.shape == (2, D)

        z_st, z = m.fsq(s)
        assert z_st.shape == (2, ZD) and z.shape == (2, ZD)
        assert torch.all(z.abs() <= 1.0)

        do = do_onehot(torch.randint(0, N_DO, (2,)))
        z2 = m.sigma(z, do)
        assert z2.shape == (2, ZD)

        s_hat = m.lift(z2)
        assert s_hat.shape == (2, D)

        a = torch.zeros(2, 2)
        s_pred = m.pred(s, a)
        assert s_pred.shape == (2, D)

        o_hat = m.dec(s)
        assert o_hat.shape == (2, 2, 32, 32)


def test_meaning_metric_and_whitening():
    torch.manual_seed(0)
    m = WXYJEPA()
    s = torch.randn(8, D)
    goal_feat = torch.randn(8, 4)
    alpha = m.meaning.alpha(s, goal_feat)
    assert alpha.shape == (8, N_ATOM)
    assert torch.allclose(alpha.sum(-1), torch.ones(8), atol=1e-5)

    d = m.meaning.dist(s, s + 0.1, alpha)
    assert d.shape == (8,)
    assert torch.all(d >= 0)

    white = MeaningSpace(metric="white")
    for _ in range(3):
        white.update_stats(s)
    dw = white.dist_euclid_white(s, s + 0.1)
    assert dw.shape == (8,)
    assert torch.all(dw >= 0)


def test_optional_intent_and_roll_modules():
    m = WXYJEPA(with_intent=True, with_roll=True)
    assert m.intent is not None and m.roll is not None and m.policy is not None


def test_planning_attrs_persist_and_no_priv_goal():
    m = WXYJEPA()
    m.use_contact_cost = True
    m.contact_w = 1.5
    m.no_priv_goal = True
    sd = m.state_dict()

    m2 = WXYJEPA()
    m2.load_state_dict(sd, strict=False)
    assert m2.use_contact_cost is True
    assert abs(m2.contact_w - 1.5) < 1e-6
    assert m2.no_priv_goal is True

    s = torch.randn(4, D)
    state = torch.randn(4, 4)
    goal = torch.randn(4, 2)
    gf_priv = m.goal_feat(state, goal, latent=None)
    gf_nopriv = m.goal_feat(state, goal, latent=s)
    assert gf_priv.shape == (4, 4) and gf_nopriv.shape == (4, 4)
    assert not torch.allclose(gf_priv, gf_nopriv)


def test_no_priv_state_and_ensemble_uncertainty():
    torch.manual_seed(0)
    m = WXYJEPA(n_ens=3)
    m.no_priv_state = True
    m.eval()
    o = torch.rand(1, 2, 32, 32)
    og = torch.rand(1, 2, 32, 32)
    with torch.no_grad():
        s = m.enc(o)
        sg = m.enc_t(og)
        st_zero = torch.zeros(1, 4)
        st_rand = torch.randn(1, 4)
        g_zero = torch.zeros(1, 2)
        g_rand = torch.randn(1, 2)
        # no_priv_state=True 时，goal_feat 应完全不依赖物理 state / goal 坐标
        gf1 = m.goal_feat(st_zero, g_zero, latent=s, goal_latent=sg)
        gf2 = m.goal_feat(st_rand, g_rand, latent=s, goal_latent=sg)
        assert torch.allclose(gf1, gf2)

        alpha = m.meaning.alpha(s, gf1)
        A = torch.randn(8, 2) * 0.05
        do_idx = torch.arange(8)
        unc = m.assess_uncertainty(o, s, sg, alpha, A, do_idx=do_idx)
        assert unc["u_matter"] >= 0 and unc["u_form"] >= 0 and unc["u_ens"] > 0
        assert unc["u_total"] > 0


if __name__ == "__main__":
    test_forward_shapes_and_value_ranges()
    test_meaning_metric_and_whitening()
    test_optional_intent_and_roll_modules()
    test_planning_attrs_persist_and_no_priv_goal()
    test_no_priv_state_and_ensemble_uncertainty()
    print("SMOKE TESTS PASSED")