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


if __name__ == "__main__":
    test_forward_shapes_and_value_ranges()
    test_meaning_metric_and_whitening()
    test_optional_intent_and_roll_modules()
    print("SMOKE TESTS PASSED")