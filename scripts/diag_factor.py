"""κ6 因子化度：用读出雅可比的交叉块能量（扰动敏感性），
而不是线性探针的 R²（在冗余表征里后者恒接近 1，无区分度）。"""
import json
import numpy as np, torch
from wxyjepa import env
from wxyjepa.model import WXYJEPA

torch.set_num_threads(4)


@torch.no_grad()
def samples(m, n=120, seed=31):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        st, _ = env.random_start(rng)
        out.append(m.enc(env.render(st))[0])
    return torch.stack(out)


def jac(m, s):
    s = s.clone().requires_grad_(True)
    y = m.readout(s)
    J = []
    for i in range(4):
        g, = torch.autograd.grad(y[:, i].sum(), s, retain_graph=True)
        J.append(g)
    return torch.stack(J, 0).mean(1)          # (4, D)


out = {}
for path in ["results/model_main.pt", "results/model_f1.pt"]:
    m = WXYJEPA(); m.load_state_dict(torch.load(path), strict=False); m.eval()
    J = jac(m, samples(m)).detach().numpy()    # (4,64)
    h = J.shape[1] // 2
    E = lambda r: (J[r] ** 2).sum()            # 某几行的总能量
    tot = (J ** 2).sum()
    cross = ((J[0:2, h:] ** 2).sum() + (J[2:4, :h] ** 2).sum())   # p_a→后半 + p_b→前半
    k6 = float(cross / tot)
    pa_share = float(E([0, 1]) / tot)
    out[path.split("_")[-1].replace(".pt", "")] = dict(kappa6=k6, pa_energy_share=pa_share)
    print(f"[{path}] p_a 能量占比={pa_share:.3f} 交叉块能量={k6:.3f} → κ6={k6:.3f}")
json.dump(out, open("results/factor.json", "w"), indent=2)
print("saved -> results/factor.json")
