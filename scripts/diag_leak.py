"""κ_leak：义度量权重落在"目标不约束的物理量"（推动者 p_a）上的占比。"""
import json, sys
import numpy as np, torch
from wxyjepa import env
from wxyjepa.model import WXYJEPA

torch.set_num_threads(4)


@torch.no_grad()
def samples(m, n=120, seed=3):
    rng = np.random.default_rng(seed)
    return [m.enc(env.render(env.random_start(rng)[0]))[0] for _ in range(n)]


def jac(m, s):
    s = s.clone().requires_grad_(True)
    y = m.readout(s)
    J = [torch.autograd.grad(y[:, i].sum(), s, retain_graph=True)[0] for i in range(4)]
    return torch.stack(J, 0).mean(1)


out = {}
for path in sys.argv[1:]:
    m = WXYJEPA(); m.load_state_dict(torch.load(path), strict=False); m.eval()
    S = torch.stack(samples(m))
    J = jac(m, S).detach()
    W = m.meaning.atoms().detach()                       # (D,K)
    sens = torch.stack([((J @ W[:, k]) ** 2) for k in range(W.shape[1])])   # (K,4)
    share_a = ((sens[:, 0] + sens[:, 1]) / (sens.sum(1) + 1e-9)).numpy()
    rng = np.random.default_rng(5)
    lea = []
    for _ in range(60):
        st, goal = env.random_start(rng)
        s = m.enc(env.render(st))
        gf = m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4),
                         torch.as_tensor(goal, dtype=torch.float32).view(1, 2))
        al = m.meaning.alpha(s, gf)[0].detach().numpy()
        lea.append(float((al * share_a).sum()))
    out[path.split("_")[-1].replace(".pt", "")] = dict(leak=float(np.mean(lea)),
                                                       atom_share_a=[float(x) for x in share_a])
    print(f"[{path}] κ_leak={np.mean(lea):.3f}  各原子 p_a 占比={np.round(share_a, 2)}")
json.dump(out, open("results/leak.json", "w"), indent=2)
