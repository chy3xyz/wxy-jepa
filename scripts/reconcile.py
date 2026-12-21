"""对账：同一批初始态，分别用 train.plan_greedy 与独立 rollout 跑，定位差异。"""
import numpy as np
import torch

from wxyjepa import env, train
from wxyjepa.domain import Domain
from wxyjepa.model import N_DO, WXYJEPA
from scripts.verify_t import rollout

torch.set_num_threads(4)
DOM = Domain("pusht")
train.DOM = DOM

m = WXYJEPA(cin=DOM.cin, obs=DOM.obs)
m.load_state_dict(torch.load("results/model_pusht.pt"), strict=False)
m.eval()

rng = np.random.default_rng(123)
starts = [DOM.random_start(rng) for _ in range(40)]

a = [train.plan_greedy(m, st, gl, "wxy", th)[0] for st, gl, th in starts]
b = [rollout(m, st, gl, th, "wxy")[0] for st, gl, th in starts]
print(f"train.plan_greedy 成功率={np.mean(a):.2f}   独立 rollout 成功率={np.mean(b):.2f}")
print("不一致的局：", [i for i in range(40) if a[i] != b[i]][:10])

# 逐局打印前 3 步的动作与代价，定位分叉点
i0 = next((i for i in range(40) if a[i] != b[i]), None)
if i0 is not None:
    st, gl, th = starts[i0]
    A33 = torch.as_tensor(np.stack([env.do_to_action(i) for i in range(N_DO)]), dtype=torch.float32)
    for k in range(3):
        s = m.enc(DOM.obs_of(st, th, gl))
        s_g = m.enc_t(DOM.obs_of(np.concatenate([st[0:2], gl]), th, gl))
        gf = m.goal_feat(torch.as_tensor(st, dtype=torch.float32).view(1, 4),
                         torch.as_tensor(gl, dtype=torch.float32).view(1, 2))
        al = m.meaning.alpha(s, gf)
        with torch.no_grad():
            p = m.pred(s.expand(N_DO, -1), A33)
            c = m.meaning.dist(p, s_g.expand(N_DO, -1), al.expand(N_DO, -1))
        print(f"  t{k} argmin={int(c.argmin())} 最优代价={float(c.min()):.4f} "
              f"state={np.round(st,3)} theta={th:.2f}")
        st = DOM.step_state(st, A33[int(c.argmin())].numpy().astype(np.float64))