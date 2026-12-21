import os, sys, numpy as np, torch
from wxyjepa import env
from wxyjepa.model import WXYJEPA, do_onehot
torch.set_num_threads(4)
ckpt = sys.argv[1] if len(sys.argv) > 1 else ("results/model_main.pt" if os.path.exists("results/model_main.pt") else "results/model.pt")
m = WXYJEPA(); m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False), strict=False); m.eval()
d = env.collect(n_episodes=40, seed=7)
s = torch.as_tensor(d["s"]); s2 = torch.as_tensor(d["s2"]); a = torch.as_tensor(d["a"])
with torch.no_grad():
    z = m.enc(env.render(s)); z2 = m.enc_t(env.render(s2))
    p = m.pred(z, a); p0 = m.pred(z, torch.zeros_like(a))
    print("state scale  :", z.std().item(), " dist(s,s2):", (z-z2).norm(dim=1).mean().item())
    print("pred err     :", (p-z2).pow(2).mean().item())
    print("identity err :", (z-z2).pow(2).mean().item())
    print("action sens  :", (p-p0).norm(dim=1).mean().item())
    print("latent var per-dim mean:", z.var(0).mean().item())
    # 度量诊断
    st = s; goal = torch.as_tensor(d["goal"])
    s_goal = torch.cat([s[:,0:2], goal], -1)
    s_g = m.enc_t(env.render(s_goal))
    gf = m.goal_feat(st, goal)
    al = m.meaning.alpha(z, gf)
    lam = m.meaning.eigenvalues(al)
    print("alpha mean   :", al.mean(0).numpy().round(3))
    print("alpha max/ent:", al.max(1).values.mean().item(), m.meaning.spectrum_entropy(al).mean().item())
    print("lambda mean  :", lam.mean(0).numpy().round(4))
    dg = m.meaning.dist(z, s_g, al); dt = torch.norm(s[:,2:4]-goal, dim=1)
    print("d_g vs d_task corr:", torch.corrcoef(torch.stack([dg, dt]))[0,1].item())
    print("d_g std:", dg.std().item(), " d_task std:", dt.std().item())
    # 读出精度
    print("readout mse  :", (m.readout(z)-s).pow(2).mean().item())
