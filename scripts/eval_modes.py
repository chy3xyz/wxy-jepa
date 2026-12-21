"""对已有 checkpoint 做规划模式后验评估（不重训）。

用法：
  python3 scripts/eval_modes.py results/model_goal_sadl_roll.pt guarded_roll,guarded,wxy [n_ep]
需要按模型里存在的模块自动决定是否建 intent / roll（从 state_dict 的键推断）。
"""
import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wxyjepa.model import WXYJEPA
from wxyjepa import train as T
from wxyjepa.domain import Domain

torch.set_num_threads(2)
DOM = Domain("push")
T.DOM = DOM


def main():
    ckpt = sys.argv[1]
    modes = sys.argv[2].split(",")
    n_ep = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd) if isinstance(sd, dict) else sd
    with_intent = any(k.startswith("intent.") for k in sd)
    with_roll = any(k.startswith("roll.") for k in sd)
    m = WXYJEPA(clip_metric=True, with_intent=with_intent, with_roll=with_roll)
    m.load_state_dict(sd, strict=False)
    m.eval()
    if getattr(m.meaning, "metric", "learned") == "white" and m.meaning.z_stats_n.item() == 0:
        # 白化统计是 non-persistent buffer，从磁盘加载后需要现场拟合（无标签，仅编码器前向）
        data = T.Data(300, seed=0)
        rng0 = np.random.default_rng(0)
        b0 = data.batch(1024, rng0)
        with torch.no_grad():
            m.meaning.update_stats(m.enc(b0["o"]), momentum=0.0)
        print(f"[white] stats refit from 1024 obs: mean_norm={m.meaning.z_mean.norm():.3f}")
    res = T.plan_eval(m, n_ep=n_ep, modes=tuple(modes))
    print(json.dumps({k: round(v["success"], 4) for k, v in res.items()}))


if __name__ == "__main__":
    main()
