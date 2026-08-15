"""Double-DQN training loop for the response policy."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn

from .agent import QNetwork, ReplayBuffer, ResponseAgent
from .env import N_ACTIONS, CloudResponseEnv, sample_subestate


def train_responder(graph, cfg) -> dict:
    r = cfg["rl"]
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    estate = sample_subestate(graph, int(r["train_nodes"]), rng)
    env = CloudResponseEnv(estate, rng, max_steps=int(r["max_steps"]))

    online = QNetwork(hidden=int(r["hidden"]))
    target = QNetwork(hidden=int(r["hidden"]))
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=float(r["lr"]))
    buffer = ReplayBuffer(int(r["buffer"]))
    crit = nn.SmoothL1Loss()

    episodes = int(r["episodes"])
    batch_size = int(r["batch_size"])
    gamma = float(r["gamma"])
    eps_start, eps_end, eps_decay = float(r["eps_start"]), float(r["eps_end"]), float(r["eps_decay"])
    sync_every = int(r["target_sync"])

    print(f"training responder: {episodes} episodes on a {estate.n_nodes}-node sub-estate")
    global_step = 0
    history, window = [], []
    t0 = time.time()

    for ep in range(episodes):
        s = env.reset()
        eps = eps_end + (eps_start - eps_end) * np.exp(-ep / eps_decay)
        total, done = 0.0, False
        info: dict = {}
        while not done:
            if rng.random() < eps:
                a = int(rng.integers(0, N_ACTIONS))
            else:
                with torch.no_grad():
                    a = int(online(torch.from_numpy(s[None, :]).float()).argmax())
            s2, reward, done, info = env.step(a)
            buffer.push(s, a, reward, s2, float(done))
            s = s2
            total += reward
            global_step += 1

            if len(buffer) >= max(batch_size * 4, 1000):
                bs, ba, br, bs2, bd = buffer.sample(batch_size)
                q = online(bs).gather(1, ba[:, None]).squeeze(1)
                with torch.no_grad():
                    # Double DQN: online net picks, target net evaluates.
                    best = online(bs2).argmax(dim=1, keepdim=True)
                    q_next = target(bs2).gather(1, best).squeeze(1)
                    y = br + gamma * q_next * (1.0 - bd)
                loss = crit(q, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                opt.step()
            if global_step % sync_every == 0:
                target.load_state_dict(online.state_dict())

        window.append((total, float(info.get("contained", False)), info.get("damage", 0.0)))
        if (ep + 1) % 100 == 0:
            w = np.array(window[-100:], dtype=np.float64)
            entry = {
                "episode": ep + 1, "epsilon": round(eps, 3),
                "mean_reward": float(w[:, 0].mean()),
                "containment_rate": float(w[:, 1].mean()),
                "mean_damage": float(w[:, 2].mean()),
            }
            history.append(entry)
            print(f"  ep {ep+1:>4}/{episodes} eps {eps:.2f} reward {entry['mean_reward']:+.2f} "
                  f"contained {entry['containment_rate']:.0%} damage {entry['mean_damage']:.2f} "
                  f"({time.time()-t0:.0f}s)", flush=True)

    return {
        "agent": ResponseAgent(online),
        "history": history,
        "train_seconds": time.time() - t0,
        "train_nodes": estate.n_nodes,
        "episodes": episodes,
    }
