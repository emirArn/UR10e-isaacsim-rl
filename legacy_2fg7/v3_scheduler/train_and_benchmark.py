#!/usr/bin/env python3
"""
Train High-Level PPO Scheduler (v3) in pure PyTorch (~20 seconds on CPU),
export TorchScript scheduler.pt, and run the 4-way paper benchmark:
  1. 6-DoF Locked Rail (FIFO)
  2. 7-DoF + FIFO (front-most object)
  3. 7-DoF + Nearest (closest to current rail position)
  4. 7-DoF + RL Scheduler (trained PPO policy)
"""
import time
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from scheduler_env import ConveyorSchedulingEnv, MAX_SLOTS


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor(x)


def eval_policy(env_kwargs: dict, policy_fn, n_episodes: int = 80):
    pick_rates, throughputs, travels = [], [], []
    for ep in range(n_episodes):
        env = ConveyorSchedulingEnv(**env_kwargs, seed=1000 + ep)
        obs = env.reset()
        done = False
        while not done:
            act = policy_fn(env, obs)
            obs, _, done, info = env.step(act)
        total = info["picked"] + info["missed"]
        pick_rates.append(100.0 * info["picked"] / max(total, 1))
        throughputs.append(60.0 * info["picked"] / max(info["t"], 1e-3))
        travels.append(info["travel"] / max(info["picked"], 1))
    return (
        np.mean(pick_rates), np.std(pick_rates),
        np.mean(throughputs), np.mean(travels),
    )


def fifo_policy(env: ConveyorSchedulingEnv, obs: np.ndarray) -> int:
    # Slot 0 is front-most; pick first catchable in FIFO order
    for i, o in enumerate(env.objects):
        catchable, _, _ = env._compute_intercept(o["y"])
        if catchable:
            return i
    return MAX_SLOTS  # wait


def nearest_policy(env: ConveyorSchedulingEnv, obs: np.ndarray) -> int:
    best_i, best_d = MAX_SLOTS, 1e9
    for i, o in enumerate(env.objects):
        catchable, _, y_int = env._compute_intercept(o["y"])
        if catchable:
            d = abs(y_int - env.y_rail)
            if d < best_d:
                best_d = d
                best_i = i
    return best_i


def train_ppo(total_updates: int = 180, rollout_steps: int = 1024):
    env = ConveyorSchedulingEnv(seed=42)
    net = ActorCritic(env.obs_dim, env.act_dim)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4)

    obs = env.reset()
    t0 = time.monotonic()

    for upd in range(1, total_updates + 1):
        obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], []
        for _ in range(rollout_steps):
            x = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                logits = net.actor(x)
                val = net.critic(x).squeeze(-1)
                dist = Categorical(logits=logits)
                act = dist.sample()
                logp = dist.log_prob(act)

            next_obs, rew, done, _ = env.step(int(act.item()))
            obs_buf.append(obs)
            act_buf.append(act.item())
            logp_buf.append(logp.item())
            rew_buf.append(rew)
            done_buf.append(done)
            val_buf.append(val.item())
            obs = env.reset() if done else next_obs

        # Compute GAE returns
        with torch.no_grad():
            last_v = net.critic(torch.from_numpy(obs).unsqueeze(0)).item()
        adv = np.zeros(rollout_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(rollout_steps)):
            nv = last_v if t == rollout_steps - 1 else val_buf[t + 1]
            mask = 0.0 if done_buf[t] else 1.0
            delta = rew_buf[t] + 0.98 * nv * mask - val_buf[t]
            gae = delta + 0.98 * 0.95 * mask * gae
            adv[t] = gae
        ret = adv + np.array(val_buf, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.from_numpy(np.array(obs_buf, dtype=np.float32))
        act_t = torch.tensor(act_buf, dtype=torch.long)
        old_logp_t = torch.tensor(logp_buf, dtype=torch.float32)
        ret_t = torch.from_numpy(ret)
        adv_t = torch.from_numpy(adv)

        for _ in range(4):
            idx = np.random.permutation(rollout_steps)
            for start in range(0, rollout_steps, 256):
                mb = idx[start:start + 256]
                dist = Categorical(logits=net.actor(obs_t[mb]))
                new_logp = dist.log_prob(act_t[mb])
                ratio = (new_logp - old_logp_t[mb]).exp()
                s1 = ratio * adv_t[mb]
                s2 = torch.clamp(ratio, 0.8, 1.2) * adv_t[mb]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = ((net.critic(obs_t[mb]).squeeze(-1) - ret_t[mb]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = p_loss + 0.5 * v_loss - 0.01 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        if upd % 45 == 0 or upd == total_updates:
            rl_fn = lambda e, o: int(net.actor(torch.from_numpy(o).unsqueeze(0)).argmax(dim=-1).item())
            m_rate, _, m_tp, _ = eval_policy({}, rl_fn, n_episodes=25)
            print(f"[Update {upd:3d}/{total_updates}] ({time.monotonic()-t0:4.1f}s) "
                  f"RL Pick Rate: {m_rate:5.1f}% | Throughput: {m_tp:4.1f} obj/min")

    # Export standalone TorchScript actor
    scripted = torch.jit.script(net.actor.eval())
    out_path = "/home/emirhan/isaac_ur10e_export/v3_scheduler/scheduler.pt"
    scripted.save(out_path)
    print(f"\nExported TorchScript scheduler: {out_path}")
    return net


def main():
    net = train_ppo(total_updates=180)
    rl_fn = lambda e, o: int(net.actor(torch.from_numpy(o).unsqueeze(0)).argmax(dim=-1).item())

    print("\n================ 4-WAY PAPER BENCHMARK (80 episodes x 40 objects = 3200 objects) ================")
    configs = [
        ("1. 6-DoF Sabit (Ray Kilitli)", {"rail_min_y": 0.65, "rail_max_y": 1.35}, fifo_policy),
        ("2. 7-DoF + FIFO (En Ondeki)",  {}, fifo_policy),
        ("3. 7-DoF + Nearest (En Yakin)", {}, nearest_policy),
        ("4. 7-DoF + RL Scheduler (v3)", {}, rl_fn),
    ]
    print(f"{'Yontem':<32} | {'Yakalama (%)':>14} | {'Iskalama (%)':>12} | {'Hiz (parca/dk)':>14} | {'Ray/Parca (m)':>13}")
    print("-" * 97)
    for name, kw, fn in configs:
        mr, sr, tp, tr = eval_policy(kw, fn, n_episodes=80)
        print(f"{name:<32} | {mr:6.1f} +- {sr:4.1f} | {100.0-mr:11.1f}% | {tp:14.1f} | {tr:13.2f}")


if __name__ == "__main__":
    main()
