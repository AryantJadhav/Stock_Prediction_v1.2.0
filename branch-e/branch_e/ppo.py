"""Off-policy PPO with crash-penalty rewards (the synopsis' Branch E).

Each announcement is a one-step decision: the policy reads its FinBERT features and either
FLAGS it as crash news or not. The reward makes missing a crash expensive:

    flag a real crash   +20      miss a crash   -20
    false alarm          -1      correct "no"     0

so the policy cannot score well by lazily answering "no" (the majority class).

Off-policy: actions are not taken by the policy being trained. Each round, a BEHAVIOUR
policy -- the previous round's policy mixed with 10 % random choice -- labels the whole
training set; that logged buffer is then reused for several PPO epochs, with every update
corrected by the importance ratio pi_new(a|x) / mu(a|x) and clipped to [0.8, 1.2] (PPO's
clipped surrogate). A critic V(x) estimates the expected reward as the baseline.

The actor starts from the Combo Loss head, so PPO refines it rather than starting cold. The
round kept is the one with the best VALIDATION average precision.

Note for the write-up: in this task the outcome of both actions is known for every
example, so asymmetric-reward PPO is closely related to cost-sensitive classification;
the comparison with Combo Loss in the gate shows whether the RL step adds anything.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from branch_e.heads import Head, predict
from branch_e.metrics import average_precision
from branch_e.settings import SETTINGS, Settings


def rewards(action: np.ndarray, y: np.ndarray, s: Settings = SETTINGS) -> np.ndarray:
    return np.where(action == 1, np.where(y == 1, s.reward_tp, s.reward_fp),
                    np.where(y == 1, s.reward_fn, s.reward_tn)).astype(np.float32)


@dataclass
class PPOResult:
    actor: Head
    best_round: int
    best_val_ap: float
    history: list


def train_ppo(init: Head, x_tr, y_tr, x_va, y_va, groups_va, seed: int, device,
              s: Settings = SETTINGS) -> PPOResult:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    actor = copy.deepcopy(init).to(device)
    critic = Head(x_tr.shape[1], s.hidden, s.dropout).to(device)
    opt_a = torch.optim.Adam(actor.parameters(), lr=s.ppo_lr)
    opt_c = torch.optim.Adam(critic.parameters(), lr=s.ppo_lr)
    xt = torch.as_tensor(x_tr, device=device)

    best = copy.deepcopy(actor.state_dict())
    best_ap = average_precision(predict(actor, x_va, device), y_va, groups_va)
    best_round, history = 0, [best_ap]
    for rnd in range(1, s.ppo_iterations + 1):
        # 1. behaviour policy mu logs one action per training example
        p_old = predict(actor, x_tr, device)
        mu_flag = (1 - s.behaviour_eps) * p_old + s.behaviour_eps * 0.5
        action = (rng.random(len(mu_flag)) < mu_flag).astype(np.int64)
        mu_a = np.where(action == 1, mu_flag, 1 - mu_flag).astype(np.float32)
        r = rewards(action, y_tr, s)

        at = torch.as_tensor(action, device=device)
        mut = torch.as_tensor(mu_a, device=device)
        rt = torch.as_tensor(r, device=device)
        for _ in range(s.ppo_epochs):
            for idx in np.array_split(rng.permutation(len(xt)), max(1, len(xt) // s.batch)):
                i = torch.as_tensor(idx, device=device)
                # 2. critic: expected reward under the logged behaviour (baseline)
                critic.train()
                v = critic(xt[i])
                loss_c = nn.functional.mse_loss(v, rt[i])
                opt_c.zero_grad()
                loss_c.backward()
                opt_c.step()
                adv = (rt[i] - v.detach())
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                # 3. clipped importance-weighted policy update
                actor.train()
                p = torch.sigmoid(actor(xt[i])).clamp(1e-6, 1 - 1e-6)
                pa = torch.where(at[i] == 1, p, 1 - p)
                ratio = pa / mut[i]
                surr = torch.min(ratio * adv, ratio.clamp(1 - s.ppo_clip, 1 + s.ppo_clip) * adv)
                entropy = -(p * p.log() + (1 - p) * (1 - p).log())
                loss_a = -(surr.mean() + s.ppo_entropy * entropy.mean())
                opt_a.zero_grad()
                loss_a.backward()
                opt_a.step()
        ap = average_precision(predict(actor, x_va, device), y_va, groups_va)
        history.append(ap)
        if ap > best_ap:
            best, best_ap, best_round = copy.deepcopy(actor.state_dict()), ap, rnd
    actor.load_state_dict(best)
    return PPOResult(actor, best_round, best_ap, history)
