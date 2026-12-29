"""Continual learners. All of them see the same stream, one mini-batch at a time, once.

Baselines: fine-tuning, joint training (upper bound), online EWC, experience replay (ER) with a
reservoir buffer, ER with a class-balanced buffer, and DER++. The hippocampus-inspired learners
(``hippo`` and ``hippo++``) are ER and DER++ with an :class:`EpisodicMemory` that reinforces,
schedules and forgets traces. Every replay method gets the same buffer size and replay batch.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call, grad, vmap

from .memory import EpisodicMemory


class Learner:
    uses_memory = False

    def __init__(self, model, lr=0.05, optimizer="sgd", **_):
        self.model = model
        self.opt = (torch.optim.SGD(model.parameters(), lr=lr) if optimizer == "sgd"
                    else torch.optim.Adam(model.parameters(), lr=lr))

    def observe(self, x, y, task: int, step: int, groups=None):
        self.model.train()
        self.opt.zero_grad()
        loss = self.loss(x, y, task, step, groups)
        loss.backward()
        self.opt.step()
        return loss.item()

    def loss(self, x, y, task, step, groups):
        return F.cross_entropy(self.model(x), y)

    def end_task(self, task: int, x, y):
        pass


class FineTune(Learner):
    """Plain sequential training: the catastrophic-forgetting lower bound."""


class EWC(Learner):
    """Online elastic weight consolidation (Kirkpatrick et al., 2017; Schwarz et al., 2018)."""

    def __init__(self, model, lam=100.0, gamma=1.0, fisher_samples=500, **kw):
        super().__init__(model, **kw)
        self.lam, self.gamma, self.fisher_samples = lam, gamma, fisher_samples
        self.fisher = None
        self.anchor = None

    def loss(self, x, y, task, step, groups):
        loss = F.cross_entropy(self.model(x), y)
        if self.fisher is not None:
            pen = sum((f * (p - a) ** 2).sum() for p, f, a in zip(self.model.parameters(), self.fisher, self.anchor))
            loss = loss + 0.5 * self.lam * pen
        return loss

    def end_task(self, task, x, y):
        idx = torch.randperm(len(y))[: self.fisher_samples]
        params = {k: v.detach() for k, v in self.model.named_parameters()}
        self.model.eval()

        def single(p, xi, yi):
            out = functional_call(self.model, p, (xi.unsqueeze(0),))
            return F.cross_entropy(out, yi.unsqueeze(0))

        fisher = [torch.zeros_like(p) for p in self.model.parameters()]
        for chunk in idx.split(100):
            g = vmap(grad(single), in_dims=(None, 0, 0))(params, x[chunk], y[chunk])
            for i, k in enumerate(params):
                fisher[i] += (g[k] ** 2).sum(0)
        fisher = [f / len(idx) for f in fisher]
        self.fisher = fisher if self.fisher is None else [self.gamma * a + b for a, b in zip(self.fisher, fisher)]
        self.anchor = [p.detach().clone() for p in self.model.parameters()]


class Replay(Learner):
    """Experience replay (ER) and DER++ over an :class:`EpisodicMemory`.

    ``alpha`` > 0 adds DER++'s logit-matching term on a second replay batch (Buzzega et al., 2020).
    Every replayed trace is also a recall test; its outcome goes back to the memory.
    """
    uses_memory = True

    def __init__(self, model, memory: EpisodicMemory, replay_batch=32, alpha=0.0, beta=1.0, **kw):
        super().__init__(model, **kw)
        self.mem = memory
        self.replay_batch = replay_batch
        self.alpha, self.beta = alpha, beta
        self.replay_log = []  # (step, task of each replayed trace) for the spacing figure

    def loss(self, x, y, task, step, groups):
        out = self.model(x)
        loss = F.cross_entropy(out, y)
        if len(self.mem) > 0:
            idx = self.mem.sample(self.replay_batch, step)
            mx, my, _ = self.mem.batch(idx)
            mo = self.model(mx)
            loss = loss + self.beta * F.cross_entropy(mo, my)
            self.mem.update(idx, (mo.argmax(1) == my).numpy(), step)
            self.replay_log.append(np.bincount(self.mem.task[idx], minlength=16)[:16])
            if self.alpha > 0:
                idx2 = self.mem.sample(self.replay_batch, step)
                mx2, my2, mz2 = self.mem.batch(idx2)
                mo2 = self.model(mx2)
                loss = loss + self.alpha * F.mse_loss(mo2, mz2)
                self.mem.update(idx2, (mo2.argmax(1) == my2).numpy(), step)
        self.mem.add(x, y, out.detach(), task=task, step=step, groups=groups)
        return loss


# ------------------------------------------------------------------------------------- registry
# Hippocampal settings: balanced store + strength-based forgetting + retention-scheduled replay
# + reinforcement. ``scripts/tune.py`` picks grow / eps / the forgetting rule on validation data
# and passes them in as ``hippo_params``. Ablations then remove one mechanism at a time.
HIPPO = dict(policy="balanced", evict="hybrid", sampling="retention", reinforce=True, grow=2.0, eps=1.0, min_reviews=0, fail_streak=3)

BASELINES = {
    "er": dict(policy="reservoir", evict="random", sampling="uniform", reinforce=False),
    "er-balanced": dict(policy="balanced", evict="random", sampling="uniform", reinforce=False),
    "der++": dict(policy="reservoir", evict="random", sampling="uniform", reinforce=False),
}
ABLATIONS = {
    "hippo": {},
    "hippo++": {},
    "hippo-no-schedule": {"sampling": "uniform"},
    "hippo-no-forgetting-rule": {"evict": "random", "min_reviews": 0},
    "hippo-no-reinforcement": {"reinforce": False},
    "hippo-forget-weak": {"evict": "weak", "min_reviews": 0},
    "hippo-forget-consolidated": {"evict": "consolidated", "min_reviews": 0},
}
DER_ALPHA = 0.3
METHODS = ["finetune", "joint", "ewc", *BASELINES, *ABLATIONS]

LABELS = {
    "finetune": "Fine-tuning", "joint": "Joint (upper bound)", "ewc": "Online EWC", "er": "ER (reservoir)",
    "er-balanced": "ER (balanced)", "der++": "DER++", "hippo": "Hippocampal replay (ours)",
    "hippo++": "Hippocampal DER++ (ours)", "hippo-no-schedule": "without scheduled replay",
    "hippo-no-forgetting-rule": "without controlled forgetting", "hippo-no-reinforcement": "without reinforcement",
    "hippo-forget-weak": "forget weakest traces only",
    "hippo-forget-consolidated": "forget consolidated traces only",
}


def hippo_memory(method: str, hippo_params=None) -> dict:
    cfg = {**HIPPO, **(hippo_params or {})}
    abl = ABLATIONS[method]
    cfg.update(abl)
    return cfg


def build_learner(method: str, model, x_shape, *, buffer=500, replay_batch=32, seed=0, lr=0.05,
                  optimizer="sgd", ewc_lambda=100.0, hippo_params=None):
    if method == "finetune":
        return FineTune(model, lr=lr, optimizer=optimizer)
    if method == "ewc":
        return EWC(model, lr=lr, optimizer=optimizer, lam=ewc_lambda)
    if method in BASELINES:
        mem_kw = dict(BASELINES[method])
        alpha = DER_ALPHA if method == "der++" else 0.0
    elif method in ABLATIONS:
        mem_kw = hippo_memory(method, hippo_params)
        alpha = DER_ALPHA if method == "hippo++" else 0.0
    else:
        raise ValueError(method)
    mem = EpisodicMemory(buffer, x_shape, policy=mem_kw.pop("policy"), replay_batch=replay_batch, seed=seed, **mem_kw)
    return Replay(model, mem, replay_batch=replay_batch, lr=lr, optimizer=optimizer, alpha=alpha)
