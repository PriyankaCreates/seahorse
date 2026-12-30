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

    def observe(self, x, y, task: int, step: int, groups=None, noisy=None):
        self._noisy = noisy  # analysis bookkeeping only: which examples are known to be mislabelled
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
        self.mem.add(x, y, out.detach(), task=task, step=step, groups=groups, noisy=getattr(self, "_noisy", None))
        return loss


class PurifiedReplay(Replay):
    """Buffer purification in the style of noise-robust continual learning methods.

    Every ``purify_every`` steps each stored trace gets a keep-score and, when the store is full,
    the lowest-scoring trace of the largest class is forgotten.

    * ``score="centrality"``: the purification step of SPR (Kim et al., 2021): within each class,
      eigenvector centrality of the cosine-similarity graph of the network's features, so traces
      that look unlike the rest of their class are dropped. SPR computes these features with a
      separately trained self-supervised network; here the continual learner's own penultimate
      features are used, because self-supervised pre-training is out of reach on a CPU.
    * ``score="loss"``: the small-loss selection that CNLL (Karim et al., 2022) uses to split its
      buffer into clean and noisy parts: traces with the highest current loss are dropped. CNLL
      also trains on the noisy part with semi-supervised learning, which is not reproduced here.
    """

    def __init__(self, model, memory, score="loss", purify_every=50, **kw):
        super().__init__(model, memory, **kw)
        self.score, self.purify_every = score, purify_every

    @torch.no_grad()
    def purify(self):
        mem = self.mem
        n = mem.size
        if n == 0:
            return
        was = self.model.training
        self.model.eval()
        x, y = mem.x[:n], mem.y[:n]
        if self.score == "loss":
            losses = torch.cat([F.cross_entropy(self.model(x[i:i + 500]), y[i:i + 500], reduction="none")
                                for i in range(0, n, 500)])
            mem.scores[:n] = -losses.numpy()
        else:
            feats = torch.cat([self.model.embed(x[i:i + 500]) for i in range(0, n, 500)])
            feats = F.normalize(feats, dim=1)
            scores = np.zeros(n)
            for c in torch.unique(y):
                idx = torch.nonzero(y == c).flatten()
                f = feats[idx]
                sim = (f @ f.T).clamp(min=0)
                v = torch.ones(len(idx)) / len(idx)
                for _ in range(30):  # power iteration for the leading eigenvector
                    v = sim @ v
                    v = v / v.norm().clamp(min=1e-12)
                scores[idx.numpy()] = (v / v.max().clamp(min=1e-12)).numpy()
            mem.scores[:n] = scores
        self.model.train(was)

    def loss(self, x, y, task, step, groups):
        if step % self.purify_every == 0:
            self.purify()
        return super().loss(x, y, task, step, groups)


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
# The same ablations on top of DER++ (used for CIFAR-10N, where the DER++ variant is the one that helps)
for _k in [k for k in ABLATIONS if k.startswith("hippo-")]:
    ABLATIONS["hippo++" + _k[len("hippo"):]] = ABLATIONS[_k]
PURIFIERS = {"spr-lite++": "centrality", "cnll-lite++": "loss"}
DER_ALPHA = 0.3
METHODS = ["finetune", "joint", "ewc", *BASELINES, *ABLATIONS, *PURIFIERS]

LABELS = {
    "finetune": "Fine-tuning", "joint": "Joint (upper bound)", "ewc": "Online EWC", "er": "ER (reservoir)",
    "er-balanced": "ER (balanced)", "der++": "DER++", "hippo": "Seahorse",
    "hippo++": "Seahorse + DER++", "hippo-no-schedule": "without scheduled replay",
    "hippo-no-forgetting-rule": "without controlled forgetting", "hippo-no-reinforcement": "without reinforcement",
    "spr-lite++": "SPR-style purification (DER++)", "cnll-lite++": "CNLL-style purification (DER++)",
    "hippo-forget-weak": "forget weakest traces only",
    "hippo-forget-consolidated": "forget consolidated traces only",
}
for _k in [k for k in LABELS if k.startswith("hippo-")]:
    LABELS["hippo++" + _k[len("hippo"):]] = LABELS[_k] + " (on DER++)"


def hippo_memory(method: str, hippo_params=None) -> dict:
    cfg = {**HIPPO, **(hippo_params or {})}
    abl = ABLATIONS[method]
    cfg.update(abl)
    return cfg


def build_learner(method: str, model, x_shape, *, buffer=500, replay_batch=32, seed=0, lr=0.05,
                  optimizer="sgd", ewc_lambda=100.0, hippo_params=None, n_classes=10):
    if method == "finetune":
        return FineTune(model, lr=lr, optimizer=optimizer)
    if method == "ewc":
        return EWC(model, lr=lr, optimizer=optimizer, lam=ewc_lambda)
    if method in PURIFIERS:
        mem = EpisodicMemory(buffer, x_shape, n_classes, policy="balanced", evict="score", sampling="uniform",
                             reinforce=False, replay_batch=replay_batch, seed=seed)
        return PurifiedReplay(model, mem, score=PURIFIERS[method], replay_batch=replay_batch, lr=lr,
                              optimizer=optimizer, alpha=DER_ALPHA)
    if method in BASELINES:
        mem_kw = dict(BASELINES[method])
        alpha = DER_ALPHA if method == "der++" else 0.0
    elif method in ABLATIONS:
        mem_kw = hippo_memory(method, hippo_params)
        alpha = DER_ALPHA if method.startswith("hippo++") else 0.0
    else:
        raise ValueError(method)
    mem = EpisodicMemory(buffer, x_shape, n_classes, policy=mem_kw.pop("policy"), replay_batch=replay_batch, seed=seed, **mem_kw)
    return Replay(model, mem, replay_batch=replay_batch, lr=lr, optimizer=optimizer, alpha=alpha)
