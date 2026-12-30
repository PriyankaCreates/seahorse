"""The 'hippocampus': a small episodic store with memory strength, reinforcement and forgetting.

Every stored trace carries a *stability* S (in optimizer steps) and the step of its last review.
Its predicted retention follows an Ebbinghaus forgetting curve,

    R = exp(-(now - last_review) / S),

so a trace that has not been rehearsed for a while is at risk of being forgotten.

* **Reinforcement (repetition).** Each time a trace is replayed, the network tries to recall it.
  A correct recall multiplies S by ``grow`` (the spacing effect: the next review can wait longer);
  a failed recall multiplies S by ``lapse``. With ``reinforce=False`` S never changes.
* **Scheduled replay.** With ``sampling="retention"`` replay draws traces with probability
  proportional to ``1 - R + eps``: the ones closest to being forgotten come up first, the way
  spaced-repetition systems schedule reviews. ``sampling="uniform"`` is plain experience replay.
* **Controlled forgetting.** When the store is full, admission is decided by reservoir sampling
  (so every method admits the same number of new traces). The victim is chosen from the largest
  group (class, or task in domain-incremental streams) by ``evict``:
  ``"weak"`` forgets the trace with the lowest stability, ``"consolidated"`` the highest
  (the network already knows it), ``"random"`` any of them. With ``min_reviews`` > 0 only traces
  recalled at least that many times are judged; if none qualifies, a random one is forgotten.
  ``"hybrid"`` forgets a trace that keeps failing recall if there is one (its stability has been
  cut ``fail_streak`` times more than it grew), and otherwise the most consolidated trace.
  ``policy="reservoir"`` ignores groups and evicts the reservoir slot, as in standard ER.
"""
from __future__ import annotations

import numpy as np
import torch


class EpisodicMemory:
    def __init__(self, capacity: int, x_shape: tuple, n_classes: int = 10, *, policy: str = "reservoir",
                 evict: str = "random", sampling: str = "uniform", reinforce: bool = False,
                 s0: float | None = None, grow: float = 2.0, lapse: float = 0.5, eps: float = 0.1,
                 min_reviews: int = 0, fail_streak: int = 3,
                 replay_batch: int = 32, seed: int = 0):
        assert policy in {"reservoir", "balanced"}
        assert evict in {"random", "weak", "consolidated", "hybrid", "score"}
        assert sampling in {"uniform", "retention"}
        self.capacity = capacity
        self.policy, self.evict, self.sampling, self.reinforce = policy, evict, sampling, reinforce
        # Default initial stability: the average gap between reviews under uniform replay.
        self.s0 = float(s0) if s0 is not None else max(1.0, capacity / replay_batch)
        self.grow, self.lapse, self.eps = grow, lapse, eps
        self.min_reviews = min_reviews
        self.fail_streak = fail_streak
        self.failing_threshold = max(1.0, self.s0 * lapse ** fail_streak)
        self.rng = np.random.default_rng(seed)
        self.x = torch.zeros((capacity, *x_shape))
        self.y = torch.zeros(capacity, dtype=torch.long)
        self.z = torch.zeros(capacity, n_classes)        # logits at storage time (for DER-style replay)
        self.group = np.zeros(capacity, dtype=np.int64)  # class or task used for balancing
        self.task = np.zeros(capacity, dtype=np.int64)
        self.stability = np.full(capacity, self.s0)
        self.last = np.zeros(capacity)
        self.reviews = np.zeros(capacity, dtype=np.int64)
        self.size = 0
        self.n_seen = 0
        self.n_evicted = 0
        # Bookkeeping for analysis only (never read by the algorithm): whether each trace is
        # known to be mislabelled, and why each forgotten trace was forgotten.
        self.noisy = np.zeros(capacity, dtype=bool)
        # External keep-scores (higher = keep), used only by evict="score" (purification baselines).
        self.scores = np.full(capacity, np.inf)
        self.evictions = {}
        self._last_reason = "reservoir"

    def __len__(self):
        return self.size

    # ----------------------------------------------------------------------------- encoding
    def add(self, x, y, z=None, *, task: int, step: int, groups=None, noisy=None):
        """Offer a batch of new experiences to the store."""
        groups = y.numpy() if groups is None else np.asarray(groups)
        for i in range(len(y)):
            self.n_seen += 1
            if self.size < self.capacity:
                slot = self.size
                self.size += 1
            else:
                j = self.rng.integers(0, self.n_seen)
                if j >= self.capacity:
                    continue
                if self.policy == "reservoir":
                    slot, self._last_reason = j, "reservoir"
                else:
                    slot = self._victim()
                self.n_evicted += 1
                key = (self._last_reason, bool(self.noisy[slot]))
                self.evictions[key] = self.evictions.get(key, 0) + 1
            self.x[slot] = x[i]
            self.y[slot] = y[i]
            if z is not None:
                self.z[slot] = z[i]
            self.group[slot] = groups[i]
            self.task[slot] = task
            self.stability[slot] = self.s0
            self.last[slot] = step
            self.reviews[slot] = 0
            self.noisy[slot] = bool(noisy[i]) if noisy is not None else False
            self.scores[slot] = np.inf  # not yet judged by a purification baseline

    def _victim(self) -> int:
        g = self.group[: self.size]
        vals, counts = np.unique(g, return_counts=True)
        largest = vals[counts == counts.max()]
        cand = np.flatnonzero(np.isin(g, largest))
        if self.evict == "random":
            self._last_reason = "random"
            return int(self.rng.choice(cand))
        if self.evict == "score":
            sc = self.scores[cand] + self.rng.random(len(cand)) * 1e-9
            self._last_reason = "score" if np.isfinite(sc).any() else "random"
            return int(cand[np.argmin(sc)])
        if self.min_reviews > 0:
            # only judge traces that have been tested often enough; otherwise forget at random
            judged = cand[self.reviews[cand] >= self.min_reviews]
            if len(judged) == 0:
                self._last_reason = "random"
                return int(self.rng.choice(cand))
            cand = judged
        jitter = self.rng.random(len(cand)) * 1e-6  # break ties at random
        s = np.log(self.stability[cand]) + jitter
        if self.evict == "hybrid":
            # A trace that keeps failing recall (stability cut by `lapse` fail_streak times) cannot be
            # integrated, often because it is mislabelled: forget it first. Otherwise forget the
            # most consolidated trace, which the network no longer needs the store for.
            # Stability never drops below 1, so the threshold is capped at 1: otherwise a small store
            # (s0 = capacity / replay_batch) or a long fail_streak would put it out of reach and
            # silently switch the rule off.
            failing = self.stability[cand] <= self.failing_threshold + 1e-9
            if failing.any():
                self._last_reason = "failing"
                return int(cand[failing][np.argmin(s[failing])])
            self._last_reason = "consolidated"
            return int(cand[np.argmax(s)])
        self._last_reason = self.evict
        return int(cand[np.argmin(s)] if self.evict == "weak" else cand[np.argmax(s)])

    # ----------------------------------------------------------------------------- retrieval
    def retention(self, step: int) -> np.ndarray:
        n = self.size
        return np.exp(-(step - self.last[:n]) / self.stability[:n])

    def sample(self, k: int, step: int):
        """Return indices of k traces to replay (without replacement)."""
        n = self.size
        k = min(k, n)
        if k == 0:
            return np.zeros(0, dtype=np.int64)
        if self.sampling == "uniform":
            return self.rng.choice(n, size=k, replace=False)
        w = 1.0 - self.retention(step) + self.eps
        return self.rng.choice(n, size=k, replace=False, p=w / w.sum())

    def batch(self, idx):
        idx_t = torch.as_tensor(idx, dtype=torch.long)
        return self.x[idx_t], self.y[idx_t], self.z[idx_t]

    # ----------------------------------------------------------------------------- consolidation
    def update(self, idx, correct, step: int):
        """Record the outcome of replaying ``idx``: reinforce recalled traces, weaken failed ones."""
        idx = np.asarray(idx)
        correct = np.asarray(correct, dtype=bool)
        if self.reinforce:
            self.stability[idx[correct]] *= self.grow
            self.stability[idx[~correct]] = np.maximum(1.0, self.stability[idx[~correct]] * self.lapse)
        self.last[idx] = step
        self.reviews[idx] += 1

    def composition(self):
        """Number of stored traces per task."""
        return np.bincount(self.task[: self.size], minlength=int(self.task[: self.size].max(initial=0)) + 1)
