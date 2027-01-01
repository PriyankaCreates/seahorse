import numpy as np
import torch

from seahorse.memory import EpisodicMemory


def fill(mem, n, n_classes=2, task=0, step=0):
    x = torch.randn(n, 4)
    y = torch.arange(n) % n_classes
    mem.add(x, y, task=task, step=step)
    return x, y


def test_capacity_and_reservoir_admission():
    mem = EpisodicMemory(50, (4,), seed=0)
    for s in range(20):
        fill(mem, 32, step=s)
    assert len(mem) == 50
    assert mem.n_seen == 640
    # reservoir admits about capacity * ln(n_seen / capacity) of the overflow
    assert 50 < mem.n_evicted < 250


def test_balanced_store_stays_balanced_across_tasks():
    mem = EpisodicMemory(100, (4,), policy="balanced", seed=0)
    for t in range(5):
        for s in range(30):
            x = torch.randn(32, 4)
            y = 2 * t + torch.randint(0, 2, (32,))
            mem.add(x, y, task=t, step=s)
    counts = np.bincount(mem.y[: len(mem)].numpy(), minlength=10)
    assert counts.max() - counts.min() <= 6


def test_reinforcement_grows_and_lapse_shrinks_stability():
    mem = EpisodicMemory(10, (4,), reinforce=True, s0=8, grow=2.0, lapse=0.5, seed=0)
    fill(mem, 10)
    mem.update(np.array([0, 1]), np.array([True, False]), step=5)
    assert mem.stability[0] == 16 and mem.stability[1] == 4
    assert mem.last[0] == 5 and mem.reviews[1] == 1


def test_no_reinforcement_keeps_stability_fixed():
    mem = EpisodicMemory(10, (4,), reinforce=False, s0=8, seed=0)
    fill(mem, 10)
    mem.update(np.arange(10), np.ones(10, bool), step=3)
    assert np.all(mem.stability == 8)


def test_retention_schedule_prefers_traces_at_risk():
    mem = EpisodicMemory(100, (4,), sampling="retention", reinforce=True, s0=10, eps=0.01, seed=0)
    fill(mem, 100)
    mem.update(np.arange(50), np.ones(50, bool), step=100)  # first half just reviewed
    picks = np.concatenate([mem.sample(10, step=101) for _ in range(200)])
    assert (picks >= 50).mean() > 0.9


def test_sample_without_replacement():
    mem = EpisodicMemory(20, (4,), sampling="retention", seed=0)
    fill(mem, 20)
    idx = mem.sample(15, step=50)
    assert len(set(idx.tolist())) == 15


def test_hybrid_forgets_failing_trace_first_then_consolidated():
    mem = EpisodicMemory(4, (4,), policy="balanced", evict="hybrid", reinforce=True, s0=8, lapse=0.5,
                         fail_streak=3, seed=0)
    mem.add(torch.randn(4, 4), torch.zeros(4, dtype=torch.long), task=0, step=0)
    mem.stability[:] = [8, 64, 1, 16]  # trace 2 failed three times in a row
    assert mem._victim() == 2
    mem.stability[:] = [8, 64, 4, 16]  # nobody failing: forget the most consolidated
    assert mem._victim() == 1


def test_failing_rule_still_fires_when_its_threshold_is_below_the_stability_floor():
    # s0 = 4, lapse^4 = 1/16: the raw threshold 0.25 is below the floor of 1 and was never reached.
    mem = EpisodicMemory(4, (4,), policy="balanced", evict="hybrid", reinforce=True, s0=4, lapse=0.5,
                         fail_streak=4, seed=0)
    mem.add(torch.randn(4, 4), torch.zeros(4, dtype=torch.long), task=0, step=0)
    for _ in range(6):
        mem.update(np.array([2]), np.array([False]), step=1)
    assert mem.stability[2] == 1.0
    mem.stability[[0, 1, 3]] = [4, 64, 16]
    assert mem._victim() == 2


def test_weak_and_consolidated_rules():
    for rule, expect in [("weak", 2), ("consolidated", 1)]:
        mem = EpisodicMemory(4, (4,), policy="balanced", evict=rule, seed=0)
        mem.add(torch.randn(4, 4), torch.zeros(4, dtype=torch.long), task=0, step=0)
        mem.stability[:] = [8, 64, 2, 16]
        assert mem._victim() == expect


def test_eviction_bookkeeping_records_reason_and_noise():
    mem = EpisodicMemory(4, (4,), policy="balanced", evict="hybrid", reinforce=True, s0=8, seed=0)
    mem.add(torch.randn(4, 4), torch.zeros(4, dtype=torch.long), task=0, step=0,
            noisy=np.array([False, False, True, False]))
    mem.stability[:] = [8, 64, 1, 16]
    mem.n_seen = 3  # force admission of the next example
    mem.rng = np.random.default_rng(1)
    while mem.n_evicted == 0:
        mem.add(torch.randn(1, 4), torch.zeros(1, dtype=torch.long), task=0, step=1, noisy=np.array([False]))
    assert mem.evictions == {("failing", True): 1}
    assert not mem.noisy.any()
