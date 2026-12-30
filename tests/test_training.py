import numpy as np
import torch

from seahorse.data import make_benchmark
from seahorse.evaluation import average_accuracy
from seahorse.methods import METHODS, build_learner, hippo_memory
from seahorse.models import make_model
from seahorse.train import run


def test_every_method_runs_and_learns_the_last_task():
    torch.set_num_threads(1)
    b = make_benchmark("split-mnist:synthetic")
    for m in ["finetune", "joint", "ewc", "er", "der++", "hippo", "hippo++"]:
        r = run(b, m, 0, buffer=100)
        assert r["acc"].shape == (5, 5)
        assert r["acc"][-1, -1] > 0.9, m


def test_replay_beats_finetuning_on_synthetic_stream():
    torch.set_num_threads(1)
    b = make_benchmark("split-mnist:synthetic")
    ft = average_accuracy(run(b, "finetune", 0)["acc"])
    hip = average_accuracy(run(b, "hippo", 0, buffer=200)["acc"])
    assert hip > ft + 0.3


def test_ablations_change_one_mechanism():
    base = hippo_memory("hippo")
    assert hippo_memory("hippo-no-schedule")["sampling"] == "uniform"
    assert hippo_memory("hippo-no-reinforcement")["reinforce"] is False
    assert hippo_memory("hippo-no-forgetting-rule")["evict"] == "random"
    for m in ["hippo-no-schedule", "hippo-no-reinforcement", "hippo-no-forgetting-rule"]:
        diff = {k for k in base if base[k] != hippo_memory(m)[k]}
        assert len(diff - {"min_reviews"}) == 1, m


def test_rnn_backbone_and_all_registered_methods_build():
    model = make_model("rows")
    out = model(torch.zeros(3, 28, 28))
    assert out.shape == (3, 10)
    for m in METHODS:
        if m != "joint":
            build_learner(m, make_model("flat"), (784,), buffer=10)


def test_purification_baselines_run_and_score_the_memory():
    torch.set_num_threads(1)
    b = make_benchmark("split-mnist-noise30:synthetic")
    for m in ["spr-lite++", "cnll-lite++"]:
        r = run(b, m, 0, buffer=100)
        assert r["acc"][-1, -1] > 0.5, m
        assert any(reason == "score" for reason, _, _ in r["extra"]["evictions"]), m
