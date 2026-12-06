"""evaluate and compare print exactly one JSON object with the numbers of lab08_core."""

import hashlib
import json

import numpy as np
import pytest

from conftest import reference_q, run_cli
from lab08_core import (ShopParams, compare_strategies, greedy_policy, legal_mask, run_q_learning,
                        run_value_iteration, score_policy)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import Settings, evaluate, start_training

EVALUATE_KEYS = {"days_trained", "fee", "seed", "score", "optimum", "regret", "policy",
                 "q_sha256"}


def one_json_object(stdout: str) -> dict:
    """stdout must hold one JSON object and nothing else."""
    assert stdout.endswith("\n") and stdout.count("\n") == 1, stdout
    value = json.loads(stdout)
    assert isinstance(value, dict)
    return value


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    out = tmp_path_factory.mktemp("eval") / "ckpt.json"
    trained = run_cli("train", "--fee", 100, "--days", 1500, "--seed", 3, "--out", out)
    assert trained.returncode == 0, trained.stderr
    result = run_cli("evaluate", out)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    return one_json_object(result.stdout)


def test_evaluate_has_the_required_keys(evaluated):
    assert EVALUATE_KEYS <= evaluated.keys()
    assert (evaluated["days_trained"], evaluated["fee"], evaluated["seed"]) == (1500, 100, 3)


def test_evaluate_numbers_match_lab08_core(evaluated):
    params = ShopParams(order_fixed_cost=100)
    q = reference_q(100, 3, 1500)
    policy = greedy_policy(q, legal_mask(params))
    assert evaluated["score"] == score_policy(params, policy, 0.95)
    assert evaluated["optimum"] == run_value_iteration(params, 0.95, bellman_backup).score
    assert evaluated["regret"] == evaluated["optimum"] - evaluated["score"]
    assert evaluated["policy"] == policy.probs.argmax(axis=1).tolist()
    expected_hash = hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()
    assert evaluated["q_sha256"] == expected_hash


def test_evaluate_policy_is_eleven_legal_orders(evaluated):
    policy = evaluated["policy"]
    assert len(policy) == 11
    assert all(type(order) is int and 0 <= order <= 10 - stock
               for stock, order in enumerate(policy))
    assert evaluated["regret"] >= -1e-6


def test_greedy_policy_breaks_ties_towards_the_smaller_order():
    report = evaluate(start_training(Settings(100, 0)))  # all legal Q values are 0
    assert report["policy"] == [0] * 11
    assert report["days_trained"] == 0


def test_resumed_and_single_runs_evaluate_identically(tmp_path):
    a, ab, whole = tmp_path / "a.json", tmp_path / "ab.json", tmp_path / "whole.json"
    for args in (("--days", 1000, "--out", a), ("--days", 3000, "--resume", a, "--out", ab),
                 ("--days", 4000, "--out", whole)):
        assert run_cli("train", "--fee", 100, "--seed", 0, *args).returncode == 0
    first = one_json_object(run_cli("evaluate", ab).stdout)
    second = one_json_object(run_cli("evaluate", whole).stdout)
    assert first == second and first["days_trained"] == 4000


@pytest.fixture(scope="module")
def compared():
    result = run_cli("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert result.returncode == 0, result.stderr
    return one_json_object(result.stdout)


def test_compare_has_the_three_routes_of_comparison_rows(compared):
    assert (compared["fee"], compared["days"], compared["n_seeds"]) == (200, 300, 2)
    assert [r["route"] for r in compared["routes"]] == ["order-up-to sweep", "value iteration",
                                                        "Q-learning"]
    assert [r["runs"] for r in compared["routes"]] == [2, 1, 2]
    for row in compared["routes"]:
        assert {"route", "runs", "regret_mean", "score_sd"} <= row.keys()


def test_compare_numbers_equal_compare_strategies(compared):
    params = ShopParams(order_fixed_cost=200)
    direct = compare_strategies(params, 0.95, backup=bellman_backup, choose_action=epsilon_greedy,
                                update=q_update, q_steps=300, seeds=(0, 1))
    assert compared["optimum"] == direct.optimum
    for printed, row in zip(compared["routes"], direct.rows(), strict=True):
        assert printed.keys() == row.keys()
        for key in row:
            if key != "seconds_per_run":  # wall-clock time differs from run to run
                assert printed[key] == row[key], key


def test_compare_q_learning_uses_seeds_zero_to_k_minus_one(compared):
    params = ShopParams(order_fixed_cost=200)
    scores = [run_q_learning(params, 0.95, 300, seed, epsilon_greedy, q_update).score
              for seed in (0, 1)]
    q_row = compared["routes"][2]
    assert q_row["score_mean"] == float(np.mean(scores))
    assert q_row["env_steps"] == 300
