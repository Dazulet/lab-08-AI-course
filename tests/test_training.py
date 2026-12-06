"""The training loop matches run_q_learning bit for bit, also when it is cut in pieces."""

import numpy as np
import pytest

from conftest import reference_q
from shoplearn.training import Settings, q_sha256, start_training, train_days


def trained(settings: Settings, *pieces: int):
    run = start_training(settings)
    for days in pieces:
        train_days(run, days)
    return run


@pytest.mark.parametrize("fee, seed, days", [(0, 0, 1), (100, 0, 100), (100, 0, 4000),
                                             (200, 3, 250), (50, 12345, 1001)])
def test_one_run_equals_the_reference_loop_bit_for_bit(fee, seed, days):
    run = trained(Settings(fee, seed), days)
    expected = reference_q(fee, seed, days)
    assert run.q.dtype == np.float64 and run.q.shape == (11, 11)
    assert run.q.tobytes() == expected.tobytes()
    assert run.days_trained == days


def test_non_default_settings_match_the_reference():
    settings = Settings(150, 9, alpha=0.3, half_life=float("inf"), epsilon=0.05)
    run = trained(settings, 777)
    assert q_sha256(run.q) == q_sha256(reference_q(150, 9, 777, 0.3, float("inf"), 0.05))


@pytest.mark.parametrize("a, b", [(1, 99), (99, 1), (100, 1), (101, 99), (150, 50), (37, 263),
                                  (200, 100), (1000, 3000)])
def test_split_runs_equal_one_run(a, b):
    split = trained(Settings(100, 0), a, b)
    whole = trained(Settings(100, 0), a + b)
    assert split.q.tobytes() == whole.q.tobytes()
    assert split.visits.tobytes() == whole.visits.tobytes()
    assert split.env.get_state() == whole.env.get_state()
    assert split.agent_rng.bit_generator.state == whole.agent_rng.bit_generator.state


def test_many_small_pieces_equal_one_run():
    run = trained(Settings(100, 4), *([7] * 43))
    assert q_sha256(run.q) == q_sha256(reference_q(100, 4, 301))


def test_illegal_orders_stay_minus_inf_and_visits_count_days():
    run = trained(Settings(100, 0), 500)
    mask = run.mask
    assert np.isneginf(run.q[~mask]).all() and np.isfinite(run.q[mask]).all()
    assert run.visits.sum() == 500 and (run.visits[~mask] == 0).all()
    assert run.env.get_state()["day"] == 500 % 100


def test_different_seeds_give_different_tables():
    assert q_sha256(trained(Settings(100, 0), 300).q) != q_sha256(trained(Settings(100, 1), 300).q)


@pytest.mark.parametrize("kwargs", [dict(fee=-1, seed=0), dict(fee=0, seed=-1),
                                    dict(fee=0, seed=0, alpha=0.0), dict(fee=0, seed=0, alpha=1.5),
                                    dict(fee=0, seed=0, alpha=float("nan")),
                                    dict(fee=0, seed=0, half_life=0.0),
                                    dict(fee=0, seed=0, half_life=float("nan")),
                                    dict(fee=0, seed=0, epsilon=-0.1),
                                    dict(fee=0, seed=0, epsilon=1.01),
                                    dict(fee=True, seed=0), dict(fee=1.5, seed=0)])
def test_settings_reject_values_outside_the_ranges(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_settings_accept_infinite_half_life_and_edges():
    Settings(0, 0, alpha=1.0, half_life=float("inf"), epsilon=0.0)
    Settings(0, 0, epsilon=1.0)


@pytest.mark.parametrize("days", [0, -5, 2.0, True])
def test_train_days_rejects_bad_day_counts(days):
    with pytest.raises(ValueError):
        train_days(start_training(Settings(0, 0)), days)
