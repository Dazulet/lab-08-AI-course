"""The three Lab 07 functions still pass the instructor's checks in lab08_core."""

import numpy as np

from lab08_core import (ShopParams, check_bellman_backup, check_q_learning, legal_mask,
                        run_value_iteration, transition_model)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


def test_check_bellman_backup_passes():
    check_bellman_backup(bellman_backup)


def test_check_bellman_backup_passes_with_a_delivery_fee():
    check_bellman_backup(bellman_backup, ShopParams(order_fixed_cost=200))


def test_check_q_learning_passes():
    check_q_learning(epsilon_greedy, q_update)


def test_bellman_backup_puts_minus_inf_on_orders_that_do_not_fit():
    params = ShopParams()
    p_next, reward = transition_model(params)
    mask = legal_mask(params)
    q = bellman_backup(p_next, reward, mask, np.zeros(params.n_states), 0.95)
    assert np.isneginf(q[~mask]).all()
    assert np.isfinite(q[mask]).all()


def test_epsilon_greedy_breaks_ties_towards_the_smaller_order():
    mask = legal_mask(ShopParams())
    q = np.where(mask, 0.0, -np.inf)
    assert epsilon_greedy(q, 4, 0.0, mask, np.random.default_rng(0)) == 0


def test_value_iteration_converges_with_our_backup():
    result = run_value_iteration(ShopParams(), 0.95, bellman_backup)
    assert np.isfinite(result.score)
