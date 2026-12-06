"""The three learner functions brought over from Lab 07, with the same signatures.

* ``bellman_backup`` is the one-step lookahead of value iteration.
* ``epsilon_greedy`` picks an order while Q-learning explores.
* ``q_update`` is one Q-learning step on ``q[state, action]``.

``lab08_core.run_value_iteration``, ``run_q_learning`` and ``compare_strategies`` call them,
and so does ``shoplearn.training``.
"""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2]  (shape: states x actions)."""
    p_next, reward, mask, v = np.asarray(p_next), np.asarray(reward), np.asarray(mask, dtype=bool), np.asarray(v)
    n_actions, n_states, _ = p_next.shape
    assert p_next.shape == (n_actions, n_states, n_states), f"p_next must be (actions, states, states), got {p_next.shape}"
    assert reward.shape == mask.shape == (n_states, n_actions), "reward and mask must be (states, actions)"
    assert v.shape == (n_states,), f"v must be (states,), got {v.shape}"
    expected_next = np.einsum("ast,t->sa", p_next, v)  # sum over the NEXT stock s2
    q = reward + gamma * expected_next
    return np.where(mask, q, -np.inf)                  # orders that do not fit can never be chosen


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon return a uniformly random order that fits, otherwise the best order that fits."""
    legal = np.flatnonzero(mask[state])
    if legal.size == 0:
        raise ValueError(f"no order fits at stock {state}")
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])  # ties go to the smaller order, as in greedy_policy


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update q[state, action] in place with one Q-learning step. Return nothing."""
    if not mask[state, action]:
        raise ValueError(f"order {action} does not fit at stock {state}")
    # Truncation is not termination: the shop goes on, so the target always looks ahead.
    best_next = q[next_state, mask[next_state]].max()
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
