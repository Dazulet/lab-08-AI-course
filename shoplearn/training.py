"""Q-learning on the shop, in pieces that can stop and continue.

``run_q_learning`` in ``lab08_core`` is the reference: it builds everything, runs ``n_steps``
days in one loop and throws the table away. Here the same loop is split in two:

* ``start_training`` does exactly what ``run_q_learning`` does before its loop
  (seeds, generators, the table, the visit counts, the first ``reset``);
* ``train_days`` runs the body of that loop for some number of days.

Everything the loop changes lives in a ``TrainingState``, and ``shoplearn.checkpoint`` writes
that object to a file and reads it back. So training A days, saving, loading and training B
more days runs exactly the same arithmetic as one run of A + B days.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from lab08_core import (InventoryEnv, ShopParams, greedy_policy, legal_mask, run_value_iteration,
                        score_policy)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update

GAMMA = 0.95
DEFAULT_ALPHA = 0.5
DEFAULT_HALF_LIFE = 50.0
DEFAULT_EPSILON = 0.2


@dataclass(frozen=True)
class Settings:
    """What defines a training run. Two sessions of one run must have equal settings."""

    fee: int
    seed: int
    alpha: float = DEFAULT_ALPHA
    half_life: float = DEFAULT_HALF_LIFE
    epsilon: float = DEFAULT_EPSILON
    gamma: float = GAMMA

    def __post_init__(self) -> None:
        """Reject settings outside the ranges of the README (raises ``ValueError``)."""
        for name in ("fee", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
        if not 0.0 < self.alpha <= 1.0:  # also false for NaN
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha!r}")
        if not self.half_life > 0.0:  # NaN fails this test too; +inf is allowed
            raise ValueError(f"half-life must be > 0 (inf allowed), got {self.half_life!r}")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0, 1], got {self.epsilon!r}")
        if self.gamma != GAMMA:
            raise ValueError(f"gamma must be {GAMMA}, got {self.gamma!r}")

    @property
    def params(self) -> ShopParams:
        """The shop: the default one with this delivery fee."""
        return ShopParams(order_fixed_cost=self.fee)


@dataclass
class TrainingState:
    """Everything the training loop reads or changes, between two days.

    Attributes:
        settings: The run's settings.
        days_trained: Days played over all sessions so far.
        q: The table, float64 ``(11, 11)``, ``-inf`` on orders that do not fit.
        visits: How often each (stock, order) pair was updated, float64 like in the reference.
        env: The shop, with its stock, day of the episode and demand generator.
        agent_rng: The generator of the epsilon-greedy choices.
    """

    settings: Settings
    days_trained: int
    q: np.ndarray
    visits: np.ndarray
    env: InventoryEnv
    agent_rng: np.random.Generator

    @property
    def mask(self) -> np.ndarray:
        """Which orders fit at which stock."""
        return legal_mask(self.env.params)

    @property
    def stock(self) -> int:
        """The stock the shop is in now: the state of the next day's decision."""
        return self.env.get_state()["stock"]


def start_training(settings: Settings) -> TrainingState:
    """Set up a run as ``run_q_learning`` does before its loop, with no day played yet."""
    params = settings.params
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    visits = np.zeros(mask.shape)
    env.reset(seed=env_seed)
    return TrainingState(settings, 0, q, visits, env, agent_rng)


def train_days(run: TrainingState, n_days: int) -> None:
    """Play ``n_days`` more days and update ``run`` in place.

    The body is the loop of ``run_q_learning``, line for line: choose, step, step size from the
    visit count, update, then reset after the 100th day of an episode. The reset keeps the
    demand stream going (``seed=None``), so it is part of the saved state, not a fresh start.
    """
    if isinstance(n_days, bool) or not isinstance(n_days, int) or n_days < 1:
        raise ValueError(f"days must be an integer >= 1, got {n_days!r}")
    s = run.settings
    q, visits, env, rng, mask = run.q, run.visits, run.env, run.agent_rng, run.mask
    state = run.stock
    for _ in range(n_days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, s.gamma, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going
    run.days_trained += n_days


def q_sha256(q: np.ndarray) -> str:
    """The fingerprint of a table, as the README defines it."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(run: TrainingState) -> dict:
    """The answer of ``evaluate``: settings, greedy policy, its score, the optimum, the hash."""
    params = run.settings.params
    policy = greedy_policy(run.q, run.mask)
    score = score_policy(params, policy, run.settings.gamma)
    optimum = run_value_iteration(params, run.settings.gamma, bellman_backup).score
    for name, value in (("score", score), ("optimum", optimum)):
        if not math.isfinite(value):
            raise ValueError(f"{name} is not a finite number")
    return {
        "days_trained": run.days_trained,
        "fee": run.settings.fee,
        "seed": run.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(order) for order in policy.probs.argmax(axis=1)],
        "q_sha256": q_sha256(run.q),
    }
