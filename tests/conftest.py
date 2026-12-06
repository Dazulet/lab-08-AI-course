"""Shared helpers: the instructor's reference loop as an oracle, and running the real CLI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from lab08_core import ShopParams, run_q_learning
from shoplearn.learners import epsilon_greedy, q_update

REPO_ROOT = Path(__file__).resolve().parent.parent


def reference_q(fee: int, seed: int, days: int, alpha: float = 0.5, half_life: float = 50.0,
                epsilon: float = 0.2) -> np.ndarray:
    """The table ``run_q_learning`` ends with.

    ``run_q_learning`` returns only the policy, so the update function is wrapped to catch the
    array it changes in place. The loop itself is the instructor's, untouched.
    """
    box: dict[str, np.ndarray] = {}

    def spy_update(q, *args):
        box["q"] = q
        q_update(q, *args)

    run_q_learning(ShopParams(order_fixed_cost=fee), 0.95, days, seed, epsilon_greedy, spy_update,
                   alpha=alpha, alpha_half_life=half_life, epsilon=epsilon)
    return box["q"]


def run_cli(*args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    """Run ``python -m shoplearn ARGS`` in a new process, as a user would."""
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)], cwd=cwd,
                          capture_output=True, text=True, timeout=600)
