"""Checkpoint files: a ``TrainingState`` as versioned JSON, checked on every load.

The file is plain JSON (no pickle), so loading it can never run code. Python writes a float
with the shortest text that reads back as the same float, so every number of the table comes
back bit for bit. Orders that do not fit hold ``-inf`` in the table; JSON has no infinity, so
the file stores ``null`` there and the loader puts ``-inf`` back.

A file is rejected (``CheckpointError``) unless every part of it is something this program
could have written: right format name and version, settings in range, an 11 x 11 table with
``null`` exactly where an order does not fit, visit counts that add up to the days trained,
valid generator states, and a table that still has the SHA-256 written next to it.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, legal_mask
from shoplearn.training import Settings, TrainingState, q_sha256

FORMAT = "shoplearn-checkpoint"
VERSION = 1
MAX_BYTES = 1_000_000  # a real checkpoint is about 10 kB
_KEYS = {"format", "version", "settings", "days_trained", "q", "visits", "env", "agent_rng",
         "q_sha256"}
_SETTING_KEYS = {"fee", "seed", "alpha", "half_life", "epsilon", "gamma"}


class CheckpointError(Exception):
    """A checkpoint file is missing, damaged, of another version or inconsistent."""


# ---------------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------------


def to_dict(run: TrainingState) -> dict[str, Any]:
    """The JSON-ready content of a checkpoint."""
    s = run.settings
    mask = run.mask
    q = [[float(run.q[i, j]) if mask[i, j] else None for j in range(mask.shape[1])]
         for i in range(mask.shape[0])]
    return {
        "format": FORMAT,
        "version": VERSION,
        "settings": {
            "fee": s.fee, "seed": s.seed, "alpha": s.alpha,
            "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
            "epsilon": s.epsilon, "gamma": s.gamma,
        },
        "days_trained": run.days_trained,
        "q": q,
        "visits": [[int(v) for v in row] for row in run.visits],
        "env": run.env.get_state(),
        "agent_rng": run.agent_rng.bit_generator.state,
        "q_sha256": q_sha256(run.q),
    }


def dumps(run: TrainingState) -> str:
    """The checkpoint as text. Raises ``ValueError`` if a value cannot be written exactly."""
    return json.dumps(to_dict(run), indent=1, allow_nan=False) + "\n"


def save(run: TrainingState, path: str | os.PathLike[str]) -> None:
    """Write ``run`` to ``path`` atomically, after checking that the text reads back the same.

    The text goes to a temporary file in the same folder, is flushed to disk, and only then
    replaces ``path`` in one step. If anything fails on the way, ``path`` keeps its old content
    (or stays absent) and the temporary file is removed.
    """
    text = dumps(run)
    copy = loads(text)  # the file must pass our own loader before it may exist
    if copy.q.tobytes() != run.q.tobytes() or copy.visits.tobytes() != run.visits.tobytes():
        raise CheckpointError("internal error: the checkpoint does not read back identically")
    _write_atomic(Path(path), text)


def _write_atomic(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                    dir=path.parent if str(path.parent) else ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as tmp:
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------------


def load(path: str | os.PathLike[str]) -> TrainingState:
    """Read and check a checkpoint file."""
    path = Path(path)
    try:
        with path.open("rb") as file:
            raw = file.read(MAX_BYTES + 1)
    except FileNotFoundError:
        raise CheckpointError(f"checkpoint not found: {path}") from None
    except IsADirectoryError:
        raise CheckpointError(f"checkpoint is a directory, not a file: {path}") from None
    except OSError as exc:
        raise CheckpointError(f"cannot read checkpoint {path}: {exc.strerror or exc}") from None
    if len(raw) > MAX_BYTES:
        raise CheckpointError(f"{path} is too large to be a checkpoint")
    try:
        return loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        raise CheckpointError(f"{path} is damaged: not UTF-8 text") from None
    except CheckpointError as exc:
        raise CheckpointError(f"{path}: {exc}") from None


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not allowed")


def loads(text: str) -> TrainingState:
    """Parse and check the text of a checkpoint."""
    try:
        data = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:  # JSONDecodeError is a ValueError
        raise CheckpointError(f"damaged or truncated checkpoint (not valid JSON: {exc})") from None
    return from_dict(data)


def from_dict(data: Any) -> TrainingState:
    """Turn parsed JSON back into a ``TrainingState``, checking every field."""
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise CheckpointError("not a shoplearn checkpoint")
    version = data.get("version")
    if version != VERSION or isinstance(version, bool):
        raise CheckpointError(
            f"unsupported checkpoint version {version!r} (this program reads version {VERSION})")
    _check_keys(data, _KEYS, "checkpoint")

    settings = _settings(data["settings"])
    params = settings.params
    mask = legal_mask(params)
    days = _int(data["days_trained"], "days_trained")
    if days >= 2**53:
        raise CheckpointError("days_trained is too large")

    q = _table(data["q"], mask)
    if data["q_sha256"] != q_sha256(q):
        raise CheckpointError("the table does not match its q_sha256: the file was changed")

    visits = _visits(data["visits"], mask)
    if int(visits.sum()) != days:
        raise CheckpointError(f"visit counts add up to {int(visits.sum())}, not to days_trained"
                              f" = {days}")

    env_state = data["env"]
    if not isinstance(env_state, dict):
        raise CheckpointError("env must be an object")
    _check_keys(env_state, {"stock", "day", "rng"}, "env")
    _int(env_state["stock"], "env.stock")
    if _int(env_state["day"], "env.day") != days % params.horizon:
        raise CheckpointError(f"env.day must be days_trained % {params.horizon}")
    _pcg64_state(env_state["rng"], "env.rng")
    env = InventoryEnv(params)
    try:
        env.set_state(env_state)
    except ValueError as exc:
        raise CheckpointError(f"bad shop state: {exc}") from None

    agent_rng = np.random.Generator(np.random.PCG64())
    agent_rng.bit_generator.state = _pcg64_state(data["agent_rng"], "agent_rng")
    return TrainingState(settings, days, q, visits, env, agent_rng)


def _check_keys(obj: dict, expected: set[str], where: str) -> None:
    missing, extra = expected - obj.keys(), obj.keys() - expected
    if missing:
        raise CheckpointError(f"{where} lacks {', '.join(sorted(missing))}")
    if extra:
        raise CheckpointError(f"{where} has unknown fields {', '.join(sorted(extra))}")


def _int(value: Any, name: str, low: int = 0, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (
            high is not None and value >= high):
        raise CheckpointError(f"{name} must be an integer in range, got {value!r}")
    return value


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CheckpointError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise CheckpointError(f"{name} must be finite")
    return float(value)


def _settings(obj: Any) -> Settings:
    if not isinstance(obj, dict):
        raise CheckpointError("settings must be an object")
    _check_keys(obj, _SETTING_KEYS, "settings")
    half_life = (math.inf if obj["half_life"] == "inf"
                 else _number(obj["half_life"], "settings.half_life"))
    try:
        return Settings(fee=_int(obj["fee"], "settings.fee"),
                        seed=_int(obj["seed"], "settings.seed"),
                        alpha=_number(obj["alpha"], "settings.alpha"),
                        half_life=half_life,
                        epsilon=_number(obj["epsilon"], "settings.epsilon"),
                        gamma=_number(obj["gamma"], "settings.gamma"))
    except ValueError as exc:
        raise CheckpointError(f"bad settings: {exc}") from None


def _rows(obj: Any, shape: tuple[int, int], name: str) -> list[list[Any]]:
    if (not isinstance(obj, list) or len(obj) != shape[0]
            or any(not isinstance(row, list) or len(row) != shape[1] for row in obj)):
        raise CheckpointError(f"{name} must be a table of {shape[0]} x {shape[1]} values")
    return obj


def _table(obj: Any, mask: np.ndarray) -> np.ndarray:
    rows = _rows(obj, mask.shape, "q")
    q = np.full(mask.shape, -np.inf)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            if not mask[i, j]:
                if value is not None:
                    raise CheckpointError(f"q[{i}][{j}] is an order that does not fit: "
                                          "it must be null")
            else:
                q[i, j] = _number(value, f"q[{i}][{j}]")
    return q


def _visits(obj: Any, mask: np.ndarray) -> np.ndarray:
    rows = _rows(obj, mask.shape, "visits")
    visits = np.zeros(mask.shape)  # float64, as in run_q_learning
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            visits[i, j] = _int(value, f"visits[{i}][{j}]", high=2**53)
            if value and not mask[i, j]:
                raise CheckpointError(f"visits[{i}][{j}] counts an order that does not fit")
    return visits


def _pcg64_state(obj: Any, name: str) -> dict[str, Any]:
    """Check a numpy PCG64 state as ``bit_generator.state`` gives it."""
    if not isinstance(obj, dict) or obj.get("bit_generator") != "PCG64":
        raise CheckpointError(f"{name} must be a PCG64 generator state")
    _check_keys(obj, {"bit_generator", "state", "has_uint32", "uinteger"}, name)
    inner = obj["state"]
    if not isinstance(inner, dict):
        raise CheckpointError(f"{name}.state must be an object")
    _check_keys(inner, {"state", "inc"}, f"{name}.state")
    _int(inner["state"], f"{name}.state.state", high=2**128)
    if _int(inner["inc"], f"{name}.state.inc", high=2**128) % 2 == 0:
        raise CheckpointError(f"{name}.state.inc must be odd")
    _int(obj["has_uint32"], f"{name}.has_uint32", high=2)
    _int(obj["uinteger"], f"{name}.uinteger", high=2**32)
    return obj
