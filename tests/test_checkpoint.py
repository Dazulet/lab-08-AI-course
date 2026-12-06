"""A checkpoint holds the whole training state and gives it back exactly."""

import json
import math

import numpy as np
import pytest

from shoplearn import checkpoint
from shoplearn.training import Settings, q_sha256, start_training, train_days


def trained(days: int, **kwargs):
    run = start_training(Settings(100, 0, **kwargs))
    train_days(run, days)
    return run


@pytest.mark.parametrize("days", [1, 99, 100, 101, 250])
def test_round_trip_restores_every_part_of_the_state(tmp_path, days):
    run = trained(days)
    path = tmp_path / "ckpt.json"
    checkpoint.save(run, path)
    back = checkpoint.load(path)
    assert back.settings == run.settings
    assert back.days_trained == run.days_trained
    assert back.q.dtype == np.float64 and back.q.tobytes() == run.q.tobytes()
    assert back.visits.dtype == np.float64 and back.visits.tobytes() == run.visits.tobytes()
    assert back.env.get_state() == run.env.get_state()
    assert back.agent_rng.bit_generator.state == run.agent_rng.bit_generator.state


def test_restored_generators_draw_the_same_numbers(tmp_path):
    run = trained(150)
    path = tmp_path / "ckpt.json"
    checkpoint.save(run, path)
    back = checkpoint.load(path)
    assert np.array_equal(back.agent_rng.random(1000), run.agent_rng.random(1000))
    assert np.array_equal(back.env._rng.random(1000), run.env._rng.random(1000))


def test_continuing_after_a_load_equals_never_stopping(tmp_path):
    path = tmp_path / "ckpt.json"
    first = trained(130)
    checkpoint.save(first, path)
    resumed = checkpoint.load(path)
    train_days(resumed, 170)
    assert q_sha256(resumed.q) == q_sha256(trained(300).q)


def test_minus_inf_is_stored_as_null_and_infinite_half_life_survives(tmp_path):
    run = trained(50, half_life=math.inf)
    path = tmp_path / "ckpt.json"
    checkpoint.save(run, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["q"][10][1] is None and data["q"][0][10] is not None
    assert data["settings"]["half_life"] == "inf"
    assert data["version"] == checkpoint.VERSION
    assert checkpoint.load(path).settings.half_life == math.inf


def test_same_run_gives_the_same_file_bytes(tmp_path):
    checkpoint.save(trained(321), tmp_path / "a.json")
    checkpoint.save(trained(321), tmp_path / "b.json")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_save_replaces_the_file_atomically_and_leaves_no_temporary_files(tmp_path):
    path = tmp_path / "ckpt.json"
    checkpoint.save(trained(10), path)
    checkpoint.save(trained(20), path)
    assert checkpoint.load(path).days_trained == 20
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt.json"]


def test_a_failed_write_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "ckpt.json"
    checkpoint.save(trained(10), path)
    before = path.read_bytes()

    def broken_replace(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(checkpoint.os, "replace", broken_replace)
    with pytest.raises(OSError):
        checkpoint.save(trained(20), path)
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt.json"]
