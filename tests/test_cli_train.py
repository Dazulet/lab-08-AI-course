"""End to end: train and resume in separate processes give the table of one long run."""

import json

import pytest

from conftest import reference_q, run_cli
from shoplearn import checkpoint
from shoplearn.training import q_sha256


def train(out, fee=100, days=100, seed=0, *extra):
    result = run_cli("train", "--fee", fee, "--days", days, "--seed", seed, "--out", out, *extra)
    assert result.returncode == 0, result.stderr
    return result


def test_train_without_resume_matches_run_q_learning(tmp_path):
    out = tmp_path / "ckpt.json"
    train(out, 100, 1000, 0)
    run = checkpoint.load(out)
    assert run.days_trained == 1000
    assert run.q.tobytes() == reference_q(100, 0, 1000).tobytes()


def test_train_with_non_default_settings_matches_run_q_learning(tmp_path):
    out = tmp_path / "ckpt.json"
    train(out, 30, 333, 5, "--alpha", "0.25", "--half-life", "inf", "--epsilon", "0.1")
    assert checkpoint.load(out).q.tobytes() == reference_q(30, 5, 333, 0.25, float("inf"),
                                                           0.1).tobytes()


@pytest.mark.parametrize("a, b", [(1, 99), (99, 1), (100, 1), (101, 99), (1000, 3000)])
def test_resume_in_a_new_process_equals_one_run(tmp_path, a, b):
    first, resumed, whole = tmp_path / "a.json", tmp_path / "ab.json", tmp_path / "whole.json"
    train(first, 100, a, 0)
    train(resumed, 100, b, 0, "--resume", first)
    train(whole, 100, a + b, 0)
    assert checkpoint.load(resumed).days_trained == a + b
    assert checkpoint.load(resumed).q.tobytes() == checkpoint.load(whole).q.tobytes()
    assert q_sha256(checkpoint.load(whole).q) == q_sha256(reference_q(100, 0, a + b))
    # same state, same settings: the files themselves are identical
    assert resumed.read_bytes() == whole.read_bytes()


def test_resume_can_write_over_its_own_file_and_chain(tmp_path):
    path, whole = tmp_path / "ckpt.json", tmp_path / "whole.json"
    train(path, 0, 70, 2)
    for days in (30, 1, 199):
        train(path, 0, days, 2, "--resume", path)
    train(whole, 0, 300, 2)
    assert path.read_bytes() == whole.read_bytes()


def test_resume_accepts_settings_equal_to_the_saved_ones(tmp_path):
    first, resumed = tmp_path / "a.json", tmp_path / "b.json"
    train(first, 100, 50, 1, "--alpha", "0.4", "--half-life", "inf")
    train(resumed, 100, 50, 1, "--resume", first, "--alpha", "0.4", "--half-life", "inf",
          "--epsilon", "0.2")
    assert checkpoint.load(resumed).settings.half_life == float("inf")


def test_the_same_command_gives_the_same_file(tmp_path):
    train(tmp_path / "1.json", 150, 500, 7)
    train(tmp_path / "2.json", 150, 500, 7)
    assert (tmp_path / "1.json").read_bytes() == (tmp_path / "2.json").read_bytes()


def test_the_file_is_versioned_json(tmp_path):
    out = tmp_path / "ckpt.json"
    train(out, 100, 10, 0)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["format"] == "shoplearn-checkpoint" and data["version"] == 1
