"""Every user error ends with exit code != 0, a short message on stderr, no traceback, and no
written --out. An existing --out file is left exactly as it was."""

import copy
import json

import pytest

from conftest import run_cli
from shoplearn import checkpoint
from shoplearn.cli import main
from shoplearn.training import Settings, start_training, train_days

GOOD_TRAIN = ["train", "--fee", "100", "--days", "5", "--seed", "0"]


def run_main(argv, capsys):
    """Run the CLI in this process; return (exit code, stdout, stderr)."""
    try:
        code = main([str(a) for a in argv])
    except SystemExit as exc:  # argparse leaves this way on bad arguments
        code = exc.code
    out, err = capsys.readouterr()
    return code, out, err


def assert_clean_failure(code, out, err):
    assert code not in (0, None)
    assert out == ""
    assert "error:" in err and "Traceback" not in err
    assert len(err.strip().splitlines()) <= 5  # short: at most a usage line and the message


@pytest.fixture(scope="module")
def good_data(tmp_path_factory):
    """The parsed JSON of a valid checkpoint (130 days: mid-episode, day 30)."""
    run = start_training(Settings(100, 0))
    train_days(run, 130)
    path = tmp_path_factory.mktemp("good") / "ckpt.json"
    checkpoint.save(run, path)
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- bad arguments

BAD_ARGUMENTS = [
    pytest.param([], id="no-command"),
    pytest.param(["fly"], id="unknown-command"),
    pytest.param(["train", "--days", "5", "--seed", "0", "--out", "OUT"], id="train-no-fee"),
    pytest.param(["train", "--fee", "1", "--seed", "0", "--out", "OUT"], id="train-no-days"),
    pytest.param(["train", "--fee", "1", "--days", "5", "--out", "OUT"], id="train-no-seed"),
    pytest.param(GOOD_TRAIN, id="train-no-out"),
    pytest.param(["train", "--fee", "-1", "--days", "5", "--seed", "0", "--out", "OUT"],
                 id="fee-negative"),
    pytest.param(["train", "--fee", "1.5", "--days", "5", "--seed", "0", "--out", "OUT"],
                 id="fee-not-integer"),
    pytest.param(["train", "--fee", "abc", "--days", "5", "--seed", "0", "--out", "OUT"],
                 id="fee-text"),
    pytest.param(["train", "--fee", "1", "--days", "5", "--seed", "-1", "--out", "OUT"],
                 id="seed-negative"),
    pytest.param(["train", "--fee", "1", "--days", "0", "--seed", "0", "--out", "OUT"],
                 id="days-zero"),
    pytest.param(["train", "--fee", "1", "--days", "-3", "--seed", "0", "--out", "OUT"],
                 id="days-negative"),
    *[pytest.param([*GOOD_TRAIN, "--out", "OUT", "--alpha", v], id=f"alpha-{v}")
      for v in ("0", "-0.5", "1.0001", "nan", "inf")],
    *[pytest.param([*GOOD_TRAIN, "--out", "OUT", "--half-life", v], id=f"half-life-{v}")
      for v in ("0", "-1", "nan", "-inf")],
    *[pytest.param([*GOOD_TRAIN, "--out", "OUT", "--epsilon", v], id=f"epsilon-{v}")
      for v in ("-0.01", "1.01", "nan", "inf")],
    pytest.param(["evaluate"], id="evaluate-no-file"),
    pytest.param(["compare", "--fee", "1", "--days", "5"], id="compare-no-seeds"),
    pytest.param(["compare", "--fee", "1", "--days", "5", "--n-seeds", "1"], id="n-seeds-1"),
    pytest.param(["compare", "--fee", "1", "--days", "0", "--n-seeds", "2"], id="compare-days-0"),
    pytest.param(["compare", "--fee", "-5", "--days", "5", "--n-seeds", "2"],
                 id="compare-fee-negative"),
]


@pytest.mark.parametrize("argv", BAD_ARGUMENTS)
def test_bad_arguments_fail_cleanly_and_write_nothing(argv, tmp_path, capsys):
    out = tmp_path / "out.json"
    argv = [str(out) if a == "OUT" else a for a in argv]
    assert_clean_failure(*run_main(argv, capsys))
    assert not out.exists()


def test_infinite_half_life_is_accepted(tmp_path, capsys):
    out = tmp_path / "out.json"
    code, _, err = run_main([*GOOD_TRAIN, "--out", out, "--half-life", "inf"], capsys)
    assert code == 0, err
    assert checkpoint.load(out).settings.half_life == float("inf")


# --------------------------------------------------------------------- broken checkpoints


def mutate(fn):
    def apply(data):
        data = copy.deepcopy(data)
        fn(data)
        return json.dumps(data)
    return apply


def set_path(data, keys, value):
    for key in keys[:-1]:
        data = data[key]
    data[keys[-1]] = value


def nan_in_table(data):
    data = copy.deepcopy(data)
    data["q"][0][0] = "__NAN__"
    return json.dumps(data).replace('"__NAN__"', "NaN")


BROKEN = [
    pytest.param(lambda d: "", id="empty-file"),
    pytest.param(lambda d: json.dumps(d)[: len(json.dumps(d)) // 2], id="truncated-half"),
    pytest.param(lambda d: json.dumps(d)[:-2], id="truncated-end"),
    pytest.param(lambda d: "this is not json", id="garbage"),
    pytest.param(lambda d: "[1, 2, 3]", id="json-array"),
    pytest.param(mutate(lambda d: set_path(d, ["version"], 2)), id="version-2"),
    pytest.param(mutate(lambda d: set_path(d, ["version"], "1")), id="version-as-text"),
    pytest.param(mutate(lambda d: d.pop("version")), id="version-missing"),
    pytest.param(mutate(lambda d: set_path(d, ["format"], "other")), id="wrong-format"),
    pytest.param(mutate(lambda d: d.pop("visits")), id="field-missing"),
    pytest.param(mutate(lambda d: set_path(d, ["extra"], 1)), id="unknown-field"),
    pytest.param(mutate(lambda d: d["q"].pop()), id="q-ten-rows"),
    pytest.param(mutate(lambda d: d["q"][3].append(0.0)), id="q-row-too-long"),
    pytest.param(mutate(lambda d: set_path(d, ["q"], 5)), id="q-not-a-table"),
    pytest.param(nan_in_table, id="q-nan"),
    pytest.param(lambda d: json.dumps(d).replace("null", "-Infinity", 1), id="q-infinity-literal"),
    pytest.param(mutate(lambda d: set_path(d, ["q", 0, 0], 1e999)), id="q-overflow-to-inf"),
    pytest.param(mutate(lambda d: set_path(d, ["q", 10, 1], 0.0)), id="q-value-on-illegal-order"),
    pytest.param(mutate(lambda d: set_path(d, ["q", 0, 0], None)), id="q-null-on-legal-order"),
    pytest.param(mutate(lambda d: set_path(d, ["q", 0, 0], d["q"][0][0] + 1e-9)),
                 id="q-edited-hash-mismatch"),
    pytest.param(mutate(lambda d: set_path(d, ["q_sha256"], "0" * 64)), id="hash-wrong"),
    pytest.param(mutate(lambda d: set_path(d, ["visits", 0, 0], -1)), id="visits-negative"),
    pytest.param(mutate(lambda d: set_path(d, ["visits", 0, 0], d["visits"][0][0] + 1)),
                 id="visits-do-not-add-up"),
    pytest.param(mutate(lambda d: set_path(d, ["visits", 0, 0], 1.5)), id="visits-fraction"),
    pytest.param(mutate(lambda d: set_path(d, ["days_trained"], 131)), id="days-mismatch"),
    pytest.param(mutate(lambda d: set_path(d, ["days_trained"], -1)), id="days-negative"),
    pytest.param(mutate(lambda d: set_path(d, ["env", "day"], 31)), id="env-day-mismatch"),
    pytest.param(mutate(lambda d: set_path(d, ["env", "stock"], 12)), id="env-stock-too-big"),
    pytest.param(mutate(lambda d: set_path(d, ["env", "stock"], None)), id="env-stock-null"),
    pytest.param(mutate(lambda d: set_path(d, ["env", "rng"], None)), id="env-rng-null"),
    pytest.param(mutate(lambda d: set_path(d, ["agent_rng", "bit_generator"], "MT19937")),
                 id="agent-rng-wrong-kind"),
    pytest.param(mutate(lambda d: set_path(d, ["agent_rng", "state", "inc"], 2)),
                 id="agent-rng-even-increment"),
    pytest.param(mutate(lambda d: set_path(d, ["agent_rng", "state", "state"], -5)),
                 id="agent-rng-negative"),
    pytest.param(mutate(lambda d: set_path(d, ["settings", "alpha"], 2.0)), id="settings-alpha"),
    pytest.param(mutate(lambda d: set_path(d, ["settings", "fee"], -100)), id="settings-fee"),
    pytest.param(mutate(lambda d: set_path(d, ["settings", "gamma"], 0.9)), id="settings-gamma"),
    pytest.param(mutate(lambda d: set_path(d, ["settings", "half_life"], "forever")),
                 id="settings-half-life-text"),
    pytest.param(mutate(lambda d: set_path(d, ["settings", "epsilon"], True)),
                 id="settings-epsilon-bool"),
]


@pytest.mark.parametrize("make_text", BROKEN)
def test_broken_checkpoint_is_rejected_by_resume_and_evaluate(make_text, good_data, tmp_path,
                                                              capsys):
    broken = tmp_path / "broken.json"
    broken.write_text(make_text(good_data), encoding="utf-8")
    before = broken.read_bytes()
    out = tmp_path / "out.json"
    assert_clean_failure(*run_main([*GOOD_TRAIN, "--resume", broken, "--out", out], capsys))
    assert not out.exists()
    assert_clean_failure(*run_main(["evaluate", broken], capsys))
    # even when --out is the broken file itself, it is not touched
    assert_clean_failure(*run_main([*GOOD_TRAIN, "--resume", broken, "--out", broken], capsys))
    assert broken.read_bytes() == before


def test_the_good_checkpoint_itself_loads(good_data, tmp_path):
    path = tmp_path / "ok.json"
    path.write_text(json.dumps(good_data), encoding="utf-8")
    assert checkpoint.load(path).days_trained == 130


def test_non_utf8_and_oversized_files_are_rejected(tmp_path, capsys):
    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00garbage")
    assert_clean_failure(*run_main(["evaluate", binary], capsys))
    huge = tmp_path / "huge.json"
    huge.write_bytes(b" " * (checkpoint.MAX_BYTES + 1))
    code, out, err = run_main(["evaluate", huge], capsys)
    assert_clean_failure(code, out, err)
    assert "too large" in err


@pytest.mark.parametrize("name", ["missing.json", "."])
def test_missing_checkpoint_or_a_directory(name, tmp_path, capsys):
    target = tmp_path / name
    out = tmp_path / "out.json"
    assert_clean_failure(*run_main([*GOOD_TRAIN, "--resume", target, "--out", out], capsys))
    assert_clean_failure(*run_main(["evaluate", target], capsys))
    assert not out.exists()


# ------------------------------------------------------------------------- resume settings


@pytest.mark.parametrize("flags", [
    pytest.param(["--fee", "101", "--seed", "0"], id="fee"),
    pytest.param(["--fee", "100", "--seed", "1"], id="seed"),
    pytest.param(["--fee", "100", "--seed", "0", "--alpha", "0.4"], id="alpha"),
    pytest.param(["--fee", "100", "--seed", "0", "--half-life", "inf"], id="half-life"),
    pytest.param(["--fee", "100", "--seed", "0", "--epsilon", "0.3"], id="epsilon"),
])
def test_resume_with_other_settings_fails_and_keeps_files(flags, tmp_path, capsys):
    saved = tmp_path / "saved.json"
    assert run_main([*GOOD_TRAIN, "--out", saved], capsys)[0] == 0
    existing = tmp_path / "existing.json"
    existing.write_text("old content\n", encoding="utf-8")
    saved_before = saved.read_bytes()
    for out in (tmp_path / "new.json", existing, saved):
        code, stdout, err = run_main(["train", "--days", "5", *flags, "--resume", saved,
                                      "--out", out], capsys)
        assert_clean_failure(code, stdout, err)
        assert "do not match" in err
    assert not (tmp_path / "new.json").exists()
    assert existing.read_text(encoding="utf-8") == "old content\n"
    assert saved.read_bytes() == saved_before


def test_out_in_a_missing_folder_fails_cleanly(tmp_path, capsys):
    out = tmp_path / "no-such-folder" / "out.json"
    assert_clean_failure(*run_main([*GOOD_TRAIN, "--out", out], capsys))
    assert not out.parent.exists()


def test_out_that_is_a_directory_fails_and_leaves_no_temporary_file(tmp_path, capsys):
    folder = tmp_path / "folder"
    folder.mkdir()
    assert_clean_failure(*run_main([*GOOD_TRAIN, "--out", folder], capsys))
    assert list(tmp_path.iterdir()) == [folder] and list(folder.iterdir()) == []


# ------------------------------------------------------------ the same, in a real process


@pytest.mark.parametrize("case", ["missing", "truncated", "version", "bad-argument", "mismatch"])
def test_real_process_shows_a_message_not_a_traceback(case, good_data, tmp_path):
    ckpt, out = tmp_path / "ckpt.json", tmp_path / "out.json"
    text = json.dumps(good_data)
    flags = ["--fee", "100", "--seed", "0"]
    if case == "truncated":
        ckpt.write_text(text[: len(text) // 3], encoding="utf-8")
    elif case == "version":
        ckpt.write_text(text.replace('"version": 1', '"version": 99'), encoding="utf-8")
    elif case in ("bad-argument", "mismatch"):
        ckpt.write_text(text, encoding="utf-8")
        flags = ["--fee", "-1" if case == "bad-argument" else "999", "--seed", "0"]
    result = run_cli("train", *flags, "--days", 5, "--resume", ckpt, "--out", out)
    assert result.returncode != 0
    assert result.stdout == ""
    assert "error:" in result.stderr and "Traceback" not in result.stderr
    assert not out.exists()
