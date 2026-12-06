# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| Format name and version (`"shoplearn-checkpoint"`, `1`) | Saved | The loader refuses files of another program or another version instead of guessing. |
| Fee and seed | Saved | They define the shop and the run. `evaluate` reports them, and `--resume` checks that the command line gives the same values. |
| α, half-life, ε, γ | Saved | The step size and the exploration must stay the same in every session, otherwise the table is not the one of a single run. A resume with other values is refused. |
| Q-table (11 × 11, float64) | Saved | This is what was learned. It cannot be rebuilt without playing all the days again. JSON numbers written by Python read back as the same float64, so the table comes back bit for bit. `-inf` (orders that do not fit) is stored as `null`. |
| Visit count of every (stock, order) pair | Saved | The step size of the next update is `α / (1 + visits / half_life)`. Without the counts the next step size would be wrong. |
| Days trained in total | Saved | `evaluate` reports it. The loader also checks it: the visit counts must add up to it, and the day of the episode must be `days % 100`. |
| Shop state: stock, day of the 100-day episode | Saved (`InventoryEnv.get_state`) | The next decision starts from this stock, and the episode must be cut after the right day, also when we stop in the middle of an episode. |
| Demand generator state | Saved (inside the shop state) | After day 100 the shop is reset with `seed=None`, which keeps the same demand stream. The next demand must be the one the single run would draw. |
| Exploration generator state (ε-greedy) | Saved | The next random choice must be the one the single run would make. |
| SHA-256 of the table | Saved, and recomputed on load | If the two differ, the file was changed by hand or damaged, and it is refused. |
| Current stock as the learner's state | Recomputed | It is the shop's stock (after a reset it is the start stock), so saving it again could only make the two disagree. |
| Legal-order mask | Recomputed | It follows from the shop's capacity (`legal_mask`). |
| The two child seeds of `SeedSequence(seed).spawn(2)` | Not needed after the start | They only create the two generators on day 0. Later the generator states replace them. |
| Greedy policy, score, optimum, regret | Recomputed by `evaluate` | They depend only on the table and the fee. Value iteration is fast (`compare` printed `seconds_per_run` 0.0155 for it), so there is no reason to store numbers that could get out of date. |

**Why not save only the fee, the seed and the number of days, and replay?** The program is
deterministic, so a replay would give the same table, but:

- **Cost.** A replay repeats all earlier days. Resuming B days after A days would cost A + B
  days of work every time, so the work grows with the whole history, not with the new days.
  The program would not remember anything; it would only know how to start again. The lab also
  says that resuming must not replay the earlier days.
- **Fragility.** A replay gives the right table only if every part of the past is still the
  same: the learner functions, `lab08_core.py`, and numpy's random streams (for example the
  algorithm behind `rng.choice`). If any of them changes between two sessions, the replay
  silently produces a different table from the one that was really learned, and nothing would
  notice. A saved table and saved generator states do not depend on how they were produced.
- **Settings.** A replay would also need every setting of every earlier session. The
  checkpoint stores them and checks them on resume.

## 2. Tools and storage

- **Checkpoint format: JSON (standard library `json`), versioned.** Alternatives: `pickle` and
  numpy `.npz`. Loading a pickle can run any code, and it is tied to the class layout of the
  program, so a damaged or foreign file is dangerous. `.npz` stores the arrays exactly, but the
  settings and the two generator states (dicts with 128-bit integers) do not fit in it well,
  and it is not readable by a person. JSON is safe to load, readable, and exact for our
  numbers: Python writes the shortest text that reads back as the same float, and
  `InventoryEnv.get_state()` already returns JSON-ready values. The only gap is `-inf`, which I
  store as `null`. NaN and infinity are rejected when reading (`parse_constant`), every field is
  checked, and a version number allows a future format change. Writing is atomic (temporary
  file + `os.replace`), and the text is read back by the same loader before it may replace
  `--out`.
- **Command line library: `argparse` (standard library).** Alternative: `click` or `typer`.
  They make the code a little shorter, but they add a dependency. `argparse` already gives
  subcommands, required arguments, type functions for the allowed ranges, a usage message and
  exit code 2 on bad arguments, which is what the contract needs.
- **Test tool: `pytest`.** Alternative: `unittest` from the standard library. `pytest` makes
  tables of cases easy (`parametrize` covers 38 kinds of damaged checkpoint with one test
  function), and its `tmp_path` and `capsys` fixtures give clean folders and captured output.
  End-to-end tests start the real program with `subprocess`, so resume really happens in a new
  process.
- **Dependency pinning: `pip` with `requirements.txt` and exact `==` versions.** Alternative:
  `uv` with `uv.lock`. `uv` locks more strictly, but it is an extra tool that the person who runs
  the project must install first. `pip` comes with Python, and we have only two direct
  dependencies (numpy 2.5.5, pytest 9.2.0). I pinned pytest's own dependencies too, so a fresh
  environment gets exactly the same set; `colorama` has a marker because pytest needs it only
  on Windows. All versions install on Python 3.12 (checked in a fresh virtual environment and
  in CI).
- **CI: GitHub Actions.** Alternative: running the tests only by hand, or a local pre-commit
  hook. The code is on GitHub, Actions is free for public repositories, and it runs on every
  push without anyone remembering to do it. The workflow installs Python 3.12 and the pinned
  requirements, runs `pip check` and then `python -m pytest`; a failing test makes the run red.

## 3. Failure behaviour

For every failure below the program exits with a non-zero code (2 for argument errors, which
argparse handles; 1 for the rest), prints a short `error:` line on standard error, prints no
traceback and nothing on standard output, and does not create or change `--out`. Tests are in
`tests/`; names in brackets are `parametrize` ids.

| Failure | What the program does | Which test covers it |
|---|---|---|
| Missing command or required argument | argparse usage + error, exit 2 | `test_failures.py::test_bad_arguments_fail_cleanly_and_write_nothing` [no-command, train-no-fee, train-no-days, train-no-seed, train-no-out, evaluate-no-file, compare-no-seeds] |
| Negative fee or seed, non-integer fee | exit 2, says what is allowed | same test [fee-negative, fee-not-integer, fee-text, seed-negative, compare-fee-negative] |
| `--days` < 1, `--n-seeds` < 2 | exit 2 | same test [days-zero, days-negative, compare-days-0, n-seeds-1] |
| α outside (0, 1], ε outside [0, 1], half-life ≤ 0, NaN, infinite α/ε, `-inf` half-life | exit 2 | same test [alpha-…, epsilon-…, half-life-…]; `inf` half-life is accepted: `test_infinite_half_life_is_accepted` |
| Checkpoint file missing, or a directory | exit 1, "checkpoint not found" (or "cannot read" / "is a directory") | `test_failures.py::test_missing_checkpoint_or_a_directory`; in a real process: `test_real_process_shows_a_message_not_a_traceback[missing]` |
| Empty, truncated or non-JSON checkpoint | exit 1, "damaged or truncated checkpoint" | `test_broken_checkpoint_is_rejected_by_resume_and_evaluate` [empty-file, truncated-half, truncated-end, garbage, json-array]; `test_real_process_…[truncated]` |
| Not UTF-8, or too large to be a checkpoint | exit 1 | `test_non_utf8_and_oversized_files_are_rejected` |
| Unknown format or version | exit 1, "unsupported checkpoint version" | `test_broken_checkpoint_…` [version-2, version-as-text, version-missing, wrong-format]; `test_real_process_…[version]` |
| Missing or unknown fields | exit 1 | `test_broken_checkpoint_…` [field-missing, unknown-field] |
| Q-table of the wrong shape, NaN or infinity in it, a value where an order does not fit, `null` where it fits | exit 1 | `test_broken_checkpoint_…` [q-ten-rows, q-row-too-long, q-not-a-table, q-nan, q-infinity-literal, q-overflow-to-inf, q-value-on-illegal-order, q-null-on-legal-order] |
| Table edited by hand | exit 1, "does not match its q_sha256" | `test_broken_checkpoint_…` [q-edited-hash-mismatch, hash-wrong] |
| Visit counts, days or episode day that do not agree | exit 1 | `test_broken_checkpoint_…` [visits-negative, visits-do-not-add-up, visits-fraction, days-mismatch, days-negative, env-day-mismatch] |
| Bad shop or generator state | exit 1 | `test_broken_checkpoint_…` [env-stock-too-big, env-stock-null, env-rng-null, agent-rng-wrong-kind, agent-rng-even-increment, agent-rng-negative] |
| Settings in the file out of range | exit 1 | `test_broken_checkpoint_…` [settings-alpha, settings-fee, settings-gamma, settings-half-life-text, settings-epsilon-bool] |
| Resume with another fee, seed, α, half-life or ε | exit 1, lists each mismatch | `test_resume_with_other_settings_fails_and_keeps_files`; `test_real_process_…[mismatch]` |
| Existing `--out` (also the `--resume` file itself) on a failed run | left byte for byte unchanged | `test_resume_with_other_settings_fails_and_keeps_files`, `test_broken_checkpoint_…` (writes to the broken file itself) |
| `--out` cannot be written (missing folder, a directory) | exit 1, OS reason; no temporary file left | `test_out_in_a_missing_folder_fails_cleanly`, `test_out_that_is_a_directory_fails_and_leaves_no_temporary_file` |
| Write interrupted (e.g. disk full during the replace) | old file kept, temporary file removed | `test_checkpoint.py::test_a_failed_write_keeps_the_old_file` |

**A failure the program does not handle:** two processes that train into the same `--out`
file at the same time (or resume the same checkpoint twice in parallel). Both succeed, and the
file holds the result of whichever finished last; the other session's days are lost without a
warning. Handling it would take a lock: create a lock file next to `--out` with exclusive
creation (`open(..., "x")`) before loading, refuse to run if it exists, and remove it after the
atomic replace. A simpler partial check would be to re-read `--out` just before replacing it
and refuse if its `days_trained` changed since the start.

## 4. AI-use declaration

- **ChatGPT** was used to plan the work: to turn the assignment into a detailed task
  description (requirements, test list, order of commits).
- **Claude Code** (Anthropic, model Claude Opus 5.5) was used as a coding agent. Working from
  that task description, it wrote the package `shoplearn/` (except the three learner functions),
  all tests in `tests/`, the GitHub Actions workflow, `requirements.txt`, `pytest.ini`,
  `README.md` and this `DESIGN.md`. It also ran the experiments and tests, checked the program in
  a fresh clone with a new Python 3.12 environment, made the commits and pushed them.
- `shoplearn/learners.py`: the three functions `bellman_backup`, `epsilon_greedy` and
  `q_update` are copied unchanged from my Lab 07 notebook (`lab07_three_routes.ipynb`).
- `lab08_core.py` is the instructor's file and was not changed.
- Every number quoted in `README.md` and in this file was printed by this program (the
  `evaluate` and `compare` commands of the Quick start, and `compare`'s `seconds_per_run`).
