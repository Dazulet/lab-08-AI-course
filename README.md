# shoplearn: a shop learner that remembers

[![tests](https://github.com/Dazulet/lab-08-AI-course/actions/workflows/tests.yml/badge.svg)](https://github.com/Dazulet/lab-08-AI-course/actions/workflows/tests.yml)

Lab 08 of the Reinforcement Learning course (Narxoz University).

`shoplearn` is a command-line program that trains a tabular Q-learner on the one-product shop
from Lab 07. It can stop, save everything it has learned to a checkpoint file, and continue
later in a new process **exactly** where it stopped: training 1000 days and then 3000 more
gives the same Q-table, bit for bit, as training 4000 days in one go. It does not replay the
first 1000 days.

The shop, the scoring rule and the three Lab 07 routes come from `lab08_core.py` (supplied by
the instructor, unchanged). The three learner functions (`bellman_backup`, `epsilon_greedy`,
`q_update`) come from my Lab 07 work and live in `shoplearn/learners.py`.

## Requirements

- Python **3.12**
- git
- No GPU, no API key, no internet after installation.

## Installation (fresh clone)

macOS / Linux:

```bash
git clone https://github.com/Dazulet/lab-08-AI-course.git
cd lab-08-AI-course
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/Dazulet/lab-08-AI-course.git
cd lab-08-AI-course
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` pins every package with `==` (numpy, pytest and pytest's own dependencies).
The package does not need to be installed: run all commands below **from the repository
root**, with the virtual environment active.

## Quick start

Train for 1000 days, continue the same run for 3000 more days, then train 4000 days in one go
to compare:

```bash
python -m shoplearn train --fee 100 --days 1000 --seed 0 --out checkpoint.json
python -m shoplearn train --fee 100 --days 3000 --seed 0 --resume checkpoint.json --out resumed.json
python -m shoplearn train --fee 100 --days 4000 --seed 0 --out full.json
```

Evaluate both results:

```bash
python -m shoplearn evaluate resumed.json
python -m shoplearn evaluate full.json
```

Both commands print the same line (this output was printed by the program):

```json
{"days_trained": 4000, "fee": 100, "seed": 0, "score": 6794.777384960859, "optimum": 7123.273024627363, "regret": 328.49563966650385, "policy": [5, 5, 1, 0, 0, 0, 1, 1, 0, 0, 0], "q_sha256": "be49cc97020f9149a122f1d349404202d829433dee3d660544c4912dfe082bf5"}
```

The `q_sha256` values are equal, so the resumed table and the one-run table are the same bytes.
In fact `resumed.json` and `full.json` are identical files.

Compare the three Lab 07 routes:

```bash
python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

Output (formatted here for reading; the program prints one line):

```json
{"fee": 200, "days": 3000, "n_seeds": 3, "optimum": 6065.478214693592,
 "routes": [
  {"route": "order-up-to sweep", "runs": 3, "score_mean": 5082.209944751382, "score_sd": 0.0,
   "score_min": 5082.209944751382, "score_max": 5082.209944751382,
   "regret_mean": 983.2682699422103, "env_steps": 33000, "backups": 0,
   "seconds_per_run": 0.6277174000279047},
  {"route": "value iteration", "runs": 1, "score_mean": 6065.478214693592, "score_sd": 0.0,
   "score_min": 6065.478214693592, "score_max": 6065.478214693592, "regret_mean": 0.0,
   "env_steps": 0, "backups": 24882, "seconds_per_run": 0.015543699963018298},
  {"route": "Q-learning", "runs": 3, "score_mean": 5499.298074367701,
   "score_sd": 222.80583972877596, "score_min": 5317.837876702041,
   "score_max": 5747.97306775113, "regret_mean": 566.1801403258914, "env_steps": 3000,
   "backups": 3000, "seconds_per_run": 0.12101306667318568}]}
```

`seconds_per_run` is wall-clock time, so it changes from run to run; all other numbers are the
same every time.

## Commands

### `train`

```
python -m shoplearn train --fee F --days N --seed S --out FILE [--resume FILE]
                          [--alpha A] [--half-life H] [--epsilon E]
```

| argument | meaning | allowed | default |
|---|---|---|---|
| `--fee` | delivery fee in tenge (`order_fixed_cost`) | integer ≥ 0 | required |
| `--days` | days to train **in this run** | integer ≥ 1 | required |
| `--seed` | seed of the run | integer ≥ 0 | required |
| `--out` | checkpoint file to write (may be the same file as `--resume`) | path | required |
| `--resume` | checkpoint to continue from | path | none |
| `--alpha` | first step size | (0, 1] | 0.5 |
| `--half-life` | step-size half-life in visits | > 0, `inf` allowed | 50 |
| `--epsilon` | exploration rate | [0, 1] | 0.2 |

The discount factor is always γ = 0.95.

- Without `--resume` the program starts a new run. The Q-table is exactly the table that the
  loop of `run_q_learning` in `lab08_core.py` produces for the same fee, seed, days and settings.
- With `--resume` it loads the checkpoint and plays `--days` **more** days. `--fee` and `--seed`
  must be given and must match the checkpoint. `--alpha`, `--half-life` and `--epsilon` are
  optional; the saved values are used, and if you give them they must match.

On success `train` prints one short line, for example
`trained 3000 days (4000 in total), wrote resumed.json`.

### `evaluate`

```
python -m shoplearn evaluate FILE
```

Prints exactly one JSON object on standard output and nothing else:

| key | value |
|---|---|
| `days_trained` | total days over all sessions |
| `fee`, `seed` | the settings saved in the checkpoint |
| `score` | `score_policy` of the greedy policy of the table (ties go to the smaller order) |
| `optimum` | score of value iteration run with our `bellman_backup` |
| `regret` | `optimum - score` |
| `policy` | 11 integers: the order for stock 0, 1, …, 10 |
| `q_sha256` | `hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()` |

### `compare`

```
python -m shoplearn compare --fee F --days N --n-seeds K
```

Runs `compare_strategies` from `lab08_core.py` with our three functions: Q-learning gets N
days, the seeds are 0 … K−1 (K ≥ 2), the sweep keeps its default. Prints one JSON object with
`fee`, `days`, `n_seeds`, `optimum` and `routes`; `routes` is `Comparison.rows()` unchanged
(routes `order-up-to sweep`, `value iteration`, `Q-learning`).

## The checkpoint file

A checkpoint is a small, versioned JSON file (`"format": "shoplearn-checkpoint"`,
`"version": 1`). It holds the settings, the number of days trained, the Q-table, the visit
counts, the shop state (stock, day of the episode, demand generator) and the state of the
exploration generator, plus the SHA-256 of the table. Orders that do not fit on the shelf have
`-inf` in the table; JSON has no infinity, so the file stores `null` there. `DESIGN.md` explains
every field.

Checkpoints are written **atomically**: the program writes a temporary file in the same folder
and then replaces `--out` in one step, so a crash never leaves half a file. Checkpoint files are
not committed (`.gitignore` ignores `*.json` in the repository root).

## When something is wrong

| problem | exit code | example message on standard error |
|---|---|---|
| missing or invalid argument | 2 | `python -m shoplearn train: error: argument --days: must be an integer >= 1, got 0` |
| missing checkpoint | 1 | `shoplearn: error: checkpoint not found: nope.json` |
| damaged or truncated checkpoint | 1 | `shoplearn: error: ckpt.json: damaged or truncated checkpoint (not valid JSON: ...)` |
| other format version | 1 | `shoplearn: error: ckpt.json: unsupported checkpoint version 2 (this program reads version 1)` |
| edited table | 1 | `shoplearn: error: ckpt.json: the table does not match its q_sha256: the file was changed` |
| resume with other settings | 1 | `shoplearn: error: resume settings do not match the checkpoint: --fee 200 but the checkpoint has 100` |
| `--out` cannot be written | 1 | the operating system's reason and the path |

In every error case the program prints no Python traceback, writes nothing to standard output,
does not create `--out`, and leaves an existing `--out` file unchanged.

## Tests

```bash
python -m pytest
```

There are 154 tests. They take about 50 seconds on a Windows laptop (most of the time is
starting new Python processes for the end-to-end tests). They check:

- the instructor's `check_bellman_backup` and `check_q_learning` on our functions;
- that a run's Q-table equals the table of `lab08_core.run_q_learning`, bit for bit;
- that training split into pieces (1+99, 99+1, 100+1, 101+99, 1000+3000 days and more), with
  each piece in a **separate process**, gives the same table, the same `q_sha256` and even the
  same checkpoint file as one run;
- that the restored generators produce the same random numbers as the originals;
- every number of `evaluate` and `compare` against `lab08_core` directly;
- every error case above: exit code, message, no traceback, no `--out` file, old file kept;
- that the same command gives the same file twice.

GitHub Actions (`.github/workflows/tests.yml`) runs the same tests with Python 3.12 on every
push. The badge at the top shows the result of the last run.

## Project structure

```
.
├── lab08_core.py              the shop, the three routes and the checks (supplied, unchanged)
├── shoplearn/
│   ├── __init__.py
│   ├── __main__.py            entry point for python -m shoplearn
│   ├── cli.py                 argparse commands and error handling
│   ├── learners.py            bellman_backup, epsilon_greedy, q_update from Lab 07
│   ├── training.py            the run_q_learning loop, split into start / train days; evaluate
│   └── checkpoint.py          JSON checkpoint: save (atomic) and load (checked)
├── tests/
│   ├── conftest.py            reference oracle (run_q_learning) and CLI runner
│   ├── test_learners.py
│   ├── test_training.py
│   ├── test_checkpoint.py
│   ├── test_cli_train.py
│   ├── test_cli_evaluate_compare.py
│   └── test_failures.py
├── .github/workflows/tests.yml
├── requirements.txt           pinned dependencies
├── pytest.ini
├── README.md
└── DESIGN.md                  design notes and AI-use declaration
```

## Limitations

- Run the commands from the repository root: the package is not installed, and
  `python -m shoplearn` finds `shoplearn/` and `lab08_core.py` in the current folder.
- Bit-for-bit resume is promised for the pinned numpy version. Another numpy version could
  produce a different random stream.
- Two processes that write the same `--out` file at the same time are not detected: the last
  one wins (see `DESIGN.md`, section 3).
- The shop itself is fixed (capacity 10, 100-day episodes, the demand of Lab 07); only the fee
  can be changed.
