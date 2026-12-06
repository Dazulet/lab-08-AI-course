"""The command line: ``python -m shoplearn train | evaluate | compare``.

Errors the user can cause (bad arguments, a bad or missing checkpoint, settings that do not
match, a file that cannot be written) end with a short message on standard error and a
non-zero exit code, never with a traceback, and never with a written ``--out``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence

from lab08_core import ShopParams, compare_strategies
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA,
                                Settings, evaluate, start_training, train_days)

PROG = "python -m shoplearn"


class UsageError(Exception):
    """A request that cannot be carried out as given (e.g. a resume with other settings)."""


# ---------------------------------------------------------------------------------------------
# Argument types: each turns text into a value or explains what is allowed.
# ---------------------------------------------------------------------------------------------


def _integer(low: int, what: str) -> Callable[[str], int]:
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be {what}, got {value}")
        return value
    return parse


def _real(ok: Callable[[float], bool], what: str) -> Callable[[str], float]:
    def parse(text: str) -> float:
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
        if math.isnan(value) or not ok(value):
            raise argparse.ArgumentTypeError(f"must be {what}, got {text}")
        return value
    return parse


non_negative_int = _integer(0, "an integer >= 0")
positive_int = _integer(1, "an integer >= 1")
at_least_two = _integer(2, "an integer >= 2")
alpha_value = _real(lambda x: 0.0 < x <= 1.0, "in (0, 1]")
half_life_value = _real(lambda x: x > 0.0, "> 0 (inf is allowed)")
epsilon_value = _real(lambda x: 0.0 <= x <= 1.0, "in [0, 1]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Q-learning for the Lab 08 shop, with checkpoints.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    train = commands.add_parser(
        "train", help="train for some days, optionally continuing a checkpoint",
        description="Train for --days more days and write the state to --out.")
    train.add_argument("--fee", type=non_negative_int, required=True,
                       help="delivery fee in tenge (order_fixed_cost), integer >= 0")
    train.add_argument("--days", type=positive_int, required=True,
                       help="days to train in this run, integer >= 1")
    train.add_argument("--seed", type=non_negative_int, required=True,
                       help="seed of the run, integer >= 0")
    train.add_argument("--out", required=True, metavar="FILE",
                       help="checkpoint file to write (may be the --resume file)")
    train.add_argument("--resume", metavar="FILE",
                       help="checkpoint to continue from; --fee and --seed must match it")
    train.add_argument("--alpha", type=alpha_value, metavar="A",
                       help=f"first step size in (0, 1], default {DEFAULT_ALPHA}")
    train.add_argument("--half-life", type=half_life_value, metavar="H",
                       help=f"step-size half-life in visits, > 0 or inf, default "
                            f"{DEFAULT_HALF_LIFE:g}")
    train.add_argument("--epsilon", type=epsilon_value, metavar="E",
                       help=f"exploration rate in [0, 1], default {DEFAULT_EPSILON}")
    train.set_defaults(handler=cmd_train)

    evaluate_cmd = commands.add_parser(
        "evaluate", help="print one JSON object describing a checkpoint",
        description="Score the greedy policy of a checkpoint against the optimum.")
    evaluate_cmd.add_argument("file", metavar="FILE", help="checkpoint written by train")
    evaluate_cmd.set_defaults(handler=cmd_evaluate)

    compare = commands.add_parser(
        "compare", help="run the three Lab 07 routes and print one JSON object",
        description="Order-up-to sweep, value iteration and Q-learning on one shop, "
                    "with seeds 0 .. K-1 (compare_strategies of lab08_core).")
    compare.add_argument("--fee", type=non_negative_int, required=True,
                         help="delivery fee in tenge, integer >= 0")
    compare.add_argument("--days", type=positive_int, required=True,
                         help="days of Q-learning per seed, integer >= 1")
    compare.add_argument("--n-seeds", type=at_least_two, required=True, metavar="K",
                         help="number of seeds (0 .. K-1), integer >= 2")
    compare.set_defaults(handler=cmd_compare)
    return parser


# ---------------------------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------------------------


def cmd_train(args: argparse.Namespace) -> int:
    given = {"alpha": args.alpha, "half_life": args.half_life, "epsilon": args.epsilon}
    if args.resume is None:
        defaults = {"alpha": DEFAULT_ALPHA, "half_life": DEFAULT_HALF_LIFE,
                    "epsilon": DEFAULT_EPSILON}
        chosen = {k: defaults[k] if v is None else v for k, v in given.items()}
        run = start_training(Settings(fee=args.fee, seed=args.seed, **chosen))
    else:
        run = checkpoint.load(args.resume)
        _check_resume_settings(run.settings, {"fee": args.fee, "seed": args.seed, **given})
    train_days(run, args.days)
    checkpoint.save(run, args.out)
    print(f"trained {args.days} days ({run.days_trained} in total), wrote {args.out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    report = evaluate(checkpoint.load(args.file))
    print(json.dumps(report, allow_nan=False))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    params = ShopParams(order_fixed_cost=args.fee)
    result = compare_strategies(params, GAMMA, backup=bellman_backup,
                                choose_action=epsilon_greedy, update=q_update,
                                q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    report = {"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
              "optimum": result.optimum, "routes": result.rows()}
    print(json.dumps(report, allow_nan=False))
    return 0


def _check_resume_settings(saved: Settings, given: dict[str, float | int | None]) -> None:
    """Every setting given on the command line must equal the saved one."""
    problems = []
    for name, value in given.items():
        if value is not None and value != getattr(saved, name):
            flag = "--" + name.replace("_", "-")
            problems.append(f"{flag} {value:g} but the checkpoint has {getattr(saved, name):g}")
    if problems:
        raise UsageError("resume settings do not match the checkpoint: " + "; ".join(problems))


# ---------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------


def _fail(message: str, code: int = 1) -> int:
    print(f"{PROG.split()[-1]}: error: {message}", file=sys.stderr)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return the exit code (argparse exits with 2 on bad arguments)."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (checkpoint.CheckpointError, UsageError, ValueError) as exc:
        return _fail(str(exc))
    except OSError as exc:
        where = f" ({exc.filename})" if exc.filename else ""
        return _fail(f"{exc.strerror or exc}{where}")
    except KeyboardInterrupt:
        return _fail("interrupted", 130)
    except Exception as exc:  # last line of defence: a message, not a traceback
        return _fail(f"unexpected {type(exc).__name__}: {exc}")
