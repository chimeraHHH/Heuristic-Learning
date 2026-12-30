"""Repair a program that fails under one changed condition, and time every step until it is verified.

Two things run at the same time. A large language model rewrites the program: it gets the old program,
camera recordings from before and after the change, and a description of the hand, but not what changed.
Each version it sends is scored on development drops, and it gets the measurements back. Meanwhile the
CPU tunes the numbers of the best program so far, starting with the old one. When a program reaches the
target or the time is up, the best one runs once on the 128 test drops.

    python repair.py look_-45deg --out results/repair/look_-45deg
    python repair.py friction_0.3_0.1 --numbers-only --out results/repair/friction_0.3_0.1_numbers_only

The second form only tunes the numbers of the old program. The first one calls the model through the
command line tool `claude` (Claude Code), which has to be logged in. The model gets no tools.
"""

import argparse
import ast
import json
import re
import signal
import subprocess
import tempfile
import time
import traceback
import uuid
from multiprocessing import Pool
from pathlib import Path
from runpy import run_path
from typing import NamedTuple

import cma
import numpy as np

import briefing
from pen_sim import MIN_TURNS, Result, replay
from stress import CONDITIONS, FIRST_SEED, run_drop, summary

POLICIES = Path(__file__).with_name("policies")
OLD, ADJUSTABLE = POLICIES / "readable.py", POLICIES / "adjustable.py"
SCORE_SEED, SCORE_DROPS = 20_000, 48
TARGET = 0.75  # stop when this share of the development drops passes, first of 48, then of 96
SCORE_EVERY = 45  # seconds of tuning between two scores
TUNE_SEED, TUNE_DROPS, TUNE_SECONDS = 30_000, 4, 30
FIRST_STEP = 0.07  # of the tuner, as a share of each range
DROP_LIMIT = 20  # seconds of computing per drop, a normal one needs less than 2
HEADER = '''"""Written by a large language model through repair.py, for {condition}."""

from original_loop import LOOP

'''


class BrokenProgram(Exception):
    """A program that cannot be used. The model gets to read why."""


class Candidate(NamedTuple):
    """A program with its result on the development drops."""

    name: str
    path: Path
    numbers: dict  # replace entries of P in the file
    passed: int
    of: int
    uptime: float  # mean seconds the pen stayed up, less if it turned too slowly to pass

    def works(self):
        return self.passed >= TARGET * self.of

    def rank(self):
        return self.works(), self.uptime


class Repair:
    """All programs so far, the best of them, and the tuners that improve their numbers."""

    def __init__(self, pool, condition, folder, log):
        self.pool, self.condition, self.folder, self.log = pool, condition, folder, log
        self.programs, self.versions, self.news = {}, 0, ""
        self.tuners = {ADJUSTABLE: Tuner("old program", ADJUSTABLE, condition)}
        self.tuner = self.tuners[ADJUSTABLE]
        self.best = self.best_tunable = None

    def run(self, minutes, model=None):
        """Ask, tune and score until a program reaches the target or the time is up. Returns the best one."""
        before = score(self.pool, OLD, {}, "nominal")
        now = self.test("old program", OLD, {})
        self.log.start("failure recorded, the clock starts")
        if model:
            model.ask(briefing.task(OLD, before, now, minutes))
        self.news = ""
        while not self.best.works() and self.log.elapsed() < 60 * minutes:
            if model and self.news and not model.busy:
                programs, elapsed = self.programs.values(), self.log.elapsed() / 60
                model.ask(briefing.next_message(self.news, programs, self.best, elapsed, minutes))
                self.news = ""
            if model and model.answered():
                self.read(*model.answer())
            elif self.tuner.unscored > SCORE_EVERY:
                self.test_tuned()
            else:
                self.tuner.generation(self.pool)
        if model and model.busy:
            model.stop()
            self.log("stopped the model while it was writing")
        if not self.best.works():
            self.test_tuned()
        return self.best

    def read(self, reply, facts):
        """Test the program in a reply of the model."""
        note = reply.split("```")[0].strip()
        if "```" not in reply and "KEEP" in reply:
            return self.log("the model keeps the best program", **facts)
        self.versions += 1
        name, path = f"version {self.versions}", self.folder / f"version{self.versions}.py"
        self.log(f"{name} written", note=note, **facts)
        try:
            path.write_text(HEADER.format(condition=self.condition) + extract_program(reply) + "\n")
            tuner = Tuner(name, path, self.condition)
        except BrokenProgram as problem:
            return self.reject(name, problem)
        if tuner.start:
            self.tuners[path] = tuner
        self.test(name, path, {})

    def test_tuned(self):
        self.tuner.unscored = 0
        self.test(f"{self.tuner.name}, tuned", self.tuner.path, self.tuner.numbers())

    def test(self, name, path, numbers):
        """Score a program on the development drops, and on more of them if it reaches the target."""
        try:
            drops = score(self.pool, path, numbers, self.condition)
            if briefing.passes(drops) >= TARGET * SCORE_DROPS:
                drops += score(self.pool, path, numbers, self.condition, skip=SCORE_DROPS)
        except BrokenProgram as problem:
            return self.reject(name, problem)
        uptime = float(np.mean([stays_up(result, 60) for result, *_ in drops]))
        rated = Candidate(name, path, numbers, briefing.passes(drops), len(drops), uptime)
        self.programs[name] = rated
        self.best = max(self.best or rated, rated, key=Candidate.rank)
        if path in self.tuners:
            self.best_tunable = max(self.best_tunable or rated, rated, key=Candidate.rank)
            self.tuner = self.tuners[self.best_tunable.path]
        self.news += briefing.program_news(rated, drops, details=not numbers or rated is self.best)
        self.log(f"{name} scored", passed=rated.passed, of=rated.of, uptime=round(uptime, 1), best=self.best.name)
        return drops

    def reject(self, name, problem):
        self.news += f"{name} does not run:\n{problem}\n\n"
        self.log(f"{name} does not run", error=str(problem))


def score(pool, path, numbers, condition, skip=0):
    """Run a program on the development drops and record them. skip leaves out that many at the start."""
    seeds = range(SCORE_SEED + skip, SCORE_SEED + skip + SCORE_DROPS)
    drops = pool.map(one_drop, [(path, numbers, condition, seed, 60, True) for seed in seeds], chunksize=1)
    problem = next((drop for drop in drops if isinstance(drop, str)), None)
    if problem:
        raise BrokenProgram(problem)
    return drops


def one_drop(job):
    """Run one drop of a program file. Returns (result, camera readings, SHOW values) or the error text."""
    path, numbers, condition, seed, seconds, record = job
    signal.signal(signal.SIGALRM, signal.default_int_handler)
    signal.alarm(DROP_LIMIT)
    readings, shown = [], []
    try:
        program = run_path(str(path))
        program.get("P", {}).update(numbers)

        def play(eye):
            plan = program["play"](eye)
            step = plan if callable(plan) else replay(*plan)

            def recorded_step(tick, eye, joints):
                targets = step(tick, eye, joints)
                if not np.isfinite(targets).all():
                    raise ValueError(f"step() returned a target that is not a finite number at tick {tick}")
                readings.append(eye)
                shown.append(dict(program.get("SHOW", {})))
                return targets

            return recorded_step if record else step

        result = run_drop(play, condition, seed, seconds)
        return result, np.array(readings), shown
    except KeyboardInterrupt:
        return f"The program is too slow: one drop took more than {DROP_LIMIT} s of computing."
    except Exception:
        return traceback.format_exc(limit=-2)
    finally:
        signal.alarm(0)


def stays_up(result, seconds):
    """Seconds until the pen fell, reduced in proportion if it turned too slowly to pass."""
    up = result.fell_at or seconds
    return up * min(1, result.turns / (MIN_TURNS * up / 60))


class Tuner:
    """CMA-ES on the numbers in P of one program, within the limits in RANGES."""

    def __init__(self, name, path, condition):
        self.name, self.path, self.condition = name, path, condition
        self.generations, self.unscored = 0, 0.0  # unscored: seconds of tuning since the last score
        try:
            program = run_path(str(path))
            self.start = {key: np.asarray(value, float) for key, value in program.get("P", {}).items()}
            limits = [np.broadcast_to(program["RANGES"][key], (v.size, 2)) for key, v in self.start.items()]
        except Exception as problem:
            raise BrokenProgram(f"{type(problem).__name__}: {problem}") from None
        # The unused last number is there because CMA-ES needs at least two.
        self.low, self.high = np.concatenate([*limits, [(0, 1)], [(0, 1)]]).astype(float).T
        if not (self.low < self.high).all():
            raise BrokenProgram("every entry of RANGES must be (low, high) with low < high")
        flat = np.concatenate([*(value.ravel() for value in self.start.values()), [0.5, 0.5]])
        x = np.clip((flat - self.low) / (self.high - self.low), 0, 1)
        size = 4 * int(np.ceil((4 + 3 * np.log(len(x))) / 4))
        self.search = cma.CMAEvolutionStrategy(x, FIRST_STEP, dict(bounds=[0, 1], popsize=size, seed=1, verbose=-9))

    def numbers(self, x=None):
        """P for a point of the search, by default its centre."""
        x = self.search.result.xfavorite if x is None else x
        flat, used, numbers = (self.low + x * (self.high - self.low)).round(5), 0, {}
        for key, value in self.start.items():
            numbers[key] = flat[used : used + value.size].reshape(value.shape).tolist()
            used += value.size
        return numbers

    def generation(self, pool):
        """Try new numbers, all on the same few drops, and move the search towards the better ones."""
        begin, candidates = time.perf_counter(), self.search.ask()
        seeds = [TUNE_SEED + self.generations * TUNE_DROPS + k for k in range(TUNE_DROPS)]
        jobs = [
            (self.path, self.numbers(x), self.condition, seed, TUNE_SECONDS, False)
            for x in candidates
            for seed in seeds
        ]
        drops = pool.map(one_drop, jobs, chunksize=1)
        uptime = [0 if isinstance(drop, str) else stays_up(drop[0], TUNE_SECONDS) for drop in drops]
        self.search.tell(candidates, list(-np.reshape(uptime, (-1, TUNE_DROPS)).mean(1)))
        self.generations += 1
        self.unscored += time.perf_counter() - begin


class Model:
    """A conversation with the model. It has no tools and sees only what we send."""

    def __init__(self, name=None, effort="medium"):
        self.folder, self.session = Path(tempfile.mkdtemp()), str(uuid.uuid4())
        self.calls, self.busy = 0, False
        self.command = ["claude", "-p", "--output-format", "json", "--tools", "", "--safe-mode"]
        self.command += ["--strict-mcp-config", "--system-prompt", briefing.SYSTEM, "--effort", effort]
        self.command += ["--model", name] if name else []

    def ask(self, text):
        """Send a message. The answer goes to a file, so that tuning can go on meanwhile."""
        self.calls, self.busy, self.begin = self.calls + 1, True, time.time()
        self.message, self.reply = (self.folder / f"{kind}{self.calls}.txt" for kind in ("message", "reply"))
        self.message.write_text(text)
        conversation = ["--session-id" if self.calls == 1 else "--resume", self.session]
        with open(self.message) as message, open(self.reply, "w") as reply:
            self.process = subprocess.Popen(
                self.command + conversation, cwd=self.folder, stdin=message, stdout=reply, stderr=subprocess.STDOUT
            )

    def answered(self):
        return self.busy and self.process.poll() is not None

    def answer(self):
        """The text of the answer and what it took."""
        self.busy, text = False, self.reply.read_text()
        reply = json.loads(text) if text.startswith("{") else {}
        if self.process.returncode or reply.get("is_error", True):
            raise RuntimeError(f"the model call failed: {reply.get('result', text)}")
        usage = reply["usage"]
        return reply["result"], dict(
            model_seconds=round(self.reply.stat().st_mtime - self.begin, 1),
            output_tokens=usage["output_tokens"],
            thinking_tokens=usage.get("output_tokens_details", {}).get("thinking_tokens"),
            usd_so_far=round(reply["total_cost_usd"], 2),
        )

    def stop(self):
        self.busy = False
        self.process.kill()


def extract_program(reply):
    """The code block of a reply, if it uses nothing but math, numpy and what a program is given.

    This catches slips. It is not a sandbox.
    """
    blocks = re.findall(r"```(?:python)?\n(.*?)```", reply, re.S)
    if not blocks:
        raise BrokenProgram("there is no ```python block in the reply")
    code = max(blocks, key=len)
    try:
        tree = ast.parse(code)
    except SyntaxError as problem:
        raise BrokenProgram(f"SyntaxError: {problem}") from None
    banned = {"open", "exec", "eval", "compile", "globals", "locals", "vars", "getattr", "setattr", "input"}
    for node in ast.walk(tree):
        modules = [alias.name for alias in node.names] if isinstance(node, ast.Import) else []
        modules += [str(node.module)] if isinstance(node, ast.ImportFrom) else []
        if {name.split(".")[0] for name in modules} - {"math", "numpy"}:
            raise BrokenProgram(f"only math and numpy may be imported, not {', '.join(modules)}")
        name = getattr(node, "attr", getattr(node, "id", ""))
        if name in banned or name.startswith("__"):
            raise BrokenProgram(f"{name} is not allowed")
    return code.strip()


class Log:
    """Events with the seconds since the failure was recorded, written to a file after each one."""

    def __init__(self, path):
        self.path, self.begin, self.events = path, None, []

    def start(self, event):
        """Start the clock. Events before this one are at 0 s."""
        self.begin = time.perf_counter()
        self(event)

    def elapsed(self):
        return time.perf_counter() - self.begin if self.begin else 0.0

    def __call__(self, event, **facts):
        facts = {key: value for key, value in facts.items() if value is not None}
        self.events.append(dict(at=round(self.elapsed(), 1), event=event, **facts))
        self.path.write_text(json.dumps(self.events, indent=1, ensure_ascii=False) + "\n")
        shown = ", ".join(f"{key} {value}" for key, value in facts.items() if key != "note")
        print(f"{self.elapsed():5.0f} s  {event}" + (f": {shown}" if shown else ""), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("condition", choices=CONDITIONS, metavar="CONDITION")
    parser.add_argument("--out", type=Path, required=True, help="folder for the programs and the log")
    parser.add_argument("--minutes", type=float, default=10, help="time limit, without the final test")
    parser.add_argument("--numbers-only", action="store_true", help="tune the old program, use no model")
    parser.add_argument("--model", help="name of the model, default: the one `claude` is set to")
    parser.add_argument("--effort", default="medium", help="how long the model thinks: low, medium, high, ...")
    parser.add_argument("--workers", type=int, help="default: one per CPU core")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    log = Log(args.out / "log.json")
    model = None if args.numbers_only else Model(args.model, args.effort)
    with Pool(args.workers) as pool:
        best = Repair(pool, args.condition, args.out, log).run(args.minutes, model)
        final = args.out / "final.py"
        tuned = f"\nP.update({json.dumps(best.numbers)})  # tuned by repair.py\n" if best.numbers else ""
        final.write_text(best.path.read_text() + tuned)
        jobs = [(final, {}, args.condition, FIRST_SEED + k, 60, False) for k in range(128)]
        drops = pool.map(one_drop, jobs, chunksize=1)
    # A drop on which the program crashes counts as a failure.
    results = [Result(False, 0.0, None) if isinstance(drop, str) else drop[0] for drop in drops]
    log(f"{best.name} tested on the 128 test drops", passed=sum(r.passed for r in results), of=len(results))
    print(summary(args.condition, results))


if __name__ == "__main__":
    main()
