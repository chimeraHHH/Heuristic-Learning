"""Checks of the repair tool. A scripted stand-in replaces the model, so no calls are made."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pen_sim import Result, load_policy  # noqa: E402
from stress import ORIGINAL  # noqa: E402

if not ORIGINAL.exists():
    pytest.skip("original program not downloaded, see README", allow_module_level=True)

import repair  # noqa: E402

SECOND_LOOK = """\
import math

SHOW = {}


def play(eye):
    start = 0

    def step(tick, eye, joints):
        nonlocal start
        if tick < 3:
            start = 18.3 - 15.279 * math.atan2(eye[4], eye[3]) - 139.94 * eye[2] - tick
        SHOW["row"] = (start + tick) % 48
        return LOOP[int(SHOW["row"])]

    return step
"""


def test_readable_forms_equal_the_original():
    original, rng = load_policy(ORIGINAL), np.random.default_rng(0)
    for _ in range(300):
        yaw, height = rng.uniform(-np.pi, np.pi), rng.uniform(0, 0.25)
        eye = np.array([0, 0, height, np.cos(yaw), np.sin(yaw), 0])
        loop = original(eye)[1]
        for policy in (repair.OLD, repair.ADJUSTABLE):
            step = load_policy(policy)(eye)
            assert all(step(tick, eye, None).tolist() == loop[tick % 48] for tick in range(50))


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "from pathlib import Path",
        "import mujoco",
        "open('scene/dex5s_pen.xml')",
        "().__class__.__base__",
        "__import__('os')",
        "def play(eye",
    ],
)
def test_programs_that_reach_further_are_refused(code):
    with pytest.raises(repair.BrokenProgram):
        repair.extract_program(f"text\n```python\n{code}\n```")


def test_program_is_found_in_the_reply():
    code = "import math\nimport numpy as np"
    assert repair.extract_program(f"A note.\n```python\n{code}\n```\nThe end.") == code
    with pytest.raises(repair.BrokenProgram):
        repair.extract_program("I have no idea.")


class Judge:
    """Stands in for the pool: the closer P is to a known best, the longer the pen stays up."""

    def map(self, function, jobs, chunksize):
        numbers = [job[1] for job in jobs]
        miss = [abs(p["gain"] - 0.4) + np.abs(np.subtract(p["shift"], 2)).mean() for p in numbers]
        return [(Result(False, 100.0, 30 * float(np.exp(-m))), None, None) for m in miss]


def test_tuner_starts_at_the_written_numbers_and_finds_better_ones(tmp_path):
    path = tmp_path / "program.py"
    path.write_text('P = {"gain": 0.0, "shift": [0, 1, 0]}\nRANGES = {"gain": (-1, 1), "shift": (-3, 3)}')
    tuner = repair.Tuner("program", path, "nominal")
    assert tuner.numbers() == {"gain": 0, "shift": [0, 1, 0]}
    for _ in range(40):
        tuner.generation(Judge())
    found = tuner.numbers()
    assert abs(found["gain"] - 0.4) < 0.1 and np.allclose(found["shift"], 2, atol=0.2)


@pytest.mark.parametrize("ranges", ['{"gain": (1, 0)}', '{"other": (0, 1)}', '{"gain": 1}'])
def test_wrong_ranges_are_refused(tmp_path, ranges):
    path = tmp_path / "program.py"
    path.write_text(f'P = {{"gain": 0.5}}\nRANGES = {ranges}')
    with pytest.raises(repair.BrokenProgram):
        repair.Tuner("program", path, "nominal")


@pytest.mark.parametrize(
    "body, message",
    [
        ("return lambda tick, eye, joints: 1 / 0", "ZeroDivisionError"),
        ("return lambda tick, eye, joints: [float('nan')] * 22", "not a finite number"),
        ("return lambda tick, eye, joints: [0.0] * 21", "ValueError"),
        ("while True: pass", "too slow"),
    ],
)
def test_broken_programs_give_a_message(tmp_path, monkeypatch, body, message):
    monkeypatch.setattr(repair, "DROP_LIMIT", 1)
    path = tmp_path / "program.py"
    path.write_text(f"def play(eye):\n    {body}")
    assert message in repair.one_drop((path, {}, "nominal", 0, 1, True))


class Script:
    """Stands in for the model: sends prepared replies and keeps what it was told."""

    busy = False

    def __init__(self, *replies):
        self.replies, self.told = list(replies), []

    def ask(self, text):
        self.told.append(text)
        self.busy = True

    def answered(self):
        return self.busy

    def answer(self):
        self.busy = False
        return self.replies.pop(0), {}


def test_whole_repair_with_a_scripted_model(tmp_path, monkeypatch):
    for name, value in dict(SCORE_DROPS=12, TUNE_DROPS=1, TUNE_SECONDS=2, SCORE_EVERY=2, TARGET=0.5).items():
        monkeypatch.setattr(repair, name, value)
    model = Script("```python\nimport os\n```", "KEEP", f"A second look.\n```python\n{SECOND_LOOK}```")
    with Pool() as pool:
        log = repair.Log(tmp_path / "log.json")
        best = repair.Repair(pool, "look_-45deg", tmp_path, log).run(2, model)
    assert best.name == "version 2" and best.of == 24 and best.passed >= 12
    assert "0 of 12 drops" in model.told[0]
    assert "only math and numpy may be imported" in model.told[1]
    assert "old program, tuned, P = {" in model.told[2]
    events = json.loads((tmp_path / "log.json").read_text())
    assert events[-1]["event"] == "version 2 scored" and events[-1]["passed"] == best.passed
