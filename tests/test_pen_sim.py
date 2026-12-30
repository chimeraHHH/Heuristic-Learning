"""Quick checks of the test bench. Those marked `needs_original` compare with Weng's own files."""

import sys
from pathlib import Path
from runpy import run_path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pen_sim import JOINTS, Camera, PenSim, Pushes, load_policy, release  # noqa: E402
from refit import tuned  # noqa: E402
from stress import CONDITIONS, FIRST_SEED, ORIGINAL, random_physics, wilson  # noqa: E402

HIS_EVALUATOR = ORIGINAL.with_name("eval.py")
needs_original = pytest.mark.skipif(
    not (ORIGINAL.exists() and HIS_EVALUATOR.exists()), reason="original files not downloaded, see README"
)


def wave(eye):
    """A made-up loop that moves every joint, so that both policy forms have something to replay."""
    beat = 2 * np.pi * np.arange(50)[:, None] / 50
    return [], (0.3 + 0.3 * np.sin(beat + np.arange(JOINTS))).tolist()


def test_joint_order():
    model = PenSim().model
    names = [model.joint(i).name.split("_")[1] for i in range(JOINTS)]
    assert names == ["index"] * 4 + ["little"] * 5 + ["middle"] * 4 + ["ring"] * 4 + ["thumb"] * 5


def test_open_hand_fails():
    result = PenSim().run(lambda eye: ([], [[0.0] * JOINTS]), seed=0)
    assert not result.passed and result.turns < 1


def test_step_function_equals_table():
    def stepping(eye):
        loop = wave(eye)[1]
        return lambda tick, eye, joints: loop[tick % len(loop)]

    sim = PenSim()
    for seed in range(3):
        assert sim.run(wave, seed, seconds=5) == sim.run(stepping, seed, seconds=5)


def test_step_function_gets_new_readings():
    seen = []

    def watching(eye):
        return lambda tick, eye, joints: seen.append((tick, *eye, *joints)) or [0.0] * JOINTS

    PenSim().run(watching, seed=0, seconds=0.2)
    assert [row[0] for row in seen] == list(range(10))
    assert len({row[1:7] for row in seen}) == 10


def test_every_change_reaches_the_simulation():
    def trace(options):
        physics = dict(options)
        look_error = physics.pop("look_error", 0.0)
        if physics.pop("randomized", False):
            physics = random_physics(0)
        rows = []

        def watching(eye):
            loop = wave(eye)[1]
            return lambda tick, eye, joints: rows.append((*eye, *joints)) or loop[tick % len(loop)]

        PenSim(**physics).run(watching, seed=0, seconds=3, look_error=look_error)
        return rows

    changes = {name: options for name, options in CONDITIONS.items() if options and "push" not in options}
    nominal = trace({})
    assert not [name for name, options in changes.items() if trace(options) == nominal]


def test_pushes_follow_their_description():
    sim = PenSim()
    data = mujoco.MjData(sim.model)
    mujoco.mj_forward(sim.model, data)
    pushes = Pushes(0.5, sim.model, sim.pen, seed=0)
    force = np.array([np.linalg.norm(pushes.wrench(tick, data)[:3]) for tick in range(3000)])
    pushing = force > 0
    edges = np.flatnonzero(np.diff(pushing.astype(int))) + 1
    starts, stops = edges[::2], edges[1::2]
    count = len(stops)
    assert starts[0] == 50
    assert set(stops - starts[:count]) <= set(range(10, 22))  # 0.2-0.4 s
    assert set(starts[1:] - stops[: len(starts) - 1]) <= set(range(25, 62))  # 0.5-1.2 s
    peak = force[starts] / (0.5 * 0.035 * 9.81)
    assert peak.min() >= 1 and peak.max() <= 2 and np.ptp(peak) > 0.5
    assert (force[stops - 1] < 0.05 * force[starts[:count]]).all()


def test_wilson_interval():
    low, high = wilson(107, 128)
    assert (round(low), round(high)) == (76, 89)


@needs_original
def test_same_drops_as_the_original_evaluator():
    drop, model = run_path(str(HIS_EVALUATOR))["drop"], PenSim().model
    his, mine = mujoco.MjData(model), mujoco.MjData(model)
    for seed in range(FIRST_SEED, FIRST_SEED + 50):
        reading = drop(model, his, seed)
        mujoco.mj_resetData(model, mine)
        camera = Camera(release(model, mine, seed), model.body("right_palm_link").id)
        assert np.array_equal(reading, camera.read(mine)) and np.array_equal(his.qpos, mine.qpos)


@needs_original
@pytest.mark.parametrize("seed", [845230, 845234, 845236])
def test_same_score_as_the_original_evaluator(seed):
    evaluate, sim = run_path(str(HIS_EVALUATOR))["evaluate"], PenSim()
    friction = sim.friction_at_rest, sim.friction_moving, sim.friction_speed
    passed, turns = evaluate(sim.model, mujoco.MjData(sim.model), friction, ORIGINAL, seed, None)
    result = sim.run(load_policy(ORIGINAL), seed)
    assert result.passed == passed and result.turns == pytest.approx(turns, abs=1e-9)


@needs_original
def test_variants_without_correction_equal_the_original(monkeypatch):
    monkeypatch.setenv("GAIN", "0")
    original, sim = load_policy(ORIGINAL), PenSim()
    feedback = load_policy(ROOT / "policies" / "phase_feedback.py")
    refitted = tuned(original, np.zeros(2 * JOINTS + 1))
    for seed in (0, 3):
        assert sim.run(original, seed) == sim.run(feedback, seed) == sim.run(refitted, seed)
