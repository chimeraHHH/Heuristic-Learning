"""Checks of the pen/ folder: the one-line program, the packer, the training code and the wrapper around Weng's evaluator."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

PEN = Path(__file__).resolve().parents[1] / "pen"
sys.path.insert(0, str(PEN))

import check  # noqa: E402

if not all((check.ORIGINAL / name).exists() for name in check.FILES):
    pytest.skip("original evaluator not downloaded, run pen/check.py once", allow_module_level=True)

SPIN = PEN / "spin.py"


@pytest.fixture(scope="module")
def play():
    space = {}
    exec(SPIN.read_text(encoding="utf-8"), space)
    return space["play"]


@pytest.fixture(scope="module")
def train():
    pytest.importorskip("cma")
    pytest.importorskip("scipy")
    return pytest.importorskip("train")


def eye(angle):
    return [0.0, 0.0, 0.2, float(np.cos(angle)), float(-np.sin(angle)), 0.05]


@pytest.mark.parametrize("angle", np.linspace(-3.1, 3.1, 17))
def test_two_poses_and_then_an_endless_loop(play, angle):
    intro, loop = (np.array(rows) for rows in play(eye(angle)))
    assert intro.shape == loop.shape == (48, 22) and np.isfinite(intro).all()
    assert (intro[:24] == intro[0]).all() and (intro[24:] == intro[24]).all()
    changes = np.flatnonzero(np.abs(np.roll(loop, 1, 0) - loop).max(1))
    assert len(changes) == 8 and (np.diff(changes) == 6).all()


def test_both_ends_of_the_pen_look_the_same(play):
    for angle in np.pi / 8 * np.arange(0.5, 8, 0.5):  # the borders between the sectors are at .25
        assert play(eye(angle)) == play(eye(angle - np.pi))


def test_the_place_of_the_pen_changes_the_intro_a_little_and_the_loop_not_at_all(play):
    for angle in np.linspace(0.1, 3.0, 20):
        middle, moved = eye(angle), eye(angle)
        moved[0] += 0.02
        (a, loop_a), (b, loop_b) = play(middle), play(moved)
        change = np.abs(np.array(a) - b).max()
        assert loop_a == loop_b and change < 0.4 and (change > 0.01 or abs(np.cos(angle)) < 0.3)


def test_program_is_what_the_packer_makes(train):
    import pack

    numbers = json.loads((PEN / "numbers.json").read_text())
    source = SPIN.read_text(encoding="utf-8")
    assert pack.program(numbers) == source
    pack.verify(source, numbers)


def test_loop_is_a_small_change_of_the_original(train):
    loop = np.array(json.loads((PEN / "numbers.json").read_text())["loop"])
    assert np.abs(loop - train.original_loop()).max() < 0.15


def test_training_code_scores_drops_like_the_evaluator(train, play):
    seeds = list(range(3_000_000, 3_000_006))
    start, eyes = train.official_drops(seeds)
    plans = [np.concatenate((intro, *[loop] * 62)) for intro, loop in (play(e.tolist()) for e in eyes)]
    out = train.rollout(start, plans, 3000)
    official = check.score(SPIN, seeds)
    assert [bool(up >= 60 and abs(turns) >= 10) for up, turns in out] == [ok for _, ok in official.values()]
    assert np.allclose(np.abs(out[:, 1]), [turns for turns, _ in official.values()], atol=0.06)


def test_practice_drops_are_distributed_like_the_official_ones(train):
    (a, seen_a), (b, seen_b) = train.official_drops(range(4_000_000, 4_003_000)), train.random_drops(3000, np.random.default_rng(0))
    for x, y in ((a[:, 22:], b[:, 22:]), (seen_a, seen_b)):
        assert np.abs(x.mean(0) - y.mean(0)).max() < 0.06 and np.allclose(x.std(0), y.std(0), rtol=0.06)


def test_leaving_out_a_step(play):
    from steps import TICKS, WITHOUT, plan

    intro, loop = (np.array(rows) for rows in play(eye(0.7)))
    plans = {name: plan(steps(intro[:24], intro[24:]), loop) for name, steps in WITHOUT.items()}
    assert {len(rows) for rows in plans.values()} == {TICKS}
    assert (plans["nothing"][:144] == np.concatenate((intro, loop, loop))).all()
    assert (plans["the centre pose"][:48] == intro[0]).all() and (plans["the catch pose"][:48] == intro[24]).all()
    for name, wait in (("the centre pose", 48), ("the centre pose and its time", 24), ("both, the loop starts at once", 0)):
        assert (plans[name][wait : wait + 48] == loop).all()


def test_wider_changes_only_the_drop_ranges(tmp_path):
    copy = check.wider_evaluator(tmp_path, 2).read_text(encoding="utf-8").splitlines()
    original = (check.ORIGINAL / "eval.py").read_text(encoding="utf-8").splitlines()
    changed = [b for a, b in zip(original, copy) if a != b]
    assert len(original) == len(copy) and len(changed) == 2
    assert "[-0.13, -0.03, 0.35], [-0.07, 0.03, 0.65]" in changed[0] and "[-180.0, -20.0], [180.0, 20.0]" in changed[1]


def test_interval():
    assert [round(v, 3) for v in check.interval(913, 1024)] == [0.871, 0.909]
    assert check.interval(128, 128)[1] == pytest.approx(1)


def test_official_score_of_a_few_drops():
    result = check.score(SPIN, list(range(845230, 845238)))
    assert len(result) == 8 and sum(ok for _, ok in result.values()) >= 7
