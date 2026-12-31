"""What the film says about spin.py has to be true for the real program: letters are joint angles, columns are poses."""

import sys
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

PEN = Path(__file__).resolve().parents[1] / "pen"
sys.path.insert(0, str(PEN / "film"))
import table  # noqa: E402

ANGLES, TICK = table.ANGLES, table.TICK


@pytest.fixture(scope="module")
def plays():
    """What the program returns for 400 random pens, next to the direction the film would show for them."""
    play, rng, out = run_path(str(PEN / "spin.py"))["play"], np.random.default_rng(5), []
    for _ in range(400):
        turn, lift = rng.uniform(-np.pi, np.pi), rng.uniform(-0.2, 0.2)
        way = np.cos(turn) * np.cos(lift), np.sin(turn) * np.cos(lift), np.sin(lift)
        eye = [*rng.uniform(-0.05, 0.05, 2), rng.uniform(0.15, 0.25), *way]
        intro, loop = play(eye)
        out.append((table.direction(eye), np.array(intro, float), np.array(loop, float)))
    return out


def test_every_direction_is_used(plays):
    assert {way for way, _, _ in plays} == set(range(8))


def test_the_loop_is_a_column_every_six_ticks(plays):
    for way, intro, loop in plays:
        assert len(intro) == 2 * table.HOLD and len(loop) == table.LOOP
        for tick, targets in enumerate(loop):
            column = table.column(way, (len(intro) + tick) * TICK)
            assert table.SPIN <= column < table.CATCH
            np.testing.assert_allclose(targets, ANGLES[:, column], atol=1e-12)


def test_catch_and_centre_are_a_column_plus_a_small_reach(plays):
    for way, intro, _ in plays:
        reach, shifts = ANGLES[:, table.REACH + way], []
        for first, block in ((0, table.CATCH), (table.HOLD, table.CENTRE)):
            assert (intro[first : first + table.HOLD] == intro[first]).all()
            assert table.column(way, first * TICK) == block + way
            assert table.column(way, (first + table.HOLD - 1) * TICK) == block + way
            shift = intro[first] - ANGLES[:, block + way]
            shifts.append(shift @ reach / (reach @ reach))
            np.testing.assert_allclose(shift, shifts[-1] * reach, atol=1e-9)
        assert shifts[0] == pytest.approx(-shifts[1])


def test_the_loop_repeats_after_half_a_turn():
    for way in range(8):
        columns = [table.column(way, (2 * table.HOLD + tick) * TICK) for tick in range(2 * table.LOOP)]
        assert columns[: table.LOOP] == columns[table.LOOP :]
        assert set(columns) == set(range(8))


def test_the_page_holds_the_table():
    pytest.importorskip("cv2")
    try:
        from letters import Page

        page = Page()
    except OSError:
        pytest.skip("the film's fonts are not installed")
    for c in range(32):
        assert "".join(page.text[i] for i in sorted(page.column(c))) == "".join(table.CHARS[:, c])
