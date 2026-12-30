"""Closed-loop example: the 365-byte program with its clock tied to the pen.

The original reads the pen once and then replays a loop of 48 ticks, in which the pen makes half a
turn. This version keeps reading. While the pen spins steadily, clock + 48/pi * yaw stays close to
LOCK. Any deviation counts as a timing error, and GAIN times that error is corrected every tick.
GAIN=0 is the original program:

    GAIN=0.03 python stress.py policies/phase_feedback.py --conditions push_0.5
"""

import os
from pathlib import Path
from runpy import run_path

import numpy as np

GAIN = float(os.environ.get("GAIN", "0.1"))
LOCK = 30.7  # ticks, measured on drops 0-9 with GAIN=0
FIRST_CORRECTION = 50  # ticks, 1 s after release

original = run_path(str(Path(__file__).parents[1] / "original" / "365b.py"))["play"]
reference = original([0, 0, 0, 1, 0, 0])[1]


def timing_error(clock, eye):
    """Ticks by which the clock should move forward, between -24 and 24."""
    yaw = np.arctan2(eye[4], eye[3])
    return (LOCK - clock - 48 / np.pi * yaw + 24) % 48 - 24


def play(eye):
    loop = original(eye)[1]
    clock = next(k for k in range(48) if loop == reference[k:] + reference[:k])

    def step(tick, eye, joints):
        nonlocal clock
        targets = reference[int(clock % 48)]
        error = timing_error(clock, eye) if tick >= FIRST_CORRECTION else 0
        clock += 1 + GAIN * error
        return targets

    return step
