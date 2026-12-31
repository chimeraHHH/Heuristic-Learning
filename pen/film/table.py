"""The string in spin.py as a table: 22 rows, one per joint, and 32 columns, one per pose of the hand."""

import re
from pathlib import Path

import numpy as np

SOURCE = (Path(__file__).resolve().parents[1] / "spin.py").read_text(encoding="utf-8")
STRING = re.search(r"in'([^']*)'", SOURCE).group(1)
CHARS = np.array(list(STRING)).reshape(22, 32)
ANGLES = np.array([[ord(c) / 40 % 4 - 2.225 for c in row] for row in CHARS])

# First column of each block of eight. "reach" is not a pose but a small shift that is added to catch and centre.
SPIN, CATCH, REACH, CENTRE = 0, 8, 16, 24
STARTS = list(b"TS<><EOT")  # where the loop begins for each of the eight directions, in ticks
TICK, HOLD, LOOP = 0.02, 24, 48  # seconds per tick, ticks per catch or centre pose, ticks per loop


def direction(eye):
    """Which of eight directions the pen points in; pen and pen turned by 180 degrees are the same."""
    return int(((eye[3] - 1j * eye[4]) ** 0.03).imag * 85 + 8.75) % 8


def column(way, t):
    """The column that is read at time t after the release, for a pen in this direction."""
    tick = int(max(0.0, t) / TICK + 1e-6)
    if tick < HOLD:
        return CATCH + way
    if tick < 2 * HOLD:
        return CENTRE + way
    return (STARTS[way] + tick - 2 * HOLD) // 6 % 8
