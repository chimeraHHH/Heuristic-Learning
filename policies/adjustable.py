"""The 365-byte program with 46 numbers pulled out, so that they can be tuned without a new structure."""

import math

import numpy as np

from original_loop import LOOP

SHOW = {}
P = {"offset": [0.0] * 22, "swing": [1.0] * 22, "tempo": 1.0, "start": 0.0}
RANGES = {"offset": (-0.2, 0.2), "swing": (0.5, 1.5), "tempo": (0.75, 1.25), "start": (-24.0, 24.0)}


def play(eye):
    yaw = math.atan2(eye[4], eye[3])
    start = 18.299 - 15.278875 * yaw - 139.94 * eye[2] + P["start"]
    table = LOOP + P["offset"] + (np.array(P["swing"]) - 1) * (LOOP - LOOP.mean(0))

    def step(tick, eye, joints):
        SHOW["row"] = (start + P["tempo"] * tick) % 48
        return table[int(SHOW["row"])]

    return step
