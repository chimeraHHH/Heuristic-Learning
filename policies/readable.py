"""The 365-byte program in readable form. repair.py shows it to the model and records it."""

import math

from original_loop import LOOP

SHOW = {}


def play(eye):
    yaw = math.atan2(eye[4], eye[3])
    start = 18.299 - 15.278875 * yaw - 139.94 * eye[2]

    def step(tick, eye, joints):
        SHOW["row"] = (start + tick) % 48
        return LOOP[int(SHOW["row"])]

    return step
