"""The hand poses of Weng's 365-byte program as an array: 8 poses, each held for 6 ticks of 20 ms."""

import numpy as np

from pen_sim import load_policy
from stress import ORIGINAL

_play = load_policy(ORIGINAL)
LOOP = np.array([_play([0, 0, (15.299 - 6 * pose) / 139.94, 1, 0, 0])[1][0] for pose in range(8)]).repeat(6, 0)
