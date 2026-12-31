"""What is each step of spin.py worth? Leaves one out at a time and counts the pens lost within five seconds.

Runs on practice drops in the fast simulator (sim.py). The published scores come from check.py.
"""

import argparse
from pathlib import Path
from runpy import run_path

import numpy as np

from sim import random_drops, rollout

HOLD, TICKS = 24, 250  # each of the two poses lasts 24 ticks of 20 ms, each trial 250
WITHOUT = {
    "nothing": lambda catch, centre: [catch, centre],
    "the centre pose": lambda catch, centre: [catch, catch],
    "the centre pose and its time": lambda catch, centre: [catch],
    "the catch pose": lambda catch, centre: [centre, centre],
    "both, the loop starts at once": lambda catch, centre: [],
}


def plan(steps, loop):
    """All joint targets of a trial: the steps, then the loop until the time is up."""
    return np.concatenate(steps + [loop] * (TICKS // len(loop) + 1))[:TICKS]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drops", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=777)
    args = parser.parse_args()
    play = run_path(str(Path(__file__).with_name("spin.py")))["play"]
    start, eyes = random_drops(args.drops, np.random.default_rng(args.seed))
    plays = [[np.array(rows) for rows in play(eye)] for eye in eyes.tolist()]
    for name, steps in WITHOUT.items():
        plans = [plan(steps(intro[:HOLD], intro[HOLD:]), loop) for intro, loop in plays]
        lost = int((rollout(start, plans, TICKS)[:, 0] < TICKS * 0.02 - 0.01).sum())
        print(f"without {name}: {lost} of {args.drops} lost ({lost / args.drops:.1%})", flush=True)


if __name__ == "__main__":
    main()
