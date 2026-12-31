"""Find the numbers in spin.py: how to catch the pen, how to centre it, where to enter the loop, and the loop itself.

    python pen/train.py wait      try the eight poses of the original loop as waiting poses (1 minute)
    python pen/train.py centre    tune the centring poses and the entry into the loop
    python pen/train.py catch     tune the catching poses and the aim, on the drops that fail
    python pen/train.py loop      change the loop so that fewer spinning pens are lost, on pens in trouble
    python pen/train.py test      estimate the score on fresh drops

Run them in this order; all but `wait` can be repeated. The numbers are kept in numbers.json; pack.py turns them
into spin.py. --only 0 3 works on some sectors only, --minutes sets the time for each sector, or for the loop.
The numbers in numbers.json were found with earlier versions of these steps, not in one run of this script.

The loop starts as Weng's eight poses. The pen angle is split into eight sectors of 22.5 degrees (both ends of
the pen are alike, so 180 degrees are enough). For each sector the hand first holds the catching pose, then the
centring pose, and then enters the loop at a fixed row. The aim changes both poses a little: the hand meets the
pen where the camera sees it and carries it back to the middle.
"""

import argparse
import json
from pathlib import Path
from runpy import run_path
from time import monotonic
from typing import NamedTuple

import cma
import numpy as np
from scipy.spatial import cKDTree

from check import ORIGINAL, fetch, interval
from sim import JOINTS, axis, official_drops, random_drops, rollout

HERE = Path(__file__).resolve().parent
NUMBERS = HERE / "numbers.json"
SECTORS = 8
CUT = 1.25  # sector 0 starts at 1.25 x 22.5 degrees
CATCH = CENTRE = 24  # how long each of the two poses is held, in ticks of 20 ms
WAIT = CATCH + CENTRE
TAIL = 70  # training watches the first 1.4 s of the loop
LOST = 0.5  # farther than this from a steady spin counts as a failure
STEP = 0.025  # joint targets are multiples of this angle (radians), in training as in the packed program


def original_loop():
    """The 8 x 22 table of the 365-byte program. Each pose lasts 6 ticks; one pass turns the pen by 180 degrees."""
    fetch()
    play = run_path(str(ORIGINAL / "365b.py"))["play"]
    rows = np.array(play([0, 0, 0, 1, 0, 0])[1])
    poses = rows[np.flatnonzero(np.abs(np.roll(rows, 1, 0) - rows).max(1) > 0)]
    zero = np.array(play([0, 0, (18.299 - 48.5) / 139.94, 1, 0, 0])[1][0])  # his formula starts at pose 0 here
    return np.roll(poses, -int(np.abs(poses - zero).sum(1).argmin()), 0)


def angle(eyes):
    return -np.arctan2(eyes[:, 4], eyes[:, 3])


def sector(eyes):
    return np.floor(SECTORS * (angle(eyes) / np.pi % 1) - CUT).astype(int) % SECTORS


def on_grid(angles):
    return np.round(np.asarray(angles) / STEP) * STEP


def heading(s):
    """The pen in sector s points this way (give or take 17 degrees)"""
    return np.pi / SECTORS * (s + 2)


def seen_offset(eyes, s):
    """How far from the middle the camera sees the pen, measured along the pen, in cm"""
    return 77 / 8 * (8 * eyes[:, 0] * np.cos(heading(s)) + (1.8 - 7 * (eyes[:, 1] + eyes[:, 2])) * np.sin(heading(s)))


def spin(loop, row, ticks):
    """`ticks` rows of the loop from `row` on"""
    return on_grid(loop)[(int(row) + np.arange(ticks)) // 6 % 8]


def hold(pose, ticks):
    return np.repeat(on_grid(pose)[None], ticks, 0)


class Recipe(NamedTuple):
    """What the hand does in one sector before the loop starts at `row`"""

    catch: np.ndarray
    centre: np.ndarray
    aim: np.ndarray  # change of the joints for each cm of seen offset
    row: int

    def intro(self, offset):
        shift = on_grid(self.aim * 77 / 8) * 8 / 77 * offset  # rounded as in the packed program
        return np.repeat((on_grid(self.catch) - shift, on_grid(self.centre) + shift), (CATCH, CENTRE), 0)


def recipes(numbers):
    return [Recipe(*(np.array(numbers[key][s]) for key in ("catch", "centre", "aim")), numbers["start"][s]) for s in range(SECTORS)]


def plans_of(numbers, eyes, ticks):
    """What the program plays for each pen: the intro and then `ticks` rows of the loop"""
    which, known = sector(eyes), recipes(numbers)
    loops = [spin(numbers["loop"], recipe.row, ticks) for recipe in known]
    return [np.concatenate((known[s].intro(offset), loops[s])) for s, offset in zip(which, seen_offset(eyes, which))]


class Orbit:
    """Where the pen is during a steady spin: its place, its angle relative to the hand and its tilt, for 24
    moments of the loop. Measured on pens that this loop keeps spinning."""

    def __init__(self, loop, rng, n=192, ticks=260):
        start, eyes = random_drops(n, rng)
        rows = 48 / np.pi * angle(eyes) - 139.94 * eyes[:, 2] + 18.299  # the start formula of the original program
        plans = [loop[np.floor(row + np.arange(ticks)).astype(int) // 6 % 8] for row in rows]
        out, path = rollout(start, plans, ticks, trace=ticks)
        good, cells = out[:, 0] >= ticks / 50, [[] for _ in range(24)]
        for tick in range(150, ticks):
            for cell, place, lead, tilt in zip(*self.where(path[good, tick], rows[good] + tick + 1)):
                cells[cell].append([*place, lead, tilt])
        self.middle = np.zeros((24, 5))
        for i, values in enumerate(np.array(v) for v in cells):
            lead = np.angle(np.median(np.cos(2 * values[:, 3])) + 1j * np.median(np.sin(2 * values[:, 3]))) / 2
            self.middle[i] = [*np.median(values[:, :3], 0), lead, np.median(values[:, 4])]

    @staticmethod
    def where(pen, rows):
        turn, direction = np.asarray(rows) / 48 * 2 * np.pi, axis(pen[:, 3:])
        yaw = np.arctan2(direction[:, 1], direction[:, 0])
        lead = np.angle(np.exp(1j * (2 * yaw + turn))) / 2
        side = np.where(np.cos(yaw - lead + np.angle(np.exp(1j * turn)) / 2) > 0, 1, -1)
        return (turn % (2 * np.pi) / (2 * np.pi) * 24).astype(int) % 24, pen[:, :3], lead, direction[:, 2] * side

    def distance(self, out, path, row, ticks):
        """0: in the steady spin at the end, 1: on the floor. `row` is the row of the loop at tick 0."""
        total = 0
        for tick in (ticks - 1, ticks - 13, ticks - 25):
            cell, place, lead, tilt = self.where(path[:, tick], row + tick + 1)
            middle = self.middle[cell]
            turn = np.angle(np.exp(2j * (lead - middle[:, 3]))) / 2 / np.radians(20)
            lean = np.minimum(abs(tilt - middle[:, 4]), abs(tilt + middle[:, 4])) / 0.15
            shift = (place - middle[:, :3]) / [0.012, 0.012, 0.008]
            total = total + 0.7 / 3 * np.tanh(np.sqrt((shift**2).sum(1) + turn**2 + lean**2) / 3)
        return np.where(out[:, 0] >= ticks / 50, total, 1 - 0.1 * out[:, 0] / (ticks / 50))


def try_all(orbit, start, thick, plans, rows, speed=None):
    """Plays every plan on the same drops and returns the distance, plans x drops. rows[i]: loop row at tick 0."""
    n, k, ticks = len(start), len(plans), len(plans[0])
    speed = None if speed is None else np.tile(speed, (k, 1))
    plans = [plan for plan in plans for _ in range(n)]
    out, path = rollout(np.tile(start, (k, 1)), plans, ticks, np.tile(thick, k), speed=speed, trace=ticks)
    return orbit.distance(out, path, np.repeat(rows, n), ticks).reshape(k, n)


def drops_in(s, n, rng, wider=1.0):
    """n drops of sector s: start, seen offset and pen (every second one is thick)"""
    start, eyes = random_drops(int(SECTORS * n * 1.3) + 500, rng, wider)
    pick = np.flatnonzero(sector(eyes) == s)[:n]
    return start[pick], seen_offset(eyes[pick], s), np.arange(len(pick)) % 2


def wait_table(loop, orbit, rng, per=14, wait=24):
    """Success rate of holding pose p until tick 24 and then looping from there, for 16 pen angles"""
    start, eyes = random_drops(per * 16 * 3, rng)
    cell = np.floor(16 * (angle(eyes) / np.pi % 1)).astype(int) % 16
    pick = np.concatenate([np.flatnonzero(cell == i)[:per] for i in range(16)])
    start, cell = start[pick], cell[pick]
    rows = [6 * p + shift for p in range(8) for shift in (-3, 0, 3)]
    plans = [np.concatenate((hold(loop[i // 3], wait), spin(loop, row, TAIL))) for i, row in enumerate(rows)]
    good = try_all(orbit, start, np.zeros(len(start), int), plans, np.array(rows) - wait) < LOST
    return np.array([[good[3 * p : 3 * p + 3, cell == i].mean(1).max() for i in range(16)] for p in range(8)])


def search(cost, check, x, sigma, minutes, seed, scales=None, popsize=18, every=8):
    """CMA-ES. `cost` scores a generation on new drops; `check` scores the mean on drops that never change."""
    options = {"popsize": popsize, "verbose": -9, "seed": seed}
    if scales is not None:
        options["CMA_stds"] = scales
    es, begin, generation = cma.CMAEvolutionStrategy(x, sigma, options), monotonic(), 0
    best = check(x), x
    print(f"    before: {best[0]:.4f}", flush=True)
    while monotonic() - begin < 60 * minutes:
        points = es.ask()
        es.tell(points, list(cost(points)))
        generation += 1
        if generation % every == 0:
            value = check(es.mean)
            print(f"    generation {generation:3d}, {monotonic() - begin:4.0f} s: {value:.4f}", flush=True)
            if value < best[0]:
                best = value, es.mean.copy()
    return best[1]


def failures(orbit, loop, s, recipe, seed, n):
    """Share of the drops of sector s that fail, measured on n new drops"""
    start, offset, thick = drops_in(s, n, np.random.default_rng(seed))
    ticks, tail = WAIT + TAIL, spin(loop, recipe.row, TAIL)
    out, path = rollout(start, [np.concatenate((recipe.intro(o), tail)) for o in offset], ticks, thick, trace=ticks)
    return (orbit.distance(out, path, np.full(len(start), recipe.row - WAIT), ticks) >= LOST).mean()


def turned(quat, most, rng):
    """Small random rotations"""
    a, b, c = rng.normal(0, most / 2, (3, len(quat)))
    w, x, y, z = quat.T
    out = np.stack((w - a * x - b * y - c * z, x + a * w + b * z - c * y, y + b * w + c * x - a * z, z + c * w + a * y - b * x), 1)
    return out / np.linalg.norm(out, axis=1)[:, None]


def tune_centre(numbers, s, orbit, rng, minutes, seed):
    """Tunes the centring pose and the entry row. The first time the catching pose is the same pose; later it
    stays as it is, and the settled pens get extra scatter so that the pick-up becomes tolerant."""
    loop, now = np.array(numbers["loop"]), recipes(numbers)[s]
    together = np.array_equal(now.catch, now.centre)

    def row(x):
        return int(np.floor(now.row + 0.5 + 10 * x[JOINTS])) % 48

    start, offset, thick = drops_in(s, 2300, rng, 1.2)
    speed, begin = None, 0
    if not together:
        out, end = rollout(start, [now.intro(o)[:CATCH] for o in offset], CATCH, thick, final=True)
        up = out[:, 0] >= CATCH / 50
        start, speed, thick, begin = end[up, :29].copy(), end[up, 29:], thick[up], CATCH
        start[:, 22:25] += rng.normal(0, 0.003, (len(start), 3)) * [1, 1, 0]
        start[:, 24] += abs(rng.normal(0, 0.002, len(start)))
        start[:, 25:] = turned(start[:, 25:], np.radians(4), rng)

    def cost(points, pick):
        plans = [np.concatenate((hold(x[:JOINTS], WAIT - begin), spin(loop, row(x), TAIL))) for x in points]
        rows = [row(x) - WAIT + begin for x in points]
        far = try_all(orbit, start[pick], thick[pick], plans, rows, None if speed is None else speed[pick])
        return np.where(far < LOST, 0.4 * far, 1.0).mean(1)

    fixed, rest = np.arange(700), np.arange(700, len(start))
    x = search(lambda points: cost(points, rng.choice(rest, 70, replace=False)), lambda x: cost([x], fixed)[0],
               np.append(now.centre, 0.0), 0.022, minutes, seed, scales=np.append(np.ones(JOINTS), 6.0))
    new = now._replace(centre=x[:JOINTS], row=row(x), catch=x[:JOINTS] if together else now.catch)
    keep_better(numbers, s, orbit, now, new, seed)


def keep_better(numbers, s, orbit, now, new, seed, n=1600):
    """Compares two recipes on the same new drops"""
    before, after = (failures(orbit, numbers["loop"], s, recipe, seed, n) for recipe in (now, new))
    print(f"    failures on new drops: {before:.2%} -> {after:.2%}, loop row {now.row} -> {new.row}")
    if after < before:
        numbers["start"][s] = new.row
        for key in ("catch", "centre", "aim"):
            numbers[key][s] = getattr(new, key).round(4).tolist()


class Map:
    """Where may a pen lie when the loop starts? With a fixed loop, success depends only on where the pen is at that
    moment. The map holds thousands of settled pens and what became of them; a new pen is judged by its 9 nearest
    neighbours. Trials of a recipe can then stop before the loop starts."""

    UNIT = np.array([5.0, 5.0, 2.0, 3.5, 5.0, 80.0, 1.0])  # mm, mm, mm, degrees, degrees, mm/s, pen type

    def __init__(self, orbit, loop, row):
        self.orbit, self.row, self.tail = orbit, row, spin(loop, row, TAIL)
        self.yaw, self.places, self.bad = None, np.zeros((0, 7)), np.zeros(0)

    def add(self, start, intros, thick):
        """Plays these drops to the end and returns how far from a steady spin each pen was"""
        out, end = rollout(start, intros, WAIT, thick, final=True)
        up = out[:, 0] >= WAIT / 50
        end, thick = end[up], thick[up]
        if self.yaw is None:
            direction = axis(end[:, 25:29])
            self.yaw = np.angle(np.exp(2j * np.arctan2(direction[:, 1], direction[:, 0])).mean()) / 2
        out, path = rollout(end[:, :29], [self.tail] * len(end), TAIL, thick, speed=end[:, 29:], trace=TAIL)
        far = np.ones(len(start))
        far[up] = self.orbit.distance(out, path, np.full(len(end), self.row), TAIL)
        places = self.features(end, thick)
        near = cKDTree(places).query(places, k=13)[1][:, 1:]
        self.risk = np.ones(len(start))  # how many of the 12 nearest pens of this batch failed
        self.risk[up] = (far[up] >= LOST)[near].mean(1)
        self.places = np.concatenate((self.places, places))
        self.bad = np.concatenate((self.bad, np.where(far[up] < LOST, 0.15 * far[up], 1.0)))
        self.tree = cKDTree(self.places)
        return far

    def features(self, end, thick):
        direction = axis(end[:, 25:29])
        yaw = np.arctan2(direction[:, 1], direction[:, 0]) - self.yaw
        tilt = np.degrees(np.arcsin(np.clip(direction[:, 2] * np.where(np.cos(yaw) > 0, 1, -1), -1, 1)))
        turn, speed = np.degrees(np.angle(np.exp(2j * yaw)) / 2), np.linalg.norm(end[:, 51:54], axis=1)
        return np.c_[end[:, 22:25] * 1000, tilt, turn, speed * 1000, 1.5 * thick] / self.UNIT

    def __call__(self, end, up, thick):
        """Expected failure of each pen: 1 if it fell, and close to 1 where the map has no examples"""
        out = np.ones(len(end))
        if up.any():
            distance, near = self.tree.query(self.features(end[up], thick[up]), k=9)
            weight = 1 / (0.25 + distance) ** 2
            guess = (weight * self.bad[near]).sum(1) / weight.sum(1)
            unknown = np.clip(distance[:, 3] / 2.5 - 0.6, 0, 1)
            out[up] = guess * (1 - unknown) + unknown
        return out


def first_aim(now, s, rng, gain=0.3):
    """Shakes the two poses a little and measures how the resting pen moves along itself. Returns the smallest
    change of the joints that carries the pen back by `gain`."""
    start, _, thick = drops_in(s, 1500, rng)
    push = rng.normal(0, 0.04, (len(start), JOINTS))
    still, shaken = ([now._replace(aim=p).intro(1) for p in pushes] for pushes in (0 * push, push))
    (out, a), (moved, b) = (rollout(start, plans, WAIT, thick, final=True) for plans in (still, shaken))
    shift = ((b - a)[:, 22] * np.sin(heading(s)) + (b - a)[:, 23] * np.cos(heading(s))) * 100
    fine = (np.minimum(out[:, 0], moved[:, 0]) >= WAIT / 50) & (abs(shift) < 0.8)
    slope = np.linalg.lstsq(push[fine], shift[fine], rcond=None)[0]
    return -gain * slope / (slope @ slope)


def tune_catch(numbers, s, orbit, rng, minutes, seed):
    """Tunes the catching pose and the aim. About 1% of the drops fail at this stage, many of them in the same few
    wrong places, so random drops hardly show the problem. Every trial therefore gets 40 drops that failed before,
    55 that came to rest near a place where others failed, and 55 ordinary ones. A map judges it after 0.96 s."""
    now = recipes(numbers)[s]
    best = now if now.aim.any() else now._replace(aim=first_aim(now, s, rng))
    judge, known = Map(orbit, numbers["loop"], now.row), []

    def recipe(x):
        return now._replace(catch=x[:JOINTS], aim=x[JOINTS:])

    def check(x, n=1800):
        """The real failure rate on new drops, which then join the map and the practice"""
        drops = start, offset, thick = drops_in(s, n, rng, 1.12)
        far = judge.add(start, [recipe(x).intro(o) for o in offset], thick)
        known.append((*drops, far >= LOST, judge.risk))
        return (far >= LOST).mean()

    def cost(points):
        start, offset, thick, failed, risk = (np.concatenate(v) for v in zip(*known))
        rest = np.flatnonzero(~failed)
        risky = rest[np.argsort(-risk[rest])[: len(rest) // 5]]
        kinds = (np.flatnonzero(failed), 40), (risky, 55), (rest, 55)
        groups = [rng.choice(group, min(n, len(group)), replace=False) for group, n in kinds]
        pick, k = np.concatenate(groups), len(points)
        out, end = rollout(np.tile(start[pick], (k, 1)), [recipe(x).intro(o) for x in points for o in offset[pick]], WAIT,
                           np.tile(thick[pick], k), final=True)
        lost = judge(end, out[:, 0] >= WAIT / 50, np.tile(thick[pick], k)).reshape(k, -1)
        parts = np.split(lost, np.cumsum([len(group) for group in groups])[:2], axis=1)
        return sum(weight * part.sum(1) / max(part.shape[1], 1) for weight, part in zip((0.15, 0.4, 0.6), parts))

    x = np.concatenate((best.catch, best.aim))
    start, offset, thick = drops_in(s, 1200, rng, 1.3)  # wider drops and other poses, for a map of more places
    shaken = [now._replace(centre=now.centre + rng.normal(0, 0.03, JOINTS), catch=now.catch + rng.normal(0, 0.04, JOINTS),
                           aim=best.aim + rng.normal(0, 0.03, JOINTS)) for _ in range(40)]
    judge.add(start, [shaken[i % 40].intro(o) for i, o in enumerate(offset)], thick)
    check(x, 4500)
    new = search(cost, check, x, 0.015, minutes, seed, every=3)
    keep_better(numbers, s, orbit, now, recipe(new), seed, 4000)


class UsualPath:
    """The usual place of a spinning pen at each of the 48 rows of the loop, and how far a pen is from it: along
    itself, across itself and in height (mm), then in angle and tilt (degrees)."""

    def __init__(self, path, rows):
        direction = axis(path[..., 3:])
        yaw, self.middle = np.arctan2(direction[..., 1], direction[..., 0]), np.zeros((48, 5))
        for row in range(48):
            here = rows == row
            middle = np.angle(np.exp(2j * yaw[here]).mean()) / 2
            side = np.where(np.cos(yaw[here] - middle) > 0, 1, -1)
            tilt = np.degrees(np.arcsin(np.clip(direction[here][:, 2] * side, -1, 1)))
            self.middle[row] = [*np.median(path[here][:, :3], 0) * 1000, middle, np.median(tilt)]

    def __call__(self, path, rows):
        direction, middle = axis(path[..., 3:]), self.middle[rows]
        yaw = np.arctan2(direction[..., 1], direction[..., 0]) - middle[..., 3]
        side, c, s = np.where(np.cos(yaw) > 0, 1, -1), np.cos(middle[..., 3]), np.sin(middle[..., 3])
        x, y, z = np.moveaxis(path[..., :3] * 1000 - middle[..., :3], -1, 0)
        tilt = np.degrees(np.arcsin(np.clip(direction[..., 2] * side, -1, 1))) - middle[..., 4]
        return np.stack((x * c + y * s, y * c - x * s, z, np.degrees(np.angle(np.exp(2j * yaw)) / 2), tilt), -1)


def usual_path(numbers, rng, n=600, ticks=600):
    """Measured on the 16 mm pen, between 6 and 12 seconds after the release"""
    start, eyes = random_drops(n, rng)
    out, path = rollout(start, plans_of(numbers, eyes, ticks - WAIT), ticks, trace=ticks)
    rows = (np.array(numbers["start"])[sector(eyes)][:, None] + 1 + np.arange(ticks) - WAIT) % 48
    fine = out[:, 0] >= ticks / 50
    return UsualPath(path[fine, ticks // 2:], rows[fine, ticks // 2:])


def spinning(numbers, usual, rng, n=800, turns=8):
    """Pens in the steady spin, n of each thickness, at row 24 of the loop and at row 18 of the next half turn"""
    start, eyes = random_drops(2 * n, rng)
    thick, loop = np.arange(2 * n) % 2, numbers["loop"]
    until = WAIT + 240 + (24 - np.array(numbers["start"])[sector(eyes)]) % 48
    out, end = rollout(start, plans_of(numbers, eyes, 336), until, thick, final=True)
    found = {24: [], 18: []}
    for _ in range(turns):
        for row, ticks in ((24, 42), (18, 6)):
            up = out[:, 0] >= until / 50
            end, thick, until = end[up], thick[up], ticks
            found[row].append((end, thick, usual(end[:, 22:29], np.full(len(end), row))))
            out, end = rollout(end[:, :29], [spin(loop, row, ticks)] * len(end), ticks, thick, speed=end[:, 29:], final=True)
    return ([np.concatenate(v) for v in zip(*found[row])] for row in (24, 18))


class Group(NamedTuple):
    """Pens in one kind of trouble, all at the same row of the loop. After `ticks` they should be on the usual path."""

    state: np.ndarray
    thick: np.ndarray
    row: int
    ticks: int
    share: float  # of the practice, and weight in the sum

    def cost(self, loops, pick, usual):
        """loops: one for each picked pen. 0: on the usual path, 6: on the floor."""
        state, rows = self.state[pick], (self.row + 1 + np.arange(self.ticks)) % 48
        out, path = rollout(state[:, :29], [spin(loop, self.row, self.ticks) for loop in loops], self.ticks, self.thick[pick],
                            speed=state[:, 29:], trace=self.ticks)
        far = usual(path, np.tile(rows, (len(path), 1)))
        end = abs(far[:, -1])
        slid = abs(far[:, -1 - 48 * np.arange(self.ticks // 48), 0])
        off = np.clip(np.exp((slid - 16) / 4) - np.exp(-1.5), 0, 4).mean(1)  # nothing up to 10 mm, 1 at about 17 mm
        askew = np.minimum((np.maximum(end - [99, 4, 99, 12, 8], 0) / [1, 4, 1, 10, 8]) ** 2, 2).sum(1)
        thrown = 2 * np.clip((far[..., 2].max(1) - 10) / 10, 0, 1)
        return np.where(out[:, 0] < self.ticks / 50, 6, off + askew + thrown)


def troubles(numbers, usual, rng):
    """Ordinary pens, and the four kinds of pens that are lost more often than others"""
    (state, thick, far), (late, late_thick, late_far) = spinning(numbers, usual, rng)
    groups, near = {}, abs(far[:, 0]) < 12
    for k, name in enumerate(("16 mm", "17.6 mm")):
        here = near & (thick == k)
        groups[f"ordinary, {name}"] = Group(state[here], thick[here], 24, 48, 0.22)
        slid, along = state[here].copy(), axis(state[here][:, 25:29])
        side = np.sign(along[:, 0] * np.cos(usual.middle[24, 3]) + along[:, 1] * np.sin(usual.middle[24, 3]))
        goal = rng.choice([-1, 1], len(slid)) * rng.uniform(13, 27, len(slid))
        slid[:, 22:25] += along * (side * (goal - far[here][:, 0]) / 1000)[:, None]
        groups[f"slid by 13 to 27 mm, {name}"] = Group(slid, thick[here], 24, 96, 0.13)
    lag = np.where((late_far[:, 1] < 0) & (late_far[:, 3] < 0), -late_far[:, 1] / 3 - late_far[:, 3] / 8, 0)
    last = np.argsort(-lag)[: len(lag) // 20]
    groups["behind the hand"] = Group(late[last], late_thick[last], 18, 54, 0.1)
    start, eyes = random_drops(7000, rng)
    thick = np.arange(len(start)) % 2
    until = WAIT + (24 - np.array(numbers["start"])[sector(eyes)]) % 48
    out, end = rollout(start, plans_of(numbers, eyes, 48), until, thick, final=True)
    up = out[:, 0] >= until / 50
    caught = Group(end[up], thick[up], 24, 48, 0.2)
    danger = caught.cost([numbers["loop"]] * up.sum(), np.arange(up.sum()), usual) > 0.8
    groups["badly caught"] = Group(caught.state[danger], caught.thick[danger], 24, 96, 0.2)
    return groups


def tune_loop(numbers, usual, rng, minutes, pairs=200, pens=50):
    """Changes all eight poses at once. Each step tries many small random changes, each of them forwards and
    backwards on the same pens, and goes a little way along the average of those that helped, if that helps
    other pens too."""
    groups, loop, slope = troubles(numbers, usual, rng), np.array(numbers["loop"]), 0
    now = {name: g.cost([loop] * 1200, rng.integers(0, len(g.state), 1200), usual).mean() for name, g in groups.items()}
    print("    cost now: " + ", ".join(f"{name} {v:.2f}" for name, v in now.items()), flush=True)
    deadline = monotonic() + 60 * minutes
    while monotonic() < deadline:
        change, gain = STEP * rng.choice([-1, 0, 0, 1], (pairs, 8, JOINTS)), np.zeros(pairs)
        for name, g in groups.items():
            each = max(round(g.share * pens), 1)
            pick, which = rng.integers(len(g.state) // 3, len(g.state), pairs * each), np.repeat(np.arange(pairs), each)
            there, back = (g.cost(on_grid(loop) + sign * change[which], pick, usual) for sign in (1, -1))
            gain += g.share / now[name] * (back - there).reshape(pairs, each).mean(1)
        slope = 0.5 * slope + np.einsum("i,ijk->jk", gain, change)
        steps = [loop + size * slope / np.sqrt((slope**2).mean()) for size in (0, 0.004, 0.008, 0.013)]
        total, spread = np.zeros(4), np.zeros(4)
        for name, g in groups.items():
            n = int(2000 * g.share)
            pick = rng.integers(0, len(g.state) // 3, n)
            costs = np.array([g.cost([on_grid(step)] * n, pick, usual) for step in steps]) / now[name]
            total += g.share * costs.mean(1)
            spread += g.share**2 * (costs - costs[0]).var(1) / n
        best = int((total - total[0]).argmin())
        better = best > 0 and total[best] - total[0] < -0.8 * spread[best] ** 0.5
        print(f"    relative cost of steps 0, .004, .008, .013 rad: {total.round(3)}{', taken' if better else ''}", flush=True)
        if better:
            loop = steps[best]
            numbers["loop"] = loop.round(4).tolist()


def test(numbers, first=2_500_000, n=2048, seconds=12):
    start, eyes = official_drops(range(first, first + n))
    which, ticks = sector(eyes), seconds * 50
    plans = plans_of(numbers, eyes, ticks)
    for thick, name in enumerate(("16 mm pen", "17.6 mm pen")):
        out = rollout(start, plans, ticks, thick)
        good = (out[:, 0] >= seconds) & (abs(out[:, 1]) > 0.8 * (ticks - WAIT) / 96)
        low, high = interval(good.sum(), n)
        parts = " ".join(f"{1 - good[which == s].mean():.1%}" for s in range(SECTORS))
        print(f"{name}: {good.sum()}/{n} = {good.mean():.1%} ({low:.1%} to {high:.1%}), failures by sector {parts}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("wait", "centre", "catch", "loop", "test"))
    parser.add_argument("--only", type=int, nargs="+", default=list(range(SECTORS)), help="sectors")
    parser.add_argument("--minutes", type=float, default=6.0, help="search time for each sector, or for the loop")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--file", type=Path, default=NUMBERS)
    args = parser.parse_args()
    if args.step == "test":
        test(json.loads(args.file.read_text()))
        return
    original = original_loop()
    if args.step == "wait":
        orbit = Orbit(original, np.random.default_rng(1))
        table = wait_table(original, orbit, np.random.default_rng(args.seed))
        print("success (%) when the hand waits in pose p of the loop, by pen angle in steps of 11.25 degrees")
        for p, line in enumerate(table):
            print(f"  pose {p}  " + " ".join(f"{100 * v:3.0f}" for v in line))
        shifted = np.roll(table, -round(2 * CUT), 1)  # column 0 is now the start of sector 0
        best = [int((shifted[:, 2 * s] + shifted[:, 2 * s + 1]).argmax()) for s in range(SECTORS)]
        poses = [original[p].tolist() for p in best]
        aim = np.zeros((SECTORS, JOINTS)).tolist()
        numbers = {"start": [6 * p for p in best], "catch": poses, "centre": poses, "aim": aim, "loop": original.tolist()}
        args.file.write_text(json.dumps(numbers))
        print("first choice for each sector:", best)
        return
    numbers = json.loads(args.file.read_text())
    if args.step == "loop":
        rng = np.random.default_rng(args.seed)
        tune_loop(numbers, usual_path(numbers, rng), rng, args.minutes)
        args.file.write_text(json.dumps(numbers))
        return
    tune, orbit = {"centre": tune_centre, "catch": tune_catch}[args.step], Orbit(np.array(numbers["loop"]), np.random.default_rng(1))
    for s in args.only:
        print(f"sector {s}", flush=True)
        seed = 100 * args.seed + s
        tune(numbers, s, orbit, np.random.default_rng(seed), args.minutes, seed)
        args.file.write_text(json.dumps(numbers))


if __name__ == "__main__":
    main()
