"""Record hand and pen 200 times a second, with the evaluator's own scene, drops and joint friction."""

import csv
import os
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from runpy import run_path

import mujoco
import numpy as np

PEN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PEN))
from check import ORIGINAL, fetch  # noqa: E402
from table import ANGLES, CATCH, LOOP, TICK, direction  # noqa: E402

CACHE = Path(os.environ.get("FILM_CACHE", Path(__file__).resolve().parent / "cache"))
PROGRAMS = ORIGINAL / "365b.py", PEN / "spin.py"
FIRST_SEED, DROPS = 845230, 128  # the evaluator's public drops
RATE, SECONDS, AFTER = 200, 12, 3.5  # samples per second, length of a recording, what is kept after a fall


@cache
def scene():
    with np.load(ORIGINAL / "scene.npz") as data:
        model = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": data["mjb"].tobytes()})
        friction = data["static"], data["dynamic"], data["speed"].item()
    return model, mujoco.MjData(model), friction, run_path(str(ORIGINAL / "eval.py"))["drop"]


def joint_names():
    """The 22 joints in the evaluator's order, named as in scene/dex5s_pen.xml."""
    names = [scene()[0].joint(i).name for i in range(22)]
    return [name[name.index("right_") :] for name in names]


def step(model, data, friction, targets):
    still, moving, speed = friction
    data.ctrl[::2] = targets
    model.dof_frictionloss[:22] = moving + (still - moving) * np.exp(-((data.qvel[:22] / speed) ** 2))
    mujoco.mj_step(model, data)


def simulate(program, seed):
    """Positions (22 joints, then the pen's 7 numbers) at 200 Hz and the time of the fall, inf if there is none."""
    model, data, friction, drop = scene()
    model.dof_frictionloss[:22] = friction[0]
    intro, loop = run_path(str(program))["play"](drop(model, data, seed))
    radius, half = model.geom_size[model.body_geomadr[model.nbody - 1], :2]
    out, down = np.zeros((SECONDS * RATE + 1, 29), np.float32), np.inf
    for i in range(len(out)):
        out[i] = data.qpos
        if i > RATE * (down + AFTER):
            out[i:] = data.qpos
            break
        tick = i // 4
        step(model, data, friction, intro[tick] if tick < len(intro) else loop[(tick - len(intro)) % len(loop)])
        w, x, y, z = data.qpos[25:29]
        slope = 2 * (x * z - w * y)
        low = data.qpos[24] - radius * max(0.0, 1 - slope * slope) ** 0.5 - half * abs(slope)
        if down == np.inf and low <= 0:
            down = i / RATE
    return out, down


def poses(hold=0.3, rest=0.7):
    """The empty hand going through the eight catch poses of the table, then back to rest."""
    model, data, friction, _ = scene()
    mujoco.mj_resetData(model, data)
    data.qpos[22:26] = 3, 0, 0.5, 1  # the pen lies far away
    mujoco.mj_forward(model, data)
    plan = [ANGLES[:, CATCH + i] for i in range(8) for _ in range(round(hold / TICK))]
    out = []
    for targets in plan + [np.zeros(22)] * round(rest / TICK):
        for _ in range(4):
            out.append(data.qpos[:22].copy())
            step(model, data, friction, targets)
    return np.array(out)


def phases(program, eyes):
    """How far, in ticks, each drop's loop is ahead of the first drop's loop: all loops are the same movement."""
    play = run_path(str(program))["play"]
    loops = [np.array(play(eye)[1], float) for eye in eyes.tolist()]
    turned = np.array([np.roll(loops[0], -k, axis=0) for k in range(LOOP)])
    errors = np.array([abs(turned - loop).max((1, 2)) for loop in loops])
    assert errors.min(1).max() < 1e-9
    return errors.argmin(1)


def results(name):
    """{program: {seed: passed}} from a table that the official evaluator produced."""
    out = {}
    with open(PEN / "results" / name, newline="") as file:
        for row in csv.DictReader(file):
            out.setdefault(Path(row["program"]).name, {})[int(row["seed"])] = row["passed"] in ("1", "True")
    return out


def record():
    CACHE.mkdir(parents=True, exist_ok=True)
    seeds = range(FIRST_SEED, FIRST_SEED + DROPS)
    with Pool() as pool:
        runs = pool.starmap(simulate, [(p, s) for p in PROGRAMS for s in seeds], chunksize=4)
    down = np.array([fall for _, fall in runs]).reshape(2, DROPS)
    official = results("public_16mm.csv")
    for program, falls in zip(PROGRAMS, down):
        lost = {seed for seed, passed in official[program.name].items() if not passed}
        assert {s for s, fall in zip(seeds, falls) if fall < np.inf} == lost, "not what the evaluator measured"
    model, data, _, drop = scene()
    eyes = np.array([drop(model, data, seed) for seed in seeds])
    np.savez(
        CACHE / "drops.npz",
        q=np.array([q for q, _ in runs]).reshape(2, DROPS, -1, 29),
        down=down,
        eyes=eyes,
        direction=[direction(eye) for eye in eyes],
        phase=[phases(program, eyes) for program in PROGRAMS],
        poses=poses(),
    )
    print("recorded", DROPS, "drops with both programs; falls:", (down < np.inf).sum(1))


def load():
    fetch()
    if not (CACHE / "drops.npz").exists():
        record()
    with np.load(CACHE / "drops.npz") as data:
        return dict(data)


if __name__ == "__main__":
    fetch()
    record()
