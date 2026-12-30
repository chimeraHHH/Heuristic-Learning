"""Drop a pen onto a Dex5-S hand and score the policy that has to catch it and keep it spinning.

Seeds, drop poses, camera noise and the pass rule follow Jiayi Weng's evaluator
(github.com/Trinkle23897/beating-neural-nets, unitree/eval.py at bbf62bc), so his policies run
unchanged and a seed is the same drop in both. The scene is rebuilt from Unitree's public model.

A policy is a Python file that defines play(eye). It is called once, when the pen is released, and
returns one of two things:

* (intro, loop): two lists of joint targets, one row of 22 angles per 20 ms. The loop repeats.
* step(tick, eye, joints): a function that is called every 20 ms with a new camera reading and the
  joint angles, and returns the next 22 targets.
"""

from pathlib import Path
from runpy import run_path
from typing import NamedTuple

import mujoco
import numpy as np

SCENE = Path(__file__).with_name("scene") / "dex5s_pen.xml"
CONTROL_HZ = 50
SUBSTEPS = 4
JOINTS = 22
MIN_TURNS = 10


class Result(NamedTuple):
    passed: bool
    turns: float
    fell_at: float | None  # seconds after release, None if the pen never reached the floor


class PenSim:
    """The hand and pen with one set of physical properties."""

    def __init__(
        self, diameter=0.016, length=0.230, mass=0.035, pad=0.8, metal=0.3, torsion=0.005, multiccd=False
    ):
        """pad and metal are sliding friction. multiccd lets MuJoCo use several contact points per pair."""
        spec = mujoco.MjSpec.from_file(str(SCENE))
        radius = diameter / 2
        across = mass * (3 * radius**2 + length**2) / 12
        spec.geom("pen").size = radius, length / 2, 0
        spec.body("pen").mass = mass
        spec.body("pen").inertia = mass * radius**2 / 2, across, across
        sliding = dict(pad=pad, metal=metal)
        for geom in spec.geoms:
            if geom.classname.name in sliding:
                geom.friction = sliding[geom.classname.name], torsion, geom.friction[2]
        if multiccd:
            spec.option.disableflags &= ~int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
        self.model = m = spec.compile()
        self.palm, self.pen = m.body("right_palm_link").id, m.body("pen").id
        # Joint friction falls from its value at rest to a lower one as the joint speeds up.
        self.friction_at_rest = m.dof_frictionloss[:JOINTS].copy()
        self.friction_moving = m.numeric("moving_friction").data.copy()
        self.friction_speed = m.numeric("friction_speed").data[0]

    def run(self, play, seed, seconds=60, push=0.0, look_error=0.0):
        """Score one drop.

        push scales the random pushes on the pen, 1 is the strength Unitree trains with.
        look_error turns the first camera reading by that many degrees in the palm plane.
        """
        m, d = self.model, mujoco.MjData(self.model)
        m.dof_frictionloss[:JOINTS] = self.friction_at_rest
        camera = Camera(release(m, d, seed), self.palm)
        eye = camera.read(d)
        if look_error:
            turn = np.exp(1j * np.deg2rad(look_error)) * complex(eye[3], eye[4])
            eye[3:5] = turn.real, turn.imag
        plan = play(eye)
        closed_loop = callable(plan)
        step = plan if closed_loop else replay(*plan)
        pushes = Pushes(push, m, self.pen, seed) if push else None

        floor, shape = m.geom("floor").id, m.geom("pen").id
        radius, half_length = m.geom_size[shape, :2]
        last, area, touched = pen_axis(d.qpos[25:]), 0.0, False
        for tick in range(round(seconds * CONTROL_HZ)):
            if closed_loop and tick:
                eye = camera.read(d)
            d.ctrl[::2] = step(tick, eye, d.qpos[:JOINTS].copy())
            if pushes:
                d.xfrc_applied[self.pen] = pushes.wrench(tick, d)
            for _ in range(SUBSTEPS):
                slip = np.exp(-((d.qvel[:JOINTS] / self.friction_speed) ** 2))
                m.dof_frictionloss[:JOINTS] = (
                    self.friction_moving + (self.friction_at_rest - self.friction_moving) * slip
                )
                mujoco.mj_step(m, d)
                if d.warning.number.any():
                    return Result(False, 0.0, None)
                if not touched:
                    pairs = d.contact.geom[d.contact.dist <= 0]
                    touched = bool(((pairs == shape).any(1) & (pairs != floor).all(1)).any())
                now = pen_axis(d.qpos[25:])
                across, along = np.sqrt(max(0, 1 - now[2] ** 2)), abs(now[2])
                if d.qpos[24] - radius * across - half_length * along <= 0:
                    return Result(False, float(abs(area)) / (2 * np.pi), round(d.time, 3))
                area += last[0] * now[1] - last[1] * now[0]
                last = now
        turns = float(abs(area)) / (2 * np.pi)
        return Result(touched and turns >= MIN_TURNS, turns, None)


def load_policy(path):
    """Load play() from a file. Every call gives a fresh copy, so no state leaks between drops."""
    return run_path(str(path))["play"]


def replay(intro, loop):
    """Step function for fixed tables: the intro once, then the loop for ever."""
    table = np.array([*intro, *loop], float)
    if not len(loop) or table.shape != (len(intro) + len(loop), JOINTS) or not np.isfinite(table).all():
        raise ValueError("play(eye) must return step() or (intro, loop) with 22 finite angles per row")
    start, length = len(intro), len(loop)
    return lambda tick, eye, joints: table[tick if tick < start else start + (tick - start) % length]


def pen_axis(quat):
    """World direction of the pen's long axis."""
    w, x, y, z = quat
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


def release(m, d, seed):
    """Put the pen at the seed's random pose, at rest. Returns the generator for the camera noise."""
    rng = np.random.default_rng(seed)
    d.qpos[22:25] = rng.uniform((-0.115, -0.015, 0.35), (-0.085, 0.015, 0.65))
    yaw, pitch = np.deg2rad(rng.uniform((-180, -10), (180, 10))) / 2
    (cy, cp), (sy, sp) = np.cos((yaw, -pitch)), np.sin((yaw, -pitch))
    d.qpos[25:] = cy * cp, -sy * sp, cy * sp, sy * cp
    mujoco.mj_forward(m, d)
    return rng


class Camera:
    """Pen position and direction in the palm frame, with noise.

    Each drop has a constant error of up to 8 mm and 0.05 rad. Every reading adds up to 2 mm and
    0.015 rad. Positions are returned as tanh(4 * metres) / 4.
    """

    def __init__(self, rng, palm):
        self.rng, self.palm = rng, palm
        self.shift = rng.uniform(-0.008, 0.008, 3)
        self.tilt = self.random_turn(0.05)

    def random_turn(self, limit):
        quat, matrix = np.empty(4), np.empty(9)
        axis = self.rng.normal(size=3)
        angle = self.rng.uniform(-limit, limit)
        mujoco.mju_axisAngle2Quat(quat, axis / np.linalg.norm(axis), angle)
        mujoco.mju_quat2Mat(matrix, quat)
        return matrix.reshape(3, 3)

    def read(self, d):
        palm = d.xmat[self.palm].reshape(3, 3)
        position = (d.qpos[22:25] - d.xpos[self.palm]) @ palm + self.shift
        position = position + self.rng.uniform(-0.002, 0.002, 3)
        direction = self.random_turn(0.015) @ self.tilt @ (pen_axis(d.qpos[25:]) @ palm)
        return np.array([*(np.tanh(position * 4) * 0.25), *direction])


class Pushes:
    """Unitree's random pushes on the pen (PenWrench in tasks/pen_spin/mdp/pulses.py).

    From 1 s on, pulses of 0.2-0.4 s alternate with 0.5-1.2 s of rest. A pulse starts at 1-2 times
    the pen's weight plus a torque worth up to 375 rad/s^2, both times strength, and decays to 2 %.
    """

    def __init__(self, strength, m, pen, seed):
        self.strength, self.pen = strength, pen
        self.weight, self.inertia = m.body_mass[pen] * 9.81, m.body_inertia[pen].copy()
        self.rng = np.random.default_rng(seed + 7)
        self.now, self.active, self.left, self.decay = np.zeros(6), False, 0.0, 1.0

    def wrench(self, tick, d):
        """World-frame force and torque for this tick."""
        if tick < CONTROL_HZ:
            return self.now
        self.left -= 1 / CONTROL_HZ
        if self.active:
            self.now *= self.decay
        if self.left <= 0:
            self.active = not self.active
            if self.active:
                self.start_pulse(d.ximat[self.pen].reshape(3, 3))
            else:
                self.now[:] = 0
                self.left = self.rng.uniform(0.5, 1.2)
        return self.now

    def start_pulse(self, pen_frame):
        force, spin = (v / np.linalg.norm(v) for v in self.rng.normal(size=(2, 3)))
        size = self.rng.uniform(1, 2)
        acceleration = spin * size / 2 * 375 * self.strength
        self.now[:3] = force * size * self.strength * self.weight
        self.now[3:] = pen_frame @ (self.inertia * (pen_frame.T @ acceleration))
        self.left = self.rng.uniform(0.2, 0.4)
        self.decay = 0.02 ** (1 / CONTROL_HZ / self.left)
