"""Simulates many drops at once on all CPU cores. Only for training: every published score comes from check.py."""

import ctypes
import os
import subprocess
import tempfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import mujoco
import numpy as np

from check import ORIGINAL, fetch

HERE = Path(__file__).resolve().parent
JOINTS = 22
THREADS = os.cpu_count() or 1
_state = {}


def _library():
    """Compiles sim.c on first use; needs gcc."""
    root = Path(mujoco.__file__).parent
    engine, source, out = next(root.glob("libmujoco.so*")), HERE / "sim.c", HERE / "libsim.so"
    if not out.exists() or out.stat().st_mtime < source.stat().st_mtime:
        flags = ["-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", f"-I{root / 'include'}", f"-Wl,-rpath,{root}"]
        subprocess.run(["gcc", str(source), str(engine), *flags, "-lm", "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    real, whole, long = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float64, np.int32, np.int64))
    size, pointer = ctypes.c_int, ctypes.c_void_p
    lib.add_model.argtypes = [size, ctypes.c_char_p, real, real, ctypes.c_double]
    lib.run.argtypes = [size, whole, real, pointer, real, long, whole, whole, real, pointer, ctypes.c_long, pointer, size]
    return lib


def setup():
    """Loads his two scenes: model 0 has the 16 mm pen, model 1 the 17.6 mm pen."""
    if _state:
        return _state
    fetch()
    lib = _library()
    with np.load(ORIGINAL / "scene.npz") as scene, tempfile.TemporaryDirectory() as folder:
        still, moving, speed = scene["static"].astype(float), scene["dynamic"].astype(float), scene["speed"].item()
        for i, key in enumerate(("mjb", "mjb_thick")):
            path = Path(folder) / f"{key}.mjb"
            path.write_bytes(scene[key].tobytes())
            assert lib.add_model(i, str(path).encode(), still, moving, speed)
        model = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": scene["mjb"].tobytes()})
    spec = spec_from_file_location("official_eval", ORIGINAL / "eval.py")
    official = module_from_spec(spec)
    spec.loader.exec_module(official)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    palm, origin = data.xmat[1].reshape(3, 3).copy(), data.xpos[1].copy()
    _state.update(lib=lib, model=model, data=data, official=official, palm=palm, origin=origin)
    return _state


def axis(quat):
    """Direction of the pen in the world."""
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), -1)


def official_drops(seeds):
    """Start states and camera readings of his evaluator for these seeds."""
    s = setup()
    starts, eyes = [], []
    for seed in seeds:
        eyes.append(s["official"].drop(s["model"], s["data"], int(seed)))
        starts.append(s["data"].qpos.copy())
    return np.array(starts), np.array(eyes)


def random_drops(n, rng, wider=1.0):
    """Practice drops with the distribution and camera noise of his evaluator, or a wider one."""
    s = setup()
    height = 0.5 + rng.uniform(-0.15, 0.15, n) * (1 + (wider - 1) * 0.4)
    place = np.stack((rng.uniform(-0.015, 0.015, n) * wider - 0.1, rng.uniform(-0.015, 0.015, n) * wider, height), 1)
    yaw, pitch = rng.uniform(-np.pi, np.pi, n) / 2, -np.radians(rng.uniform(-10, 10, n) * wider) / 2
    u, v, x, z = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    start = np.zeros((n, 29))
    start[:, 22:25], start[:, 25:] = place, np.stack((u * x, -v * z, u * z, v * x), 1)

    def turned(vector, most):
        k = rng.normal(size=(n, 3))
        k /= np.linalg.norm(k, axis=1)[:, None]
        t = rng.uniform(-most, most, n)[:, None]
        return vector * np.cos(t) + np.cross(k, vector) * np.sin(t) + k * (k * vector).sum(1)[:, None] * (1 - np.cos(t))

    seen = (place - s["origin"]) @ s["palm"] + rng.uniform(-0.008, 0.008, (n, 3)) + rng.uniform(-0.002, 0.002, (n, 3))
    direction = turned(turned(axis(start[:, 25:]) @ s["palm"], 0.05), 0.015)
    return start, np.concatenate((np.tanh(seen * 4) * 0.25, direction), 1)


def rollout(start, plans, ticks, thick=0, speed=None, trace=0, final=False):
    """plans[k] is the table of joint targets for drop k (rows of 22, 20 ms each). Returns an array with the
    seconds before each pen falls and its turns, then the pen's path and the final states if asked for."""
    lib, n = setup()["lib"], len(start)
    seen, tables, first, rows, total = {}, [], [], [], 0
    for plan in plans:
        if id(plan) not in seen:
            seen[id(plan)] = total
            tables.append(np.asarray(plan, float))
            total += len(plan)
        first.append(seen[id(plan)])
        rows.append(len(plan))

    def whole(v):
        return np.ascontiguousarray(np.broadcast_to(np.asarray(v, np.int32), n))

    out = np.zeros((n, 2))
    path = np.zeros((n, trace, 7)) if trace else None
    end = np.zeros((n, 57)) if final else None
    speed = None if speed is None else np.ascontiguousarray(speed, float)
    speed_at, path_at, end_at = (None if v is None else v.ctypes.data for v in (speed, path, end))
    targets, start = np.ascontiguousarray(np.concatenate(tables)), np.ascontiguousarray(start, float)
    first, rows = np.array(first, np.int64), np.array(rows, np.int32)
    lib.run(n, whole(thick), start, speed_at, targets, first, rows, whole(ticks), out, path_at, trace, end_at, THREADS)
    extras = [v for v in (path, end) if v is not None]
    return (out, *extras) if extras else out
