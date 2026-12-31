"""Make the comparison video: one hand up close, then the same 128 public drops with both programs.

    python pen/video.py --out pen/compare.mp4

Needs ffmpeg, Pillow and an OpenGL that MuJoCo can use without a screen (MUJOCO_GL=egl is the default here).
The script stops if a pen in the picture fails where the official evaluator says it passed, or the reverse.
"""
import argparse
import os
import subprocess
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from runpy import run_path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from check import ORIGINAL, fetch, score

HERE = Path(__file__).resolve().parent
FPS, WIDTH, HEIGHT = 30, 1920, 1080
BACK, PANEL, INK, SOFT = (14, 17, 22), (27, 32, 40), (236, 240, 245), (150, 160, 172)
GOOD, BAD = (96, 211, 148), (240, 96, 88)
FIRST_SEED, TILES, COLUMNS, TILE = 845230, 128, 12, (78, 82)
LOOK = (-0.09, 0.0, 0.15)
PEN, TIP = (1.0, 0.72, 0.16, 1.0), (0.95, 0.22, 0.2, 1.0)
SCENES = {}


@cache
def font(size, bold=False, mono=False):
    name = "DejaVuSansMono" if mono else "DejaVuSans"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}{'-Bold' if bold else ''}.ttf", size)


def scene():
    if not SCENES:
        with np.load(ORIGINAL / "scene.npz") as data:
            model = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": data["mjb"].tobytes()})
            friction = data["static"], data["dynamic"], data["speed"].item()
            SCENES.update(model=model, data=mujoco.MjData(model), friction=friction)
        model.geom_matid[:], model.geom_rgba[:, :3] = -1, (0.72, 0.76, 0.82)  # colours only, the physics stays
        model.geom_rgba[model.body_geomadr[model.nbody - 1]] = PEN
        model.geom_rgba[model.geom_bodyid == 0, 3] = 0
        model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:], model.vis.headlight.specular[:] = 0.42, 0.62, 0.1
        model.vis.global_.offwidth = model.vis.global_.offheight = 2000
        SCENES["drop"] = run_path(str(ORIGINAL / "eval.py"))["drop"]
    return SCENES["model"], SCENES["data"]


def record(job):
    """Positions of hand and pen at the given times, and when the pen fell (inf if it did not)."""
    program, seed, times = job
    model, data = scene()
    still, moving, speed = SCENES["friction"]
    model.dof_frictionloss[:22] = still
    intro, loop = run_path(str(program))["play"](SCENES["drop"](model, data, seed))
    pen = model.body_geomadr[model.nbody - 1]
    radius, half = model.geom_size[pen, :2]
    out, k, down = np.zeros((len(times), 29), np.float32), 0, np.inf
    for step in range(int(times[-1] * 200) + 2):
        while k < len(times) and step >= times[k] * 200:
            out[k] = data.qpos
            k += 1
        if k == len(times) or step > 200 * (down + 0.8):
            break
        tick = step // 4
        data.ctrl[::2] = intro[tick] if tick < len(intro) else loop[(tick - len(intro)) % len(loop)]
        model.dof_frictionloss[:22] = moving + (still - moving) * np.exp(-((data.qvel[:22] / speed) ** 2))
        mujoco.mj_step(model, data)
        w, x, y, z = data.qpos[25:29]
        tilt = 2 * (x * z - w * y)
        if down == np.inf and data.qpos[24] - radius * max(0, 1 - tilt * tilt) ** 0.5 - half * abs(tilt) <= 0:
            down = step / 200
    out[k:] = data.qpos
    return out, down


def picture(position, size, distance):
    """The hand and the pen at one moment, with one end of the pen marked red."""
    model, data = scene()
    if size not in SCENES:
        camera = mujoco.MjvCamera()
        camera.lookat[:], camera.azimuth, camera.elevation, camera.distance = LOOK, 27, -56, distance
        SCENES[size] = mujoco.Renderer(model, size[1], size[0]), camera
    renderer, camera = SCENES[size]
    data.qpos[:] = position
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_camlight(model, data)
    renderer.update_scene(data, camera)
    pen = model.body_geomadr[model.nbody - 1]
    end = data.geom_xpos[pen] + data.geom_xmat[pen].reshape(3, 3)[:, 2] * model.geom_size[pen, 1]
    ball = renderer.scene.geoms[renderer.scene.ngeom]
    size3 = np.full(3, model.geom_size[pen, 0] * 1.35)
    mujoco.mjv_initGeom(ball, mujoco.mjtGeom.mjGEOM_SPHERE, size3, end, np.eye(3).ravel(), np.array(TIP, np.float32))
    renderer.scene.ngeom += 1
    for flag in (mujoco.mjtRndFlag.mjRND_SKYBOX, mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
        renderer.scene.flags[flag] = 0
    image = renderer.render()
    empty = (image < 3).all(2)
    image[empty] = PANEL
    return Image.fromarray(image)


def close_up(job):
    """First part: the whole program on the left, the hand it controls on the right."""
    position, now, code, small = job
    image = Image.new("RGB", (WIDTH, HEIGHT), BACK)
    draw = ImageDraw.Draw(image)
    draw.text((70, 56), f"Pen spinning in {small} bytes of Python", font=font(46, True), fill=INK)
    draw.text((70, 124), "One look at the falling pen, then no sensors at all. No neural net.", font=font(27), fill=SOFT)
    width = 56
    for i in range(0, len(code), width):
        draw.text((70, 200 + 40 * (i // width)), code[i : i + width], font=font(27, mono=True), fill=INK)
    stages = [("1  catch", 0, 0.48), ("2  centre", 0.48, 0.96), ("3  spin, forever", 0.96, 1e9)]
    x = 70
    for name, begin, end in stages:
        active = begin <= now < end
        draw.text((x, 985), name, font=font(34, active), fill=GOOD if active else SOFT)
        x += 250
    image.paste(picture(position, (840, 840), 0.4), (1020, 120))
    return np.asarray(image)


def wall(job):
    """Second part: two walls of hands."""
    positions, fell, now, labels, speed = job
    image = Image.new("RGB", (WIDTH, HEIGHT), BACK)
    draw = ImageDraw.Draw(image)
    for side, (name, note) in enumerate(labels):
        left = 8 + side * (WIDTH // 2 + 4)
        alive = int((fell[side] > now).sum())
        draw.text((left + 6, 14), name, font=font(34, True), fill=INK)
        draw.text((left + 6, 60), note, font=font(21), fill=SOFT)
        count, colour = f"{alive} / {TILES}", GOOD if alive >= 0.985 * TILES else BAD
        draw.text((left + 940 - draw.textlength(count, font(58, True)), 18), count, font=font(58, True), fill=colour)
        for i in range(TILES):
            tile = picture(positions[side][i], (2 * TILE[0], 2 * TILE[1]), 0.36).resize(TILE, Image.LANCZOS)
            if fell[side][i] <= now:
                tile = Image.blend(tile.convert("L").convert("RGB"), Image.new("RGB", TILE, BAD), 0.55)
            image.paste(tile, (left + i % COLUMNS * (TILE[0] + 1), 104 + i // COLUMNS * (TILE[1] + 2)))
    draw.text((8, 1044), f"Same {TILES} official drops, official MuJoCo evaluator", font=font(24), fill=SOFT)
    clock = f"{now:4.1f} s of 60 s" + (f"   ({speed}x speed)" if speed > 1 else "")
    draw.text((WIDTH - 14 - draw.textlength(clock, font(26, True)), 1042), clock, font=font(26, True), fill=INK)
    return np.asarray(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "compare.mp4")
    parser.add_argument("--program", type=Path, default=HERE / "spin.py")
    parser.add_argument("--seed", type=int, default=FIRST_SEED, help="the drop shown up close")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--still", type=Path, help="also save two frames to this folder")
    args = parser.parse_args()
    fetch()
    original = ORIGINAL / "365b.py"
    code = args.program.read_text(encoding="utf-8")
    times = np.concatenate((np.arange(0, 6, 1 / FPS), np.arange(6, 60, 6 / FPS), [59.99]))
    close = np.arange(0, 7, 1 / FPS)
    seeds = list(range(FIRST_SEED, FIRST_SEED + TILES))
    labels = [
        (f"Original, {original.stat().st_size} bytes", "Jiayi Weng's program"),
        (f"This program, {args.program.stat().st_size} bytes", "catch, centre, then spin"),
    ]
    with Pool(args.jobs) as pool:
        near, _ = record((args.program, args.seed, close))
        both = [pool.map(record, [(p, s, times) for s in seeds], chunksize=2) for p in (original, args.program)]
        paths = [np.array([a for a, _ in rows]) for rows in both]
        fell = [np.array([b for _, b in rows]) for rows in both]
        for program, down in zip((original, args.program), fell):
            official = score(program, seeds, jobs=args.jobs)
            same = [bool(d == np.inf) for d in down] == [official[s][1] for s in seeds]
            assert same, "does not agree with the official evaluator"
        first = [(near[i], t, code, args.program.stat().st_size) for i, t in enumerate(close)]
        second = [([paths[0][:, i], paths[1][:, i]], fell, t, labels, 1 if t < 6 else 6) for i, t in enumerate(times)]
        second += [second[-1]] * (2 * FPS)
        if args.still:
            args.still.mkdir(parents=True, exist_ok=True)
            Image.fromarray(close_up(first[60])).save(args.still / "close_up.png")
            Image.fromarray(wall(second[-1])).save(args.still / "wall.png")
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"]
        command += ["-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
        command += ["-crf", "28", "-preset", "slow", "-movflags", "+faststart", str(args.out)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        for draw, frames in ((close_up, first), (wall, second)):
            for frame in pool.imap(draw, frames, chunksize=2):
                encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise SystemExit("ffmpeg failed")
    print(f"{args.out}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
