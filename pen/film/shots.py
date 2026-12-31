"""The five shots. picture(t) renders one moment without words, words(writer, t) puts the words on it.

Hands and pens move as recorded from the evaluator's simulation. Only the camera, the light, the letters and the pen's
way into the picture before its release are animated.
"""

from functools import cache

import mujoco
import numpy as np

import hand
from draw import DIM, SOFT, WHITE, fill, glow, settle, smooth, stroke, window
from letters import CYAN, Flight, Page, Table
from record import FIRST_SEED, PROGRAMS, RATE, joint_names, load, results, scene
from stage import GEOM, Camera, Pens, Stage, axis, linear
from table import CATCH, CENTRE, HOLD, LOOP, REACH, SPIN, TICK, column, direction

ORANGE, AMBER, RED = np.array((1.0, 0.40, 0.05)), np.array((1.0, 0.60, 0.10)), np.array((1.0, 0.06, 0.10))  # light
NEW, OLD, LOST = (88, 214, 255), (255, 190, 92), (255, 84, 94)  # words
FADE = 0.4  # seconds in which one shot turns into the next
HALF = 0.115  # half a pen, in metres


@cache
def drops():
    return load()


@cache
def lengths():
    """Bytes of both programs."""
    return [path.stat().st_size for path in PROGRAMS]


def between(tracks, times):
    """Hand and pen of every recording at its own time, between two samples."""
    x = np.clip(np.asarray(times, float) * RATE, 0, tracks.shape[1] - 1.001)
    i, j = x.astype(int), np.arange(len(tracks))
    a, p, q = (x - i)[:, None], tracks[j, i].astype(float), tracks[j, i + 1].astype(float)
    q[(p[:, 25:] * q[:, 25:]).sum(1) < 0, 25:] *= -1
    out = p * (1 - a) + q * a
    out[:, 25:] /= np.linalg.norm(out[:, 25:], axis=1, keepdims=True)
    return out


def delays(phase):
    """The shortest start delays, in seconds, with which all loops move in step."""
    return min(((phase - first) % LOOP for first in range(LOOP)), key=np.max) * TICK


class Shot:
    seconds = 0.0

    def __init__(self, width, height, render=True):
        self.size, self.scale = (width, height), height / 1080
        self.prepare()
        if render:
            self.build()

    def prepare(self):
        """What the picture and the words both need."""

    def dark(self):
        return np.zeros((self.size[1], self.size[0], 3), np.float32)

    def note(self, w, extra=("", "")):
        text = [" · ".join(filter(None, both)) for both in zip(("MuJoCo simulation", "MuJoCo 仿真"), extra)]
        w.put(text, 1880, 1046, "medium", 22, DIM, 0.85, "right")


class Grid:
    """Faint lines on the floor, so that lost pens have something to lie on."""

    def __init__(self, xs, ys, points, strength=lambda x, y: np.ones(len(x))):
        along_x, along_y = np.linspace(xs[0], xs[-1], points), np.linspace(ys[0], ys[-1], points)
        lines = [(along_x, np.full(points, y)) for y in ys] + [(np.full(points, x), along_y) for x in xs]
        self.lines = np.array([np.stack((x, y, 0 * x), 1) for x, y in lines])
        self.strength = [strength(x, y) for x, y in lines]

    def draw(self, stage, light, gain, view="film", offset=(0, 0, 0)):
        points = (self.lines + np.array(offset, float)).reshape(-1, 3)
        places, depth, _ = stage.cameras[view].project(points)
        hidden = (stage.hidden(points, view) | (depth < 0.05)).reshape(len(self.lines), -1)
        for line, strength, gone in zip(places.reshape(len(self.lines), -1, 2), self.strength, hidden):
            stroke(light, line, 1.6 * light.shape[0] / 1080, np.array((0.042, 0.176, 0.26)) * gain, strength, gone)


# One hand ----------------------------------------------------------------------------------------------------------


class Hero(Shot):
    """One hand with one pen. The pen's ends glow and leave trails."""

    seed = 845255

    def prepare(self):
        number = self.seed - FIRST_SEED
        self.track, self.way = drops()["q"][1, number].astype(float), int(drops()["direction"][number])
        self.eye = drops()["eyes"][number]

    def build(self):
        self.stage = Stage(*self.size)
        model, where = hand.model(pen=True)
        self.stage.add(model)
        self.stage.spot()
        self.lamps = [self.stage.lamp((0.05, 0.6, 1.0)), self.stage.lamp((1.0, 0.35, 0.04))]
        self.fingers, self.pen = where[0], model.joint("pen").qposadr[0]
        self.pen_body = model.body("pen").id

    def show(self, row, lamps=60.0):
        qpos = self.stage.data.qpos
        qpos[self.fingers], qpos[self.pen : self.pen + 7] = row[:22], row[22:]
        self.stage.update()
        for lamp, side in zip(self.lamps, (1, -1)):
            spot = row[22:25] + side * 0.118 * axis(row[25:])
            lamp.set_transform(spot.astype(np.float32), np.array((0, 0, -1), np.float32))
            lamp.set_intensity(lamps)

    def trails(self, light, t, gain=1.0, length=1.0, points=170):
        """The way of both ends during the last second, smoothed over 28 ms, but exact at the pen itself."""
        times = t - np.linspace(length, 0, points)
        times = times[times >= 0]
        if gain <= 0 or len(times) < 3:
            return
        near = np.arange(max(0, int((t - length) * RATE) - 12), min(len(self.track), int(t * RATE) + 14))
        width = np.maximum(0.0035, 0.028 * np.minimum(1, (t - times) / 0.09))
        weight = np.exp(-0.5 * ((near / RATE - times[:, None]) / width[:, None]) ** 2)
        weight /= weight.sum(1, keepdims=True)
        age = np.clip(1 - (t - times) / length, 0, 1)
        for side, color in ((1, CYAN), (-1, ORANGE)):
            path = weight @ (self.track[near, 22:25] + side * 0.1125 * axis(self.track[near, 25:]))
            places, _, scale = self.stage.cameras["film"].project(path)
            hidden = self.stage.hidden(path, skip=self.pen_body, slack=0.006)
            stroke(light, places, 0.005 * scale * (0.22 + 0.78 * age), color * gain, age**1.5, hidden)
            if not hidden[-1]:
                end = places[-1] + ((-0.01, 0), (0.01, 0))
                stroke(light, end, 0.0136 * scale[-1], (color * 0.9 + 0.25) * gain)


class Hook(Hero):
    """The hand over its own program."""

    seconds, begin = 5.0, 2.04  # begin: where in the recording the shot starts

    def view(self, t):
        near = float(smooth(t, 0.1, 4.2))
        return 140 - 24 * smooth(t, -1, 7), -43 + 6 * near, 1.42 - 0.80 * near, 0.34 * near, 0.085 + 0.05 * near

    def camera(self, t, size):
        azimuth, elevation, distance, shift, height = self.view(t)
        return Camera(size, (-0.10, 0, height), azimuth, elevation, distance, shift=(shift, 0.04))

    def build(self):
        super().build()
        page = Page()
        self.floor = self.stage.thing(GEOM.mjGEOM_PLANE, (*page.half, 0.1))
        self.floor.set_transform(page.middle.astype(np.float32), page.turn.astype(np.float32).ravel())
        self.pages = [self.stage.picture_texture(page.image(page.column(c))) for c in range(8)]

    def picture(self, t):
        now = self.begin + t
        self.show(between(self.track[None], [now])[0])
        # A metal floor without colour shows nothing but the glowing letters.
        self.stage.paint(self.floor, (0, 0, 0), 1.0, 1.0, metallic=1.0, texture=self.pages[column(self.way, now)])
        self.stage.look(self.camera(t, self.size))
        image, light = self.stage.shot(), self.dark()
        self.trails(light, now)
        return glow(image, light)

    def words(self, w, t):
        w.shade(-200, 760, 900 if w.chinese else 980, 1300, 0.80)
        w.shade(1600, 1010, 2100, 1300, 0.75)
        first = ("The code on the floor", "地上这段代码，"), ("is this hand’s whole brain.", "就是这只手的全部大脑。")
        size = lengths()[1]
        second = (f"{size} bytes of Python.", f"{size} 字节 Python，"), ("No neural network.", "没有神经网络。")
        for a, b, (one, two), color in ((-0.4, 2.45, first, WHITE), (2.45, 9, second, NEW)):
            alpha, rise = window(t, a, b, 0.35), 18 * (1 - settle(t, a, a + 0.5))
            w.put(one, 90, 850 + rise, "bold", 84, WHITE, alpha)
            w.put(two, 90, 955 + rise, "bold", 84, color, alpha)
        self.note(w)


class End(Hook):
    """The same scene again. It ends on the first picture of the film, so the film can run in a circle."""

    seconds = 5.2
    begin = Hook.begin + 5 * 2 * LOOP * TICK - seconds

    def view(self, t):
        k = float(smooth(t, 0.3, self.seconds - 0.1))
        return np.array((116, -37, 0.62, 0.62, 0.135)) * (1 - k) + np.array(Hook.view(self, 0)) * k

    def words(self, w, t):
        def alpha(wait):
            return float(smooth(t, 0.15 + wait, 0.55 + wait))

        passed = {name: runs.values() for name, runs in results("new_16mm.csv").items()}
        old, new = (f"{100 * sum(passed[p.name]) / len(passed[p.name]):.1f}%" for p in PROGRAMS)
        count = f"{len(passed['spin.py']):,}"
        w.shade(-300, -300, 860, 700, 0.90)
        w.shade(-300, 700, 960, 1500, 0.93)
        w.put((f"{lengths()[1]} bytes", f"{lengths()[1]} 字节"), 90, 215, "bold", 96, WHITE, alpha(0))
        w.put(("one look", "只看一眼"), 90, 325, "bold", 96, WHITE, alpha(0.22))
        w.put(new, 90, 490, "bold", 150, NEW, alpha(0.44))
        text = f"of {count} new drops keep spinning for 60 s", f"{count} 次新掉落里，转满 60 秒的比例"
        w.put(text, 90, 568, "medium", 40, SOFT, alpha(0.7))
        w.put((f"original: {old}", f"原版：{old}"), 90, 624, "medium", 40, OLD, alpha(0.7))
        w.put("github.com/chimeraHHH/Heuristic-Learning", 90, 800, "semi", 38, WHITE, alpha(1))
        text = "Original program and test: Jiayi Weng · Hand model: Unitree Dex5-S"
        w.put((text, "原版程序与评测：Jiayi Weng · 手的模型：Unitree Dex5-S"), 90, 862, "medium", 28, SOFT, alpha(1))
        text = "MuJoCo simulation, not a real hand", "MuJoCo 仿真，没有上真机"
        w.put(text, 90, 906, "medium", 28, SOFT, alpha(1))


class How(Hero):
    """How the program works: letters are joint angles, columns are poses, four steps."""

    TABLE, POSES, LOOK, CATCH, CENTRE, SPIN = 0.3, 2.2, 5.1, 7.8, 10.2, 12.6  # when each part begins
    EACH = 0.3  # seconds per pose while the hand goes through the table
    seconds = 16.0

    def prepare(self):
        super().prepare()
        self.table, self.poses = Table(self.scale), drops()["poses"]
        self.flight, self.before = Flight(Page(), self.table), Hook.__new__(Hook)

    def build(self):
        super().build()
        names = joint_names()
        self.joints = [self.stage.model.joint(f"hand0_{name}").id for name in names]
        # Which way the program would choose for a pen in every horizontal direction, seen from the palm.
        model, data, _, _ = scene()
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        self.angles = np.radians(np.arange(0, 360, 0.25))
        pens = np.stack((np.cos(self.angles), np.sin(self.angles), 0 * self.angles), 1) @ data.xmat[1].reshape(3, 3)
        self.ways = np.array([direction([0, 0, 0, *pen]) for pen in pens])

    def clock(self, t):
        """Time in the recording: it waits, runs five times slower until the spin begins, then speeds up."""
        steps = 2 * HOLD * TICK
        if t < self.SPIN:
            return max(0.0, t - self.CATCH) / (self.SPIN - self.CATCH) * steps
        u, r = t - self.SPIN, 0.7
        return steps + 0.2 * u + 0.8 * (min(u, r) ** 2 / 2 / r + max(0.0, u - r))

    def reading(self, t):
        """The column that is read at this moment of the film, and for how long already."""
        u = t - self.POSES
        if 0 <= u < 8 * self.EACH:
            return CATCH + int(u / self.EACH), u % self.EACH
        if t < self.CATCH:
            return None, 0.0
        now, age = column(self.way, self.clock(t)), 0.0
        while age < 0.4 and t - age > self.CATCH and column(self.way, self.clock(t - age - 0.01)) == now:
            age += 0.01
        return now, age

    def picture(self, t):
        row = between(self.track[None], [self.clock(t)])[0]
        if t < self.LOOK - 0.1:
            row[:22] = self.poses[int(np.clip((t - self.POSES) * RATE, 0, len(self.poses) - 1))]
            row[24] = 5  # the pen is not there yet
        elif t < self.CATCH:
            row[24] += 0.5 * (1 - settle(t, self.LOOK - 0.1, self.LOOK + 0.5))
        self.show(row, 60.0 if t > self.LOOK else 0.0)
        close = float(smooth(t, self.CATCH, self.CATCH + 1.6))
        far = float(smooth(t, self.LOOK - 0.6, self.LOOK + 0.4)) * (1 - close)
        view = 66 - 5 * smooth(t, 0, self.seconds), -44 - 13 * far - 3 * close, 0.70 + 0.30 * far
        self.stage.look(Camera(self.size, (-0.10, 0, 0.13 + 0.14 * far), *view, shift=(-0.88, -0.10 - 0.13 * far)))
        image, light = self.stage.shot(), self.dark()
        now, age = self.reading(t)
        self.draw_table(image, light, t, now)
        if t < self.flight.LANDED + 0.25:
            camera = self.before.camera(Hook.seconds - FADE + t, self.size)
            gone = float(smooth(t, self.flight.LANDED, self.flight.LANDED + 0.25))
            self.flight.draw(image, light, t, camera, 1 - gone)
        if now is not None:
            self.threads(light, now, age)
        self.dial(light, t)
        if t > self.SPIN:
            spun = self.clock(t) - 2 * HOLD * TICK
            self.trails(light, self.clock(t), float(smooth(t, self.SPIN, self.SPIN + 0.6)), min(1.0, spun + 0.02))
        return glow(image, light, ((3, 0.9), (11, 0.6), (35, 0.35), (90, 0.2)))

    def draw_table(self, image, light, t, now):
        shown = np.full(32, smooth(t, self.flight.LANDED - 0.2, self.flight.LANDED))
        active, chosen = {} if now is None else {now: 1.0}, {}
        found = float(smooth(t, self.LOOK + 1.3, self.LOOK + 1.7))
        if t < self.CENTRE:
            chosen[CATCH + self.way] = found
        if t < self.SPIN:
            chosen[CENTRE + self.way], chosen[REACH + self.way] = found, found / 2
        if t > self.CATCH and now >= 8:
            active[REACH + self.way] = 0.35
        self.table.draw(image, light, shown, active, chosen)

    def threads(self, light, now, age):
        """From each letter of the column to its joint; a pulse runs along when the column changes."""
        joints = self.stage.cameras["film"].project(self.stage.data.xanchor[self.joints])[0]
        edge, pulse, u = (self.table.X - 14) * self.scale, age / 0.16, np.linspace(0, 1, 40)
        for r, joint in enumerate(joints):
            y = self.table.middle(r) * self.scale
            stroke(light, ((edge, y), (self.table.left(now) * self.scale, y)), 1.4 * self.scale, CYAN * 0.16)
            bend = np.array(((edge, y), (edge - 170 * self.scale, y), joint + np.array((150, -10)) * self.scale, joint))
            weight = np.stack(((1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u**2, u**3), 1)
            stroke(light, weight @ bend, 1.5 * self.scale, CYAN * 0.20)
            if pulse < 1.35:
                color = np.array((0.32, 0.77, 0.90))
                stroke(light, weight @ bend, 2.6 * self.scale, color, np.exp(-(((u - pulse) / 0.13) ** 2)))
            flash = 0.6 * np.exp(-max(0.0, age - 0.12) / 0.12) if age > 0.10 else 0.0
            stroke(light, joint + ((-0.01, 0), (0.01, 0)), 7 * self.scale, CYAN * (0.35 + flash))

    def dial(self, light, t):
        """The eight directions around the pen. Each covers two opposite parts of the circle."""
        alpha = float(smooth(t, self.LOOK + 0.5, self.LOOK + 1) * (1 - smooth(t, self.CATCH, self.CATCH + 0.4)))
        if alpha <= 0:
            return
        grow, found = settle(t, self.LOOK + 0.5, self.LOOK + 1.1), float(smooth(t, self.LOOK + 1.2, self.LOOK + 1.5))
        pen, camera = self.track[0, 22:25], self.stage.cameras["film"]
        way = axis(self.track[0, 25:])

        def around(radius, angle):
            angle = np.atleast_1d(angle)
            return camera.project(pen + radius * np.stack((np.cos(angle), np.sin(angle), 0 * angle), 1))[0]

        edges = np.flatnonzero(self.ways != np.roll(self.ways, 1))
        for a, b in zip(edges, np.r_[edges[1:], edges[0] + len(self.ways)]):
            angle = self.angles[a] + np.linspace(np.radians(1.1), np.radians((b - a) * 0.25 - 1.1), 14)
            mine = self.ways[a] == self.way
            outer = 0.124 + 0.013 * grow + 0.006 * found * mine
            corners = np.concatenate((around(0.124, angle), around(outer, angle)[::-1]))
            fill(light, corners, CYAN * alpha * (0.13 + 0.75 * found * mine))
        for side in (0, np.pi):
            angle = np.arctan2(way[1], way[0]) + side
            mark = np.concatenate((around(0.118, angle), around(0.150, angle)))
            stroke(light, mark, 3 * self.scale, np.full(3, 0.8 * alpha * found))
        u = (t - self.LOOK - 0.55) / 0.6
        if 0 < u < 1:  # the one look: a line of light runs along the pen
            across = np.cross(way, camera.forward)
            across *= 0.02 / np.linalg.norm(across)
            middle = pen + way * HALF * (2 * u - 1)
            ends = camera.project(np.stack((middle - across, middle + across)))[0]
            stroke(light, ends, 4 * self.scale, np.array((0.6, 0.95, 1.0)) * np.sin(np.pi * u) ** 0.5)

    def words(self, w, t):
        now = self.reading(t)[0]
        blocks = ("spin", "转笔", SPIN), ("catch", "接住", CATCH), ("reach", "伸手", REACH), ("centre", "摆正", CENTRE)
        for i, (*name, first) in enumerate(blocks):
            lit = now is not None and first <= now < first + 8
            middle, alpha = self.table.left(first) + 4 * self.table.WIDE, smooth(t, 0.9 + 0.17 * i, 1.3 + 0.17 * i)
            w.put(name, middle, self.table.Y - 26, "semi", 27, NEW if lit else DIM, float(alpha), "middle")
        parts = (
            (self.TABLE, "", ("The code is mostly a table", "代码的大部分是一张表"),
             ("704 characters in 22 rows, one row per joint", "704 个字符，22 行对应 22 个关节")),
            (self.POSES, "", ("1 character = 1 joint angle", "一个字符 = 一个关节角度"),
             ("1 column = 1 pose of the whole hand", "一列 = 一个完整手势")),
            (self.LOOK, "1", ("Look once", "只看一眼"),
             ("Six numbers: where the pen is, which way it points.", "6 个数：笔在哪里、朝哪个方向"),
             ("The direction picks the columns. It never looks again.", "方向决定用哪几列，之后再也不看")),
            (self.CATCH, "2", ("Catch", "接住"),
             ("One pose, held for 0.48 s.", "一个手势，保持 0.48 秒"),
             ("The fingers reach toward where the pen was seen.", "看到笔偏哪边，手指就往哪边多伸一点")),
            (self.CENTRE, "3", ("Centre", "摆正"),
             ("A second pose moves the pen", "换一个手势，把笔挪到"),
             ("to where the spin can take over.", "能开始转的位置")),
            (self.SPIN, "4", ("Spin", "转起来"),
             ("The same 8 poses again and again:", "同样 8 个手势一直重复，"),
             ("half a turn every 0.96 s.", "每 0.96 秒转半圈")),
        )  # fmt: skip
        for i, (start, number, title, *lines) in enumerate(parts):
            end = parts[i + 1][0] if i + 1 < len(parts) else 99
            alpha, rise, x = window(t, start, end, 0.28), 14 * (1 - settle(t, start, start + 0.45)), 80
            if number:
                w.put(number, x, 118 + rise, "bold", 66, NEW, alpha)
                x += w.length(number, "bold", 66) + 26
            w.put(title, x, 118 + rise, "bold", 66, WHITE, alpha)
            for j, line in enumerate(lines):
                w.put(line, 80, 180 + 50 * j + rise, "medium", 37, SOFT, alpha)
        call = "play([" + ", ".join(f"{v:.2f}" for v in self.eye) + "])"
        typed = call[: int(len(call) * smooth(t, self.LOOK + 0.7, self.LOOK + 1.3))]
        if typed:
            w.put(typed, self.table.X, 1014, "mono", 31, NEW, window(t, self.LOOK + 0.7, self.CATCH + 0.1, 0.25))
        slow = self.CATCH < t < self.SPIN + 0.2
        self.note(w, ("5x slow motion", "慢放 5 倍") if slow else ("", ""))


# Many drops --------------------------------------------------------------------------------------------------------


class Crowd(Shot):
    """All public drops with the pen in one direction, drawn on one hand for each program."""

    seconds, START, SLOW, CATCHING = 10.0, 1.5, 4.5, 1.35  # the first 1.35 s of each drop run 4.5 times slower
    COLORS = linear(255, 196, 92), linear(45, 205, 255), linear(255, 30, 44)

    def prepare(self):
        data = drops()
        lost = data["direction"][data["down"][0] < np.inf]
        self.way = np.bincount(lost).argmax()  # the direction in which the original loses most pens
        chosen = np.flatnonzero(data["direction"] == self.way)
        self.tracks, self.down = data["q"][:, chosen], data["down"][:, chosen]
        # The original's drops start up to 0.2 s apart, so that all its hands make the same movement.
        self.late = np.stack((delays(data["phase"][0, chosen]), np.zeros(len(chosen))))

    def build(self):
        self.offsets, count = np.array(((0.0, 0, 0), (0, 3, 0))), self.tracks.shape[1]
        self.stage = Stage(*self.size)
        model, self.where = hand.model(self.offsets)
        self.stage.add(model)
        for offset in self.offsets:
            self.stage.spot(offset, 9000, 22)
        self.pens = [Pens(self.stage, count) for _ in range(2)]
        lines = np.arange(-6, 7) * 0.1
        self.grid = Grid(lines - 0.10, lines, 41, lambda x, y: np.exp(-((np.hypot(x + 0.10, y) / 0.36) ** 2)))

    def clock(self, t):
        u, slow = t - self.START, self.CATCHING * self.SLOW
        return max(0.0, u) / self.SLOW if u < slow else self.CATCHING + u - slow

    def times(self, t):
        return np.maximum(0, self.clock(t) - self.late)

    def picture(self, t):
        times = self.times(t)
        rows, lost = [between(*pair) for pair in zip(self.tracks, times)], self.down <= times
        near, turn = float(smooth(t, self.START + 0.2, self.START + 2.8)), float(smooth(t, 5, 10))
        for k, view in enumerate(("left", "right")):
            # Hands of one program differ by 0.01 to 0.04 rad here: one hand can stand for all.
            self.stage.data.qpos[self.where[k]] = rows[k][~lost[k], :22].mean(0)
            look = self.offsets[k] + (-0.10, 0, 0.345 - 0.205 * near)
            angle = 66 - 10 * turn, -13 - 37 * near, 2.15 - 1.29 * near
            self.stage.look(Camera(self.size, look, *angle, (0, -0.10 + 0.07 * near), (k / 2, 0.5)), view)
            for j, row in enumerate(rows[k]):
                color = self.COLORS[2 if lost[k, j] else k]
                self.pens[k].show(j, row[22:25] + self.offsets[k], axis(row[25:]), color, 0.34, 0.10)
        self.stage.update()
        image, light = self.stage.shot(), self.dark()
        for k, view in enumerate(("left", "right")):
            side = self.beams(rows[k], lost[k], k, view)
            self.grid.draw(self.stage, side, 1.0, view, self.offsets[k])
            half = slice(k * self.size[0] // 2, (k + 1) * self.size[0] // 2)
            light[:, half] += side[:, half]
        middle, wide = self.size[0] // 2, max(1, int(self.scale))
        image[:, middle - wide : middle + wide] = 46, 56, 70
        return glow(image, light)

    def beams(self, rows, lost, k, view, points=30):
        """A thin line of light in every pen: where many pens lie on each other it gets bright."""
        along = np.linspace(-HALF, HALF, points)[None, :, None] * axis(rows[:, 25:])[:, None]
        spots = (rows[:, None, 22:25] + self.offsets[k] + along).reshape(-1, 3)
        places, _, scale = self.stage.cameras[view].project(spots)
        hidden, light = self.stage.hidden(spots, view, slack=0.009).reshape(-1, points), self.dark()
        for j, (line, width) in enumerate(zip(places.reshape(-1, points, 2), scale.reshape(-1, points))):
            stroke(light, line, 0.005 * width, 0.10 * (RED if lost[j] else (AMBER, CYAN)[k]), None, hidden[j])
        return light

    def words(self, w, t):
        count, clock = self.tracks.shape[1], self.clock(t)
        held, alpha = (self.down > self.times(t)).sum(1), float(smooth(t, 0.1, 0.5))
        w.shade(-300, -300, 2300, 215, 0.86)
        title = f"The same {count} drops, all drawn on one hand", f"同样 {count} 次掉落，全部叠在一只手上"
        w.put(title, 960, 92, "bold", 56, WHITE, alpha, "middle")
        names = ("Original", "原版"), ("New", "改进版")
        for k, x in enumerate((480, 1440)):
            color = (OLD, NEW)[k]
            name = f"{names[k][0]}, {lengths()[k]} bytes", f"{names[k][1]} {lengths()[k]} 字节"
            w.put(name, x, 190, "bold", 46, color, alpha, "middle")
            tail = f" of {count} off the floor", f" / {count} 支没落地"
            shown, number = float(smooth(t, self.START - 0.4, self.START)), str(held[k])
            left = x - (w.length(number, "bold", 104) + w.length(tail, "semi", 38)) / 2
            w.put(number, left, 1000, "bold", 104, color if held[k] == count else LOST, shown)
            w.put(tail, left + w.length(number, "bold", 104), 1000, "semi", 38, SOFT, shown)
        text = "starts spinning while the pen still falls", "笔还在掉，手已经开始转"
        w.put(text, 480, 240, "medium", 32, SOFT, alpha, "middle")
        now = min(2, int(clock / (HOLD * TICK))) if t >= self.START else -1
        steps, arrow = (("catch", "接住"), ("centre", "摆正"), ("spin", "转")), "  →  "
        x = 1440 - sum(w.length(step, "semi", 34) for step in steps) / 2 - w.length(arrow, "semi", 34)
        for i, step in enumerate(steps):
            w.put(step, x, 240, "semi", 34, NEW if i == now else DIM, alpha)
            x += w.length(step, "semi", 34)
            if i < 2:
                w.put(arrow, x, 240, "semi", 34, (90, 105, 125), alpha)
                x += w.length(arrow, "semi", 34)
        text = f"All {count} public drops with the pen in this direction, the hardest one for the original"
        text = text, f"公开测试中，笔朝这个方向的全部 {count} 次（原版最难的方向）"
        w.put(text, 40, 1046, "medium", 22, DIM, alpha * 0.9)
        slow = self.START < t < self.START + self.CATCHING * self.SLOW
        self.note(w, ("4.5x slow motion", "慢放 4.5 倍") if slow else ("", ""))


class Field(Shot):
    """All 128 public drops at the same time, first with the original, then with the new program."""

    HALF, WAIT, FAST, SPEED = 3.8, 0.3, 1.75, 5  # one program's part, start of the drops, then five times faster
    seconds = 2 * HALF
    SPACE = 0.36

    def prepare(self):
        data = drops()
        self.tracks, self.down = data["q"], data["down"]
        self.late = np.stack([delays(phase) for phase in data["phase"]])
        self.passed = [sum(results("public_16mm.csv")[path.name].values()) for path in PROGRAMS]

    def build(self):
        self.offsets = np.array([(i // 16 * self.SPACE, (i % 16 - 7.5) * self.SPACE, 0) for i in range(128)])
        self.stage = Stage(*self.size)
        model, self.where = hand.model(self.offsets, "light")
        self.stage.add(model)
        self.pens = Pens(self.stage, 128)
        self.grid = Grid((np.arange(9) - 0.5) * self.SPACE - 0.09, (np.arange(17) - 8) * self.SPACE, 65)

    def times(self, t):
        """Which program is on, for how long, and the time of each of its drops."""
        k = int(t >= self.HALF)
        u, r = t - k * self.HALF, 0.8
        fast = max(0.0, u - self.FAST)
        clock = u - self.WAIT + (self.SPEED - 1) * (min(fast, r) ** 2 / 2 / r + max(0.0, fast - r))
        return k, u, np.maximum(0, clock - self.late[k])

    def picture(self, t):
        k, u, times = self.times(t)
        rows, lost = between(self.tracks[k], times), self.down[k] <= times
        self.stage.data.qpos[self.where] = rows[:, :22]
        self.stage.update()
        middle, way = rows[:, 22:25] + self.offsets, axis(rows[:, 25:])
        for j in range(128):
            self.pens.show(j, middle[j], way[j], Crowd.COLORS[2 if lost[j] else k], 1.0, 0.06)
        up = float(smooth(u, 0.15, 3.1))
        angle = 158 + 22 * up, -12 - 31 * up, 2.3 + 5.25 * up
        self.stage.look(Camera(self.size, (1.02 + 0.12 * up, 0, 0.22 - 0.22 * up), *angle, (0, 0.02 + 0.16 * up)))
        image, light = self.stage.shot(), self.dark()
        self.grid.draw(self.stage, light, 0.8)
        camera = self.stage.cameras["film"]
        (a, near_a, scale), (b, near_b, _) = (camera.project(middle + side * HALF * way) for side in (1, -1))
        for j in np.flatnonzero(np.minimum(near_a, near_b) > 0.1):
            color = RED * 0.85 if lost[j] else (AMBER, CYAN)[k] * 0.55
            stroke(light, (a[j], b[j]), 0.0055 * scale[j], color)
        return glow(image, light, ((3, 0.9), (11, 0.6), (35, 0.35)))

    def words(self, w, t):
        k, u, _ = self.times(t)
        end = 99 if k else self.HALF + 0.3
        alpha, later, color = window(u, 0, end, 0.25), window(u, 1.7, end, 0.3), (OLD, NEW)[k]
        w.shade(-300, 860, 2300, 1500, 0.85)
        w.put(("New", "改进版") if k else ("Original", "原版"), 80, 940, "bold", 58, color, alpha)
        text = ("The same 128 drops", "还是这 128 次") if k else ("The 128 public test drops", "公开测试的 128 次掉落")
        w.put(text, 80, 1002, "medium", 38, SOFT, alpha)
        tail = " of 128 keep spinning for 60 s", " / 128 转满 60 秒"
        w.put(tail, 1840, 970, "semi", 44, SOFT, later, "right")
        w.put(str(self.passed[k]), 1840 - w.length(tail, "semi", 44), 970, "bold", 150, color, later, "right")
        self.note(w, (f"{self.SPEED}x speed", f"加速 {self.SPEED} 倍") if u > self.FAST + 0.4 else ("", ""))


SHOTS = {"hook": Hook, "how": How, "crowd": Crowd, "field": Field, "end": End}
