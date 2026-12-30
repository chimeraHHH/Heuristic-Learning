"""What the model is told: the task, the old program, the hand, and what the camera recorded."""

import json
import re

import mujoco
import numpy as np

from original_loop import LOOP
from pen_sim import CONTROL_HZ, JOINTS, PenSim

SYSTEM = (
    "You write real-time control programs for a robot hand. You cannot run anything yourself: every "
    "program you send is run for you, and you get the measurements back."
)

TASK = """\
A robot hand has to catch a falling pen and keep it turning on its fingers for 60 seconds. The program \
below did this well until something changed: the pen, the surfaces, a disturbance, the camera or something \
else. We do not know what. Rewrite the program so that it works again. You may change anything about it, \
including its structure.

A drop passes if the hand touches the pen, the pen does not reach the floor within 60 s, and it turns at \
least 10 times in total. Before the change the old program passed {passed_before} drops, now it passes \
{passed_now}.

# Interface

A program is one Python file that imports nothing but math and numpy. It defines play(eye), which is called \
when the pen is released and returns a function step(tick, eye, joints). step is called every 20 ms with \
tick = 0, 1, 2, ... and returns the next 22 joint targets in radians. Position controllers in the hand \
follow the targets.

eye holds six numbers from a camera, in the frame of the palm:
- np.arctanh(4 * eye[:3]) / 4 is the centre of the pen in metres. x points to the thumb side, y to the \
fingertips and z up, out of the palm. The palm faces up, the fingers point 10 degrees below horizontal.
- eye[3:] is the unit vector along the pen. In all tables below, yaw = atan2(eye[4], eye[3]) and \
tilt = asin(eye[5]).
Every drop has a constant camera error of up to 8 mm and 3 degrees, and every reading adds up to 2 mm and \
1 degree. joints holds the 22 measured joint angles. There are no touch sensors.

The pen is 230 mm long, 16 mm thick and weighs 35 g, unless that is what changed. It is released 25 to 55 cm \
above the palm, pointing anywhere, and reaches the hand after about 0.2 to 0.35 s.

# The old program

```python
{old_program}
```
LOOP is an array of shape (48, 22). It is already defined in your program too: use it, do not copy its \
numbers. It holds 8 hand poses for 6 rows (120 ms) each. In one pass of the loop, 0.96 s, the pen makes half \
a turn, and yaw decreases. Many targets in LOOP lie beyond the range of the joint on purpose: the joint \
then moves faster and presses harder. So do not clip targets to the ranges.

The 8 poses, one column each, in radians:
{poses}

# The hand

Range of each joint, and how far its fingertip pad moves for +0.1 rad, at the average pose of LOOP:
{joints}

Centre of the fingertip pads in each pose if the joints reach their targets, in mm:
{pads}

# Recordings of the old program

Before the change:
{recorded_before}

Now:
{recorded_now}

# How your program is tested

It runs on {drops} drops in the changed situation, and you get the same kind of recordings back. Named \
floats that step() puts into a module-level dict SHOW appear in them, as "row" does above.

Put the numbers you are unsure about into a module-level dict P = {{"name": value}}, and give their limits in \
RANGES = {{"name": (low, high)}}. A value can also be a list, then the limits hold for every element. Read P \
inside play() or step(). While you write, an optimiser (CMA-ES) improves the numbers in P of the best program \
so far, on other drops, for how long the pen stays up while it turns. Its first steps are about 7 % of each \
range, and it can find the sign of a gain if the limits allow both signs.

The optimiser has already started with the old program. There P holds 46 numbers: an offset (-0.2 to 0.2 rad) \
and a swing factor (0.5 to 1.5, around the mean of LOOP) for every joint, the tempo (0.75 to 1.25) and a shift \
of the start row (-24 to 24). You will see how far that gets. Your program should do what these numbers \
cannot do, and it may contain the same numbers too.

# Your reply

First at most five short lines: what you think has changed, and what your program does about it. Then the \
complete program in one ```python block. The clock runs while you think: there are {minutes:g} minutes for \
everything, so send a first version soon and improve it with the measurements."""

NEXT = """\
{news}

All programs so far, with the mean time the pen stays up while it turns:
{history}
The best one is {best}.

{elapsed:.1f} of {minutes:g} minutes are used. The best program and its tuned numbers are kept, so do not \
send them again. If you see something that should do better than more tuning, send the next version in the \
same form: at most five short lines, then the complete program, starting from the tuned numbers where it \
uses the same ones. If not, reply with the single word KEEP. Then the optimiser goes on, and you get its next \
result in about a minute."""


def task(old_program, before, now, minutes):
    """The first message. before and now are recorded drops of the old program."""
    code = old_program.read_text().split('"""')[2].replace("from original_loop import LOOP\n\n", "").strip()
    return TASK.format(
        old_program=code,
        passed_before=f"{passes(before)} of {len(before)}",
        passed_now=f"{passes(now)} of {len(now)}",
        recorded_before=describe(before),
        recorded_now=describe(now),
        drops=len(now),
        minutes=minutes,
        **describe_hand(),
    )


def program_news(program, drops, details):
    """What the model is told about a program that has been scored."""
    title = f"{program.name}, P = {json.dumps(program.numbers)}:" if program.numbers else f"{program.name}:"
    return f"{title}\n{describe(drops) if details else 'not better than the best so far'}\n\n"


def next_message(news, programs, best, elapsed, minutes):
    """Every message after the first one."""
    lines = [f"{p.name}: {p.passed} of {p.of} pass, {p.uptime:.0f} s" for p in programs]
    history = "\n".join(lines)
    return NEXT.format(news=news.strip(), history=history, best=best.name, elapsed=elapsed, minutes=minutes)


def passes(drops):
    return sum(result.passed for result, *_ in drops)


def pen_motion(readings):
    """Camera readings as x, y, z in mm, and yaw (without jumps) and tilt in degrees."""
    position = 250 * np.arctanh(np.clip(4 * readings[:, :3], -0.999999, 0.999999))
    yaw = np.degrees(np.unwrap(np.arctan2(readings[:, 4], readings[:, 3])))
    return np.column_stack((position, yaw, np.degrees(np.arcsin(np.clip(readings[:, 5], -1, 1)))))


def describe(drops):
    """How the drops ended, where the pen is while it turns, and example falls, as text."""
    fell = sorted((d for d in drops if d[0].fell_at is not None), key=lambda d: d[0].fell_at)
    lines = [f"{passes(drops)} of {len(drops)} drops pass, the pen reaches the floor in {len(fell)}."]
    if fell:
        lines[0] += " Seconds until the floor: " + " ".join(f"{d[0].fell_at:.1f}" for d in fell)
    lines += steady_motion(drops)
    examples = [fell[int(len(fell) * q)] for q in (0.25, 0.5, 0.75)] if len(fell) >= 4 else fell
    if examples:
        lines.append("First readings of two drops that end in a fall:")
        lines += [trace(d, [0, 1, 2, *range(4, 25, 4)]) for d in examples[:2]]
        lines.append("Last 2 s of three drops that end in a fall:")
        lines += [trace(d, range(max(0, len(d[1]) - 100), len(d[1]), 5)) for d in examples]
    return "\n".join(lines)


def steady_motion(drops):
    """Position of the pen by its direction, from 1 s after release to 0.5 s before the end."""
    steady, speed = [], []
    for _, readings, shown in drops:
        motion = pen_motion(readings)[CONTROL_HZ : -CONTROL_HZ // 2]
        if len(motion) > CONTROL_HZ // 2:
            row = [values.get("row", np.nan) for values in shown[CONTROL_HZ : -CONTROL_HZ // 2]]
            steady.append(np.column_stack((motion, row)))
            speed.append((motion[0, 3] - motion[-1, 3]) / 360 / (len(motion) - 1) * CONTROL_HZ * 60)
    if not steady:
        return []
    table = np.concatenate(steady)
    has_row = np.isfinite(table[:, 5]).all()
    # The pen looks the same after half a turn, so yaw is folded to 0-180 and tilt follows.
    table[table[:, 3] % 360 >= 180, 4] *= -1
    lines = [
        f"Turning speed {np.median(speed):.0f} turns per minute (median drop). Position of the pen by its "
        "direction, mean and standard deviation, from 1 s after release to 0.5 s before the end:",
        "yaw (mod 180)  x mm      y mm      z mm      tilt deg" + ("  LOOP row" if has_row else ""),
    ]
    for k in range(8):
        part = table[(table[:, 3] % 180 // 22.5).astype(int) == k]
        if len(part) < 10:
            continue
        cells = [f"{part[:, c].mean():4.0f} ±{part[:, c].std():3.0f}" for c in (0, 1, 2, 4)]
        if has_row:
            mean = np.exp(2j * np.pi * part[:, 5] / 48).mean()
            spread = np.sqrt(-2 * np.log(np.clip(abs(mean), 1e-9, 1))) * 48 / 2 / np.pi
            cells.append(f"{np.angle(mean) * 48 / 2 / np.pi % 48:4.0f} ±{spread:3.0f}")
        lines.append(f"{22.5 * k:5.0f}-{22.5 * (k + 1):<5.0f}  " + "  ".join(cells))
    return lines


def trace(drop, ticks):
    """A few moments of one drop as a table."""
    _, readings, shown = drop
    motion = pen_motion(readings)
    motion[:, 3] -= 360 * round(motion[ticks[0], 3] / 360)
    ticks = [tick for tick in ticks if tick < len(motion)]
    names = list(dict.fromkeys(name for tick in ticks for name in shown[tick]))
    lines = ["  t s    x    y    z   yaw  tilt" + "".join(f" {name:>6}" for name in names)]
    for tick in ticks:
        x, y, z, yaw, tilt = motion[tick]
        values = "".join(f" {shown[tick].get(name, np.nan):{max(6, len(name))}.3g}" for name in names)
        lines.append(f"{tick / CONTROL_HZ:5.2f} {x:4.0f} {y:4.0f} {z:4.0f} {yaw:5.0f} {tilt:5.0f}" + values)
    return "\n".join(lines)


def describe_hand():
    """Joint ranges with their effect on the fingertip, fingertip positions, and the 8 poses, as text."""
    sim = PenSim()
    m, d = sim.model, mujoco.MjData(sim.model)
    names = [m.geom(g).name for g in range(m.ngeom)]
    pads = {name.split("_")[1]: g for g, name in enumerate(names) if re.search("silicone_(roll|yaw)3", name)}

    def positions(angles):
        d.qpos[:JOINTS] = angles
        mujoco.mj_kinematics(m, d)
        palm = d.xmat[sim.palm].reshape(3, 3)
        return {finger: 1000 * (d.geom_xpos[g] - d.xpos[sim.palm]) @ palm for finger, g in pads.items()}

    middle = LOOP.mean(0)
    joints = ["nr joint           low   high   x mm  y mm  z mm"]
    for j in range(JOINTS):
        name = m.joint(j).name.removeprefix("right_").removesuffix("_joint").replace("_finger", "")
        finger = name.split("_")[0]
        x, y, z = positions(middle + 0.1 * (np.arange(JOINTS) == j))[finger] - positions(middle)[finger]
        low, high = m.jnt_range[j]
        joints.append(f"{j:2} {name:14} {low:5.2f} {high:6.2f}  {x:5.1f} {y:5.1f} {z:5.1f}")
    places = ["pose " + "".join(f"{finger:>16}" for finger in pads)]
    for pose in range(8):
        cells = (f"{x:6.0f}{y:5.0f}{z:5.0f}" for x, y, z in positions(LOOP[6 * pose]).values())
        places.append(f"{pose:4} " + "".join(cells))
    poses = ["nr pose 0 ... pose 7"]
    poses += [f"{j:2} " + " ".join(f"{angle:5.2f}" for angle in LOOP[::6, j]) for j in range(JOINTS)]
    return dict(joints="\n".join(joints), pads="\n".join(places), poses="\n".join(poses))
