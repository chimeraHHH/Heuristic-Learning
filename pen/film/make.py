"""Make the film that explains pen/spin.py, with English and with Chinese words.

    git clone https://github.com/unitreerobotics/unitree_dex5s_pen_spin
    git -C unitree_dex5s_pen_spin checkout c94e1e8496f743f469d14475475166b14923747c
    pip install -r requirements.txt -r pen/film/requirements.txt
    python pen/film/hand.py unitree_dex5s_pen_spin        # the hand's meshes, once
    python pen/film/make.py                               # pen/film.en.mp4, pen/film.zh.mp4 and previews
    python pen/film/make.py --height 540 --fps 12 --out draft
    python pen/film/make.py --still how 9 --lang zh       # one picture

Needs Linux with ffmpeg, xvfb-run, Mesa's OpenGL and the fonts Inter, JetBrains Mono, DejaVu and Noto Sans CJK
(apt install ffmpeg xvfb fonts-inter fonts-jetbrains-mono fonts-dejavu-core fonts-noto-cjk).
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import hand
from draw import Writer, smooth
from record import CACHE, load
from shots import FADE, SHOTS

HERE = Path(__file__).resolve().parent
RAW = ["-f", "rawvideo", "-pix_fmt", "rgb24"]
FFMPEG = ["ffmpeg", "-y", "-loglevel", "error"]


def size(height):
    return height * 16 // 9, height


def encoder(path, height, fps, *options):
    width, height = size(height)
    source = [*FFMPEG, *RAW, "-s", f"{width}x{height}", "-r", str(fps), "-i", "-"]
    return subprocess.Popen([*source, *options, str(path)], stdin=subprocess.PIPE)


def frames(name, fps):
    return round(SHOTS[name].seconds * fps)


def render(name, height, fps, first, last):
    """Pictures first to last of a shot, without words, as a nearly lossless video. Runs in its own process."""
    shot, path = SHOTS[name](*size(height)), part_path(name, height, fps, first)
    out = encoder(path.with_suffix(".tmp.mkv"), height, fps, "-c:v", "libx264rgb", "-preset", "ultrafast", "-qp", "5")
    for i in range(first, last):
        out.stdin.write(shot.picture(i / fps).tobytes())
    out.stdin.close()
    if out.wait():
        raise SystemExit("ffmpeg failed")
    path.with_suffix(".tmp.mkv").rename(path)
    os._exit(0)  # the renderer can crash while Python takes it apart, so leave with the shot still alive


def still(name, height, t, languages, out):
    shot = SHOTS[name](*size(height))
    plain = shot.picture(t)
    for lang in languages:
        image = plain.copy()
        shot.words(Writer(image, lang == "zh"), t)
        Image.fromarray(image).save(out.with_name(f"{out.name}.{lang}.png"))
    os._exit(0)  # as in render()


def part_path(name, height, fps, first):
    return CACHE / f"{height}p{fps}" / f"{name}.{first:05d}.mkv"


def on_screen(*arguments):
    """Run this script again with a screen of its own, and show its messages only if it fails."""
    command = ["xvfb-run", "-a", "-s", "-screen 0 640x480x24 +extension GLX", sys.executable, str(HERE / "make.py")]
    done = subprocess.run([*command, *map(str, arguments)], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(done.stdout[-2000:] + done.stderr[-4000:])


def parts(fps):
    """What has to be rendered, four seconds at a time: (shot, first picture, last picture)."""
    out, length = [], 4 * fps
    for name in SHOTS:
        out += [(name, i, min(i + length, frames(name, fps))) for i in range(0, frames(name, fps), length)]
    return out


def render_all(height, fps, jobs, fresh):
    todo = parts(fps)
    if not fresh:
        todo = [part for part in todo if not part_path(part[0], height, fps, part[1]).exists()]
    (CACHE / f"{height}p{fps}").mkdir(parents=True, exist_ok=True)

    def one(part):
        name, first, last = part
        on_screen("--part", name, first, last, "--height", height, "--fps", fps)
        print(f"rendered {name}, pictures {first} to {last}", flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, todo))


def pictures(name, height, fps, chinese):
    """The pictures of a shot with their words. The words leave before the next shot comes in."""
    shot, i = SHOTS[name](*size(height), render=False), 0
    width, height = size(height)
    for _, first, _ in (part for part in parts(fps) if part[0] == name):
        source = ["-i", str(part_path(name, height, fps, first))]
        video = subprocess.Popen([*FFMPEG, *source, *RAW, "-"], stdout=subprocess.PIPE)
        while len(data := video.stdout.read(width * height * 3)) == width * height * 3:
            t, plain = i / fps, np.frombuffer(data, np.uint8).reshape(height, width, 3)
            image, gone = plain.copy(), float(smooth(t, shot.seconds - FADE - 0.25, shot.seconds - FADE))
            if gone < 1:
                shot.words(Writer(image, chinese), t)
            yield image if gone == 0 else mix(image, plain, gone)
            i += 1
        video.wait()
    assert i == frames(name, fps), f"{name} has {i} pictures"


def mix(a, b, k):
    return (a * (1 - k) + b * k + 0.5).astype(np.uint8)


def join(height, fps, chinese, path, crf):
    """Fade from shot to shot, and at the end back to the very first picture."""
    options = ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-preset", "slow"]
    options += ["-crf", str(crf), "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    out, fade = encoder(path, height, fps, *options, "-movflags", "+faststart"), round(FADE * fps)
    start, tail = None, []
    for name in SHOTS:
        held = []
        for i, image in enumerate(pictures(name, height, fps, chinese)):
            if i < len(tail):
                image = mix(tail[i], image, (i + 1) / (fade + 1))
            start = image if start is None else start
            held.append(image)
            if len(held) > fade:
                out.stdin.write(held.pop(0).tobytes())
        tail = held
    for i, image in enumerate(tail):
        out.stdin.write(mix(image, start, (i + 1) / (fade + 1)).tobytes())
    out.stdin.close()
    if out.wait():
        raise SystemExit("ffmpeg failed")
    preview(path)
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB", flush=True)


def preview(film):
    """The first shot as a small moving picture for the README."""
    look = ["-vf", "fps=20,scale=800:-2:flags=lanczos", "-c:v", "libwebp_anim", "-quality", "55", "-loop", "0"]
    end = str(SHOTS["hook"].seconds - FADE)
    subprocess.run([*FFMPEG, "-t", end, "-i", str(film), *look, str(film.with_suffix(".webp"))], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lang", choices=("en", "zh"), help="only this language")
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument(
        "--crf", type=int, default=26, help="smaller is better and bigger: 26 gives 19 MB, 20 gives 38 MB"
    )
    parser.add_argument("--fresh", action="store_true", help="do not use pictures of an earlier run")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--out", type=Path, default=HERE.parent / "film", help="without .en.mp4 or .zh.mp4")
    parser.add_argument("--still", nargs=2, metavar=("SHOT", "SECONDS"), help="one picture instead of the films")
    parser.add_argument("--part", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    languages = [args.lang] if args.lang else ["en", "zh"]
    if args.part:
        render(args.part[0], args.height, args.fps, *map(int, args.part[1:]))
    if args.still and "DISPLAY" in os.environ:
        still(args.still[0], args.height, float(args.still[1]), languages, args.out)
    hand.parts()
    load()
    if args.still:
        return on_screen(*sys.argv[1:])
    render_all(args.height, args.fps, args.jobs, args.fresh)
    with ThreadPoolExecutor() as pool:
        paths = [(lang, args.out.with_name(f"{args.out.name}.{lang}.mp4")) for lang in languages]
        list(pool.map(lambda p: join(args.height, args.fps, p[0] == "zh", p[1], args.crf), paths))
    return None


if __name__ == "__main__":
    main()
