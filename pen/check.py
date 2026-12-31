"""Score pen-spinning programs with Jiayi Weng's own evaluator, unchanged, on many CPU cores.

    python pen/check.py                                 # spin.py and the 365-byte program, his 128 public drops
    python pen/check.py --thick                         # the same with his 10% thicker pen
    python pen/check.py --seed 2000000 --trials 1024    # drops that nobody has tuned on
    python pen/check.py my_policy.py                    # your own program

The first run downloads his evaluator, scene and programs at a fixed revision and checks their SHA-256.
"""

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent / "original"
REVISION = "bbf62bc062c414a93d293769867ca0a9adfae2ae"
RAW = f"https://raw.githubusercontent.com/Trinkle23897/beating-neural-nets/{REVISION}/unitree/"
LFS = f"https://media.githubusercontent.com/media/Trinkle23897/beating-neural-nets/{REVISION}/unitree/"
FILES = {
    "eval.py": (RAW, "9130a1f182bdc7e12cc4635c536236ebbe925ad14209e1d6a874ff2af6d86205"),
    "365b.py": (RAW, "03f54aafa3c4c2de609832a572a0e46242929403bbbad74af00d6ce09f8cab3b"),
    "365b-thick.py": (RAW, "856e02999b8ace66e52a9cb970f21fcc03d5f7cbc7e811b0c8d4696e3ff6c19e"),
    "scene.npz": (LFS, "04d32013c179d2f3272e0d4bb07e473465a25f9193ab30be94ae449903fd22cc"),
}
LINE = re.compile(r"^(\d+)\s+([\d.]+) effective turns\s+(PASS|FAIL)$", re.M)
# The two lines of his evaluator that --wider changes: start position and yaw/pitch.
DROP = ("[-0.115, -0.015, 0.35], [-0.085, 0.015, 0.65]", "[-180.0, -10.0], [180.0, 10.0]")


def fetch():
    ORIGINAL.mkdir(exist_ok=True)
    for name, (base, digest) in FILES.items():
        path = ORIGINAL / name
        if not path.exists():
            print(f"downloading {name}", file=sys.stderr)
            with urllib.request.urlopen(base + name, timeout=120) as reply:
                data = reply.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise SystemExit(f"{name}: wrong checksum, not saved")
            path.write_bytes(data)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path} is not the pinned version; delete it and run again")


def wider_evaluator(folder, factor):
    """A copy of his evaluator whose drops spread `factor` times as far sideways and in pitch."""
    text = (ORIGINAL / "eval.py").read_text(encoding="utf-8")
    side, pitch = 0.015 * factor, 10.0 * factor
    new = (
        f"[{-0.1 - side}, {-side}, 0.35], [{-0.1 + side}, {side}, 0.65]",
        f"[-180.0, {-pitch}], [180.0, {pitch}]",
    )
    for old, value in zip(DROP, new):
        assert text.count(old) == 1
        text = text.replace(old, value)
    (folder / "eval.py").write_text(text, encoding="utf-8")
    os.symlink(ORIGINAL / "scene.npz", folder / "scene.npz")
    return folder / "eval.py"


def score(program, seeds, thick=False, jobs=None, evaluator=None):
    """{seed: (effective turns, passed)}"""
    evaluator, jobs = evaluator or ORIGINAL / "eval.py", jobs or os.cpu_count() or 1
    size = max(1, min(16, -(-len(seeds) // jobs)))
    parts = [seeds[i : i + size] for i in range(0, len(seeds), size)]

    def part(chunk):
        command = [sys.executable, "-I", str(evaluator), str(Path(program).resolve())]
        command += ["--seed", str(chunk[0]), "--trials", str(len(chunk))] + ["--thick"] * thick
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
        if done.returncode:
            raise SystemExit(done.stderr.strip() or f"{program} failed")
        return {int(seed): (float(turns), word == "PASS") for seed, turns, word in LINE.findall(done.stdout)}

    results = {}
    with ThreadPoolExecutor(jobs) as pool:
        for result in pool.map(part, parts):
            results.update(result)
    if sorted(results) != list(seeds):
        raise SystemExit("the evaluator did not report every seed")
    return results


def interval(passed, n, z=1.96):
    """95% Wilson interval of a pass rate"""
    p, d = passed / n, 1 + z * z / n
    middle, half = (p + z * z / 2 / n) / d, z * (p * (1 - p) / n + z * z / 4 / n / n) ** 0.5 / d
    return max(0.0, middle - half), min(1.0, middle + half)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("programs", nargs="*", type=Path, help="default: spin.py and the original program for this pen")
    parser.add_argument("--seed", type=int, default=845230, help="first seed (default: his 128 public drops)")
    parser.add_argument("--trials", type=int, default=128)
    parser.add_argument("--thick", action="store_true", help="17.6 mm pen instead of 16 mm")
    parser.add_argument("--wider", type=float, default=1.0, metavar="FACTOR", help="widen the drop zone and the pitch range")
    parser.add_argument("--jobs", type=int, default=os.cpu_count(), help="evaluators running at the same time")
    parser.add_argument("--csv", type=Path, help="also save every drop")
    args = parser.parse_args()
    if args.seed < 0 or args.trials < 1 or args.wider <= 0:
        parser.error("--seed must not be negative, --trials and --wider must be positive")
    fetch()
    programs = args.programs or [HERE / "spin.py", ORIGINAL / "365b.py"] + [ORIGINAL / "365b-thick.py"] * args.thick
    seeds = list(range(args.seed, args.seed + args.trials))
    pen = "17.6 mm pen" if args.thick else "16 mm pen"
    print(f"{pen}, seeds {seeds[0]}-{seeds[-1]}" + (f", drops spread {args.wider:g}x" if args.wider != 1 else ""))
    rows = {}
    with tempfile.TemporaryDirectory() as folder:
        evaluator = wider_evaluator(Path(folder), args.wider) if args.wider != 1 else None
        for program in programs:
            rows[program] = result = score(program, seeds, args.thick, args.jobs, evaluator)
            passed = sum(ok for _, ok in result.values())
            low, high = interval(passed, len(seeds))
            size, rate = len(program.read_bytes()), passed / len(seeds)
            text = f"{passed}/{len(seeds)} = {rate:.1%}  (95% interval {low:.1%} to {high:.1%})"
            print(f"  {program.name:14s} {size:5d} bytes  {text}", flush=True)
            failed = [str(seed) for seed, (_, ok) in result.items() if not ok]
            if 0 < len(failed) <= 20:
                print("    failed seeds: " + " ".join(failed))
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8") as file:
            print("program,pen_mm,spread,seed,turns,passed", file=file)
            for program, result in rows.items():
                for seed, (turns, ok) in result.items():
                    print(program.name, 17.6 if args.thick else 16, args.wider, seed, turns, int(ok), sep=",", file=file)


if __name__ == "__main__":
    main()
