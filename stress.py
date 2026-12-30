"""Run a policy under changed physics and disturbances and report its pass rates.

    python stress.py                                        # the 365-byte program, every condition
    python stress.py my_policy.py --conditions nominal push_0.5 --drops 32 --seed 0
"""

import argparse
import csv
import os
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pen_sim import PenSim, load_policy

ORIGINAL = Path(__file__).with_name("original") / "365b.py"
FIRST_SEED = 845230  # first of the 128 public drops in Weng's evaluator

# Options of PenSim and PenSim.run. Sizes, masses and frictions are the ends of the ranges Unitree
# trains with (config.json). Three values come from elsewhere: 17.6 mm is Weng's thicker pen, and
# friction 0.8/0.3 (nominal) and 1.1/0.45 are the default and the maximum in hand/parameters.py.
CONDITIONS = {
    "nominal": {},
    "diameter_14.5mm": dict(diameter=0.0145),
    "diameter_17.6mm": dict(diameter=0.0176),
    "diameter_18.5mm": dict(diameter=0.0185),
    "length_195mm": dict(length=0.195),
    "length_255mm": dict(length=0.255),
    "mass_20g": dict(mass=0.020),
    "mass_75g": dict(mass=0.075),
    "friction_0.3_0.1": dict(pad=0.3, metal=0.1),
    "friction_0.5_0.2": dict(pad=0.5, metal=0.2),
    "friction_0.7_0.3": dict(pad=0.7, metal=0.3),
    "friction_1.1_0.45": dict(pad=1.1, metal=0.45),
    "torsion_0.0003": dict(torsion=0.0003),
    "randomized": dict(randomized=True),
    "multiccd": dict(multiccd=True),
    "push_0.1": dict(push=0.1),
    "push_0.25": dict(push=0.25),
    "push_0.5": dict(push=0.5),
    "push_1.0": dict(push=1.0),
    "look_-45deg": dict(look_error=-45),
    "look_+45deg": dict(look_error=45),
    "look_90deg": dict(look_error=90),
}


def random_physics(seed):
    """Pen size, mass and friction drawn together from Unitree's training ranges."""
    rng = np.random.default_rng(seed + 99)
    return dict(
        mass=rng.uniform(0.020, 0.075),
        diameter=rng.uniform(0.0145, 0.0185),
        length=rng.uniform(0.195, 0.255),
        pad=rng.uniform(0.3, 0.7),
        metal=rng.uniform(0.1, 0.3),
        torsion=1e-4 * 6 ** rng.uniform() if rng.uniform() < 0.95 else 0.005,
    )


@lru_cache(maxsize=1)
def simulator(condition):
    return PenSim(**{key: v for key, v in CONDITIONS[condition].items() if key not in ("push", "look_error")})


def run_drop(play, condition, seed, seconds=60):
    """Run one drop under a named condition."""
    options = {key: v for key, v in CONDITIONS[condition].items() if key in ("push", "look_error")}
    sim = PenSim(**random_physics(seed)) if condition == "randomized" else simulator(condition)
    return sim.run(play, seed, seconds, **options)


def one_drop(job):
    policy, condition, seed = job
    return run_drop(load_policy(policy), condition, seed)


def wilson(passed, total, z=1.96):
    """95 % confidence interval of a pass rate, in percent."""
    rate, scale = passed / total, 1 + z * z / total
    middle = (rate + z * z / 2 / total) / scale
    half = z * np.sqrt(rate * (1 - rate) / total + (z / 2 / total) ** 2) / scale
    return 100 * (middle - half), 100 * (middle + half)


def summary(name, results):
    passed, total = sum(r.passed for r in results), len(results)
    low, high = wilson(passed, total)
    line = f"{name:18} {passed:4}/{total:<4} {passed / total:6.1%}  (95% CI {low:.0f}-{high:.0f}%)"
    falls = [r.fell_at for r in results if r.fell_at is not None]
    return line + (f"  half of the falls before {np.median(falls):.1f} s" if falls else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policy", nargs="?", type=Path, default=ORIGINAL)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS, metavar="NAME")
    parser.add_argument("--drops", type=int, default=128)
    parser.add_argument("--seed", type=int, default=FIRST_SEED, help="first of consecutive drop seeds")
    parser.add_argument("--workers", type=int, help="default: one per CPU core")
    parser.add_argument("--out", type=Path, help="write every drop to this CSV file")
    args = parser.parse_args()
    if not args.policy.exists():
        parser.error(f"{args.policy} not found. The README has the download command for the original program.")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    seeds = range(args.seed, args.seed + args.drops)
    with Pool(args.workers) as pool, open(args.out or os.devnull, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("condition", "seed", "passed", "turns", "fell_at_s"))
        for name in args.conditions:
            results = pool.map(one_drop, [(args.policy, name, seed) for seed in seeds], chunksize=2)
            print(summary(name, results), flush=True)
            for seed, r in zip(seeds, results):
                fell_at = "" if r.fell_at is None else f"{r.fell_at:.3f}"
                writer.writerow((name, seed, int(r.passed), f"{r.turns:.2f}", fell_at))
            file.flush()


if __name__ == "__main__":
    main()
