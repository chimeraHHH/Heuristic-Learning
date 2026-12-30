"""Repair a policy for one changed condition by tuning numbers only, without touching its structure.

CMA-ES tunes 45 numbers on top of the policy's loop: an offset and a swing scale for each of the 22
joints, and the tempo. Each candidate is scored by its mean number of turns on 6 fresh drops of 12 s.
The pass rate before and after is then measured on the 128 test drops, which the search never sees.

    python refit.py friction_0.3_0.1 --generations 40 --out results/refit_friction_0.3_0.1.json
"""

import argparse
import json
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import cma
import numpy as np

from pen_sim import JOINTS, PenSim, load_policy
from stress import CONDITIONS, FIRST_SEED, ORIGINAL, summary

CANDIDATES, DROPS, SECONDS = 16, 6, 12
SEARCH_SEED = 10_000


def tuned(play, x):
    """The same open-loop policy with 45 numbers applied to its loop. All zeros change nothing."""
    x = np.asarray(x)
    offset, swing, tempo = 0.03 * x[:JOINTS], 0.05 * x[JOINTS : 2 * JOINTS], 1 + 0.05 * x[-1]

    def tuned_play(eye):
        intro, loop = play(eye)
        loop = np.array(loop)
        ticks = max(8, round(len(loop) / tempo))
        moved = loop + offset + swing * (loop - loop.mean(0))
        return intro, moved[(np.arange(ticks) * len(loop) / ticks).astype(int)]

    return tuned_play


@lru_cache(maxsize=1)
def simulator(condition):
    return PenSim(**{k: v for k, v in CONDITIONS[condition].items() if k != "push"})


def one_drop(job):
    policy, condition, x, seed, seconds = job
    push = CONDITIONS[condition].get("push", 0.0)
    return simulator(condition).run(tuned(load_policy(policy), x), seed, seconds, push=push)


def search(pool, policy, condition, generations):
    """Return the centre of the search distribution after the last generation."""
    options = dict(popsize=CANDIDATES, seed=1, verbose=-9)
    es = cma.CMAEvolutionStrategy(np.zeros(2 * JOINTS + 1), 0.5, options)
    for generation in range(generations):
        candidates = es.ask()
        first = SEARCH_SEED + generation * DROPS
        jobs = [(policy, condition, x, s, SECONDS) for x in candidates for s in range(first, first + DROPS)]
        turns = np.reshape([r.turns for r in pool.map(one_drop, jobs, chunksize=2)], (CANDIDATES, DROPS)).mean(1)
        es.tell(candidates, list(-turns))
        if generation % 5 == 4:
            print(f"generation {generation + 1}: mean {turns.mean():.2f} turns in {SECONDS} s", flush=True)
    return es.result.xfavorite


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    fixed = [c for c, options in CONDITIONS.items() if not {"randomized", "look_error"} & set(options)]
    parser.add_argument("condition", choices=fixed, metavar="CONDITION")
    parser.add_argument("policy", nargs="?", type=Path, default=ORIGINAL)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--drops", type=int, default=128, help="test drops before and after")
    parser.add_argument("--workers", type=int, help="default: one per CPU core")
    parser.add_argument("--out", type=Path, help="write the 45 numbers and both pass rates to this JSON file")
    args = parser.parse_args()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)

    with Pool(args.workers) as pool:
        start = time.perf_counter()
        x = search(pool, args.policy, args.condition, args.generations)
        seconds = time.perf_counter() - start
        rollouts = args.generations * CANDIDATES * DROPS
        print(f"search: {rollouts} drops of {SECONDS} s in {seconds:.0f} s of wall time")
        report = dict(condition=args.condition, rollouts=rollouts, search_seconds=round(seconds), drops=args.drops)
        for name, numbers in (("before", np.zeros_like(x)), ("after", x)):
            seeds = range(FIRST_SEED, FIRST_SEED + args.drops)
            jobs = [(args.policy, args.condition, numbers, seed, 60) for seed in seeds]
            results = pool.map(one_drop, jobs, chunksize=2)
            print(summary(name, results), flush=True)
            report[f"passed_{name}"] = sum(r.passed for r in results)
    if args.out:
        args.out.write_text(json.dumps(report | dict(x=x.tolist()), indent=1) + "\n")


if __name__ == "__main__":
    main()
