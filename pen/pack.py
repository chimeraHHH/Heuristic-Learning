"""Pack the poses in numbers.json into the one-line program spin.py, one character per joint angle.

    python pen/pack.py    writes spin.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

from train import CATCH, CENTRE, CUT, NUMBERS, SECTORS, STEP, on_grid, plans_of

HERE = Path(__file__).resolve().parent


def usable(code):
    return 32 <= code <= 126 and chr(code) not in "'\\" or 161 <= code <= 591 and code != 173


def short(x):
    """2.250 -> 2.25 and 3.0 -> 3"""
    return f"{x:.6f}".rstrip("0").rstrip(".")


def encode(table):
    """Picks the decoder ord(c)/40%R-q with the fewest bytes for itself and all characters together."""
    grid = np.round(table / STEP).astype(int)
    count = dict(zip(*(v.tolist() for v in np.unique(grid, return_counts=True))))
    best = None
    span = int(grid.max() - grid.min()) + 1
    for size in range(max(span, 90), max(span, 90) + 40):
        for shift in range(size):
            formula = f"ord(c)/{short(1 / STEP)}%{short(size * STEP)}-{short(shift * STEP)}"
            total, code = len(formula), {}
            for value, times in count.items():
                c = next((c for c in range((value + shift) % size, 592, size) if usable(c)), None)
                if c is None or abs(eval(formula, {"c": chr(c)}) - value * STEP) > 1e-6:
                    break
                code[value] = chr(c)
                total += times * len(chr(c).encode())
            else:
                if best is None or total < best[0]:
                    best = total, formula, code
    return best[1], np.vectorize(best[2].get)(grid)


def table_of(numbers):
    """8 loop poses, 8 catching poses, 8 aims and 8 centring poses, each group in the order of the program's sector
    number z = (s + 2) % 8. The program multiplies the aims by eighths of 77 cm."""
    order = (np.arange(SECTORS) - 2) % SECTORS
    turned = np.where(order > 5, -1, 1)[:, None]  # z = 0, 1: the program measures the offset toward the other end
    aims = np.array(numbers["aim"])[order] * turned * 77 / 8
    return on_grid(np.concatenate((numbers["loop"], np.array(numbers["catch"])[order], aims, np.array(numbers["centre"])[order])))


def program(numbers):
    """t is the table, one joint after the other. The intro holds two poses for 24 ticks each (k = -1: catch, k = 1:
    centre), changed by the aim times the seen offset. The loop goes through rows 0 to 7, 6 ticks each."""
    formula, chars = encode(table_of(numbers))
    text = "".join(chars.T.ravel())
    rows = np.roll(numbers["start"], 2)
    start = "".join(next(chr(c) for c in (row + 48, row) if usable(c)) for row in rows)
    return (
        f"def play(e):a,b,c,x,y,_=e;z=int(((x-1j*y)**.03).imag*85+8.75)%8;t=[{formula} for c in'{text}'];"
        "return[[t[j+k*8]+k*((a*8-7j*(b+c)+1.8j)/1j**(z/4)).real*t[j]for j in range(z+16,704,32)]"
        f"for k in[-1]*{CATCH}+[1]*{CENTRE}],[t[(i+b'{start}'[z])//6%8::32]for i in range(48)]"
    )


def verify(source, numbers):
    """Does the program play the intended angles? Tried on pens at every angle and place."""
    space = {}
    exec(source, space)
    rng = np.random.default_rng(0)
    for s in range(SECTORS):
        for turn in np.pi / SECTORS * (s + CUT + rng.uniform(0.02, 0.98, 20)) + np.pi * rng.integers(-2, 2, 20):
            eye = np.array([*rng.uniform((-0.03, -0.02, 0.18), (0.03, 0.08, 0.25)), np.cos(turn), -np.sin(turn), 0.1])
            intended = plans_of(numbers, eye[None], 48)[0]
            assert np.abs(np.concatenate(space["play"](eye.tolist())) - intended).max() < 1e-6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", type=Path, default=NUMBERS)
    parser.add_argument("--out", type=Path, default=HERE / "spin.py")
    args = parser.parse_args()
    numbers = json.loads(args.file.read_text())
    source = program(numbers)
    verify(source, numbers)
    args.out.write_text(source, encoding="utf-8")
    print(f"{args.out.name}: {len(source.encode())} bytes, {len(source)} characters")


if __name__ == "__main__":
    main()
