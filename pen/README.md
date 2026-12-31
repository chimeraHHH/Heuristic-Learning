# Pen spinning in 995 bytes of Python: 98.7% instead of 87.9%

[中文](README.zh.md)

[`spin.py`](spin.py) catches a falling pen with Unitree's 22-joint Dex5-S hand and keeps it spinning, in simulation. It is one line of Python with all its numbers inside. There is no neural net, and it never looks at the pen again after the first reading. It runs unchanged in [Jiayi Weng's evaluator](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree).

[![A robot hand spins a pen above the code that controls it](film.en.webp)](film.en.mp4)

This is the start of [the film](film.en.mp4) (42 s, no sound). It shows how the one line moves a hand and where the original loses its pens. [`compare.mp4`](compare.mp4) is the plain comparison: all 128 public drops, side by side.

| Drops | Pen | Original `365b.py` | `365b-thick.py` | **`spin.py`** |
|---|---|---|---|---|
| 128 public drops | 16 mm | 111/128 (86.7%) |  | **128/128 (100.0%)** |
|  | 17.6 mm | 113/128 (88.3%) | 118/128 (92.2%) | **125/128 (97.7%)** |
| 1,024 new drops | 16 mm | 900/1024 (87.9%) |  | **1011/1024 (98.7%)** |
|  | 17.6 mm | 863/1024 (84.3%) | 893/1024 (87.2%) | **1012/1024 (98.8%)** |
| 512 new drops, spread 1.5x wider | 16 mm | 350/512 (68.4%) |  | **460/512 (89.8%)** |

All programs in a row got the same drops. A drop passes when the hand touches the pen, keeps it off the floor for 60 seconds and turns it at least 10 times. `365b-thick.py` is the version he tuned for the thicker pen; `spin.py` is one program for both pens. The last row changes one thing in the evaluator, how far the drops are spread (`--wider 1.5`).

## Check it

Python 3.12 with `numpy==2.2.6` and `mujoco==3.15.0`. The script downloads his evaluator, scene and programs at a fixed revision, checks their SHA-256 and runs the programs on all CPU cores:

```bash
python pen/check.py                                # his 128 public drops
python pen/check.py --thick                        # the thicker pen
python pen/check.py --seed 2000000 --trials 1024   # new drops
```

Or copy `spin.py` into his repository and run `python unitree/eval.py unitree/spin.py`.

Single drops can come out differently on another processor: moving the pen by 10⁻¹³ m at the start usually shifts it by millimetres within two seconds. Pass rates should agree, lists of failed seeds may not.

## How it works

The main problem was never the spinning. It was the start: of the 17 public drops the original fails, 14 hit the floor within 1.3 seconds and none after 7. It begins its loop while the pen is still falling, and whether that works depends on how the pen happens to land.

This program brings the pen to rest first:

1. **Catch** (0.48 s). The angle of the pen picks one of eight poses. The fingers also reach a little toward the side on which the pen was seen.
2. **Centre** (0.48 s). A second pose moves the pen to where the loop can take it over.
3. **Spin.** The loop starts at the row that fits this place and repeats: eight poses of 0.12 s, half a turn of the pen per round.

Waiting for the pen matters most. On 1,024 practice drops the program loses 4 pens in the first five seconds. Without the centre pose it loses 14, without the catch pose 40 (the other pose then lasts twice as long). If the loop starts at once, with the pen still in the air, it loses 634 (its starting rows were tuned for a pen at rest). `steps.py` repeats this test.

The loop is his, with small changes to all eight poses (at most 0.124 rad in any joint). Once the start worked, pens lost in mid-spin became a third of the failures, and nearly all of them went the same way: the pen slides along itself until one end tips off the hand. The changed poses pull it back sooner. On the new drops this shows only with the thicker pen: 5 of 1,024 pens were lost after their second turn, against 29 with the original. With the 16 mm pen the two are level (5 and 4).

## How the numbers were found

`train.py` has the steps, `numbers.json` the result, and `pack.py` turns it into the one line. Everything ran on 4 CPU cores.

1. **Waiting poses.** Each of the eight loop poses was tried as a resting place for pens at every angle.
2. **Centring poses and starting rows.** CMA-ES, one range of pen angles at a time. The score is how close the pen is to a steady spin 1.4 s after the loop starts.
3. **Catching poses, on the drops that fail.** By now about 1% of the drops failed, so random practice drops hardly showed the problem. The search therefore repeated the failing drops in every trial. It also stopped each trial before the loop: from there success depends only on where the pen lies, and a map of a few thousand simulated pens tells good places from bad ones. In one range of angles this cut the failures from 1.44% to 0.17%.
4. **Aim.** Pens released more than 9 mm off along themselves were still lost 2.4 times as often as the others. The first reading gives the place to about 5 mm, so the program shifts both poses in proportion to it. On the same 8,192 drops the failures fell from 0.93% to 0.63%.
5. **Loop, on pens in trouble.** About one pen in 250 was lost per minute of spinning, far too few to learn from. So the practice pens were put into the states that came before those losses: slid 13 to 27 mm along themselves, lagging behind the hand, or badly caught. Small random changes to all 176 numbers were tried forwards and backwards on the same pens, and kept if they helped on other pens.

Two warnings. The practice score in step 5 can mislead: one loop had the best score so far and still lost 33 of 1,600 pens in mid-spin, while the loop it came from lost 9. Only full 60-second runs settle it. And the numbers were found with earlier versions of these scripts, with some choices by hand; the steps have not been repeated from scratch.

Practice drops used other seeds than the table, and half of them used the thicker pen. The seeds from 2,000,000 were run once, after the program was finished (commit [`421725c`](https://github.com/chimeraHHH/Heuristic-Learning/commit/421725c)). Another round of tuning after that found nothing clearly better, so the program stayed as it was.

## What is still lost, and what did not help

In 12,000 practice drops, half of them with each pen, 0.66% were lost in the first five seconds. Pens released in the corners of the drop zone, at least 15 mm from its middle, were lost in 1.3% of cases, the others in 0.5%. About 0.3% more are lost later in the minute.

These changes made it no better, or worse: holding the two poses longer, going through them twice, waiting before the first pose of the loop, shaking the fingers while centring, and a faster or slower loop. Moving the borders between the eight ranges of angles would gain less than 0.1 percentage points.

One trap for anyone who adds corrections: small ones do nothing. In this hand model static friction holds most joints until the target is 0.05 to 0.1 rad away, so a finger that is told to move by 0.03 rad may not move at all.

## Limits

- **Simulation only.** Nothing here ran on a real hand.
- **It was tuned for one simulator and one friction.** With less friction it is worse than the original, see the table.
- **It is blind after the first reading**, so it cannot correct anything later.

The same 128 public drops in other conditions, on [my own test bench](../stress.py) with a rebuilt scene (not his evaluator):

| Condition | Original | `spin.py` |
|---|---|---|
| nothing changed | 107/128 (84%) | 126/128 (98%) |
| pen 14.5 mm thick | 75/128 (59%) | 104/128 (81%) |
| less friction, 0.5/0.2 instead of 0.8/0.3 | 90/128 (70%) | 65/128 (51%) |
| more friction, 1.1/0.45 | 6/128 (5%) | 104/128 (81%) |
| pen and friction drawn at random from Unitree's training ranges | 29/128 (23%) | 20/128 (16%) |
| several contact points per pair of bodies (`multiccd`) | 15/128 (12%) | 20/128 (16%) |
| random pushes, 0.25 of Unitree's training strength | 95/128 (74%) | 122/128 (95%) |
| random pushes, 0.5 of it | 13/128 (10%) | 40/128 (31%) |

## The film

Hands and pens in the film move as recorded from his simulation. The recording stops with an error if a pen falls that his evaluator passed, or the reverse. It is drawn with the renderer that comes with MuJoCo 3.15, on the CPU. The commands are at the top of [`film/make.py`](film/make.py).

## Credits

Task, evaluator, scene and the original loop: [Jiayi Weng](https://github.com/Trinkle23897/beating-neural-nets). His repository has no license file; his README invites people to edit the program and compare. The hand and pen models are from [Unitree](https://github.com/unitreerobotics/unitree_dex5s_pen_spin). The search and this program were written by a coding agent (Claude Code).
