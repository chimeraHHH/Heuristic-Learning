# Pen spinning in @@BYTES@@ bytes of Python: @@HEAD@@

> **Draft.** The marks `@@…@@` stand for numbers that are still being measured.

[中文](README.zh.md)

[`spin.py`](spin.py) catches a falling pen with Unitree's 22-joint Dex5-S hand and keeps it spinning, in simulation. It is one line of Python with all its numbers inside. There is no neural net, and it never looks at the pen again after the first reading. It runs unchanged in [Jiayi Weng's evaluator](https://github.com/Trinkle23897/beating-neural-nets/tree/main/unitree).

@@TABLE@@

All programs in a row got the same drops. A drop passes when the hand touches the pen, keeps it off the floor for 60 seconds and turns it at least 10 times. `365b-thick.py` is the version he tuned for the thicker pen; `spin.py` is one program for both pens.

[![The 128 public drops side by side](wall.png)](compare.mp4)

## Check it

Python 3.12 with `numpy==2.2.6` and `mujoco==3.15.0`. The script downloads his evaluator, scene and programs at a fixed revision, checks their SHA-256 and runs the programs on all CPU cores:

```bash
python pen/check.py                                # his 128 public drops
python pen/check.py --thick                        # the thicker pen
python pen/check.py --seed 2000000 --trials 1024   # new drops
```

Or copy `spin.py` into his repository and run `python unitree/eval.py unitree/spin.py`.

## How it works

The main problem was never the spinning. It was the start: of the 17 public drops the original fails, 14 hit the floor within 1.3 seconds and none after 7. It begins its loop while the pen is still falling, and whether that works depends on how the pen happens to land.

This program brings the pen to rest first:

1. **Catch** (0.48 s). The angle of the pen picks one of eight poses. The fingers also reach a little toward the side on which the pen was seen.
2. **Centre** (0.48 s). A second pose moves the pen toward the middle and lays it down the same way every time.
3. **Spin.** The loop starts at the row that fits this place and repeats: eight poses of 0.12 s, half a turn of the pen per round.

The loop is his, with small changes to all eight poses (at most @@MOVED@@ rad in any joint). Once the start worked, pens lost in mid-spin became a third of the failures, and nearly all of them went the same way: the pen slides along itself until one end tips off the hand. The changed poses pull it back sooner. @@HAZARD@@

## How the numbers were found

`train.py` has the steps, `numbers.json` the result, and `pack.py` turns it into the one line. Everything ran on 4 CPU cores.

1. **Waiting poses.** Each of the eight loop poses was tried as a resting place for pens at every angle.
2. **Centring poses and starting rows.** CMA-ES, one range of pen angles at a time. The score is how close the pen is to a steady spin 1.4 s after the loop starts.
3. **Catching poses, on the drops that fail.** By now about 1% of the drops failed, so random practice drops hardly showed the problem. The search therefore repeated the failing drops in every trial. It also stopped each trial before the loop: from there success depends only on where the pen lies, and a map of a few thousand simulated pens tells good places from bad ones. In one range of angles this cut the failures from 1.44% to 0.17%.
4. **Aim.** Pens released more than 9 mm off along themselves were still lost 2.4 times as often as the others. The first reading gives the place to about 5 mm, so the program shifts both poses in proportion to it. On the same 8,192 drops the failures fell from 0.93% to 0.63%.
5. **Loop, on pens in trouble.** About one pen in 250 was lost per minute of spinning, far too few to learn from. So the practice pens were put into the states that came before those losses: slid 13 to 27 mm along themselves, lagging behind the hand, or badly caught. Small random changes to all 176 numbers were tried forwards and backwards on the same pens, and kept if they helped on other pens.

Two warnings. Step 5 can fool you: one loop that brought sliding pens back better than any other dropped five times as many in the full minute, because it had lost something else. Only full 60-second runs settle it. And the numbers were found with earlier versions of these scripts, with some choices by hand; the steps have not been repeated from scratch.

Practice drops used other seeds than the table, and half of them used the thicker pen. The seeds from 2,000,000 were run once, after the program was finished@@SEEDNOTE@@.

## Limits

- **Simulation only.** Nothing here ran on a real hand.
- **It was tuned for this simulator.** @@STRESS@@
- **It is blind after the first reading.** A pen that is pushed hard is lost.

## Credits

Task, evaluator, scene and the original loop: [Jiayi Weng](https://github.com/Trinkle23897/beating-neural-nets). His repository has no license file; his README invites people to edit the program and compare. The hand and pen models are from [Unitree](https://github.com/unitreerobotics/unitree_dex5s_pen_spin). The search and this program were written by a coding agent (Claude Code).
