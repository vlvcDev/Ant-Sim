# Captured-fort garrison trial

Garrisons are enabled in standard Ore Siege renders and the scheduled
renderer's seed scout. Use `--no-capture-garrison` for the previous behavior.
On a hostile transfer of a fort or camp,
up to four of the existing warriors in the capture ring become local
defenders for ten seconds. At least half of the eligible warriors are
left free. Workers, the Hero, and already-posted guards are excluded.
If the fort is lost or destroyed, survivors resume ordinary movement.
There are no free ants, stat bonuses, or changes to ore and camp rewards.

## Paired test

48 seeds, 12017200–12017247, with the eight-second ore cooldown enabled in
both arms. Matches had 150 simulation seconds to finish; the showcase
seed 12017002 was run separately and is excluded below.

| Measure | Cooldown only | + Garrison |
| --- | ---: | ---: |
| Finished by 150s (out of 48) | 45 | 41 |
| Sweeps (among 39 pairs that finished in both versions) | 15 | 17 |
| First enemy home captor eventually wins (same 39 pairs) | 32 | 32 |
| Winner was clearly behind once from 20s onward (same 39 pairs) | 13 | 14 |
| Median finishing time (same 39 pairs) | 72.5s | 67.8s |

A sweep means the first colony to take an enemy home won without losing
a site to an enemy capture after that first home capture. “Clearly behind”
means still alive at a one-second sample from 20s onward, with the biggest
rival army at least 12 warriors, at least 1.5× as large and ahead by at least
six warriors. Five of the 39 jointly finished pairs changed winners.
Garrisons changed individual matches, including the showcase, without a
clear improvement for underdogs. A post spends attackers but also makes
the newly taken site harder to retake. Kept enabled by user choice; the
balance results above are unchanged.

```sh
python benchmark_home_muster.py --experiment garrison --start 12017200 \
  --count 48 --include 12017002 --output garrison.jsonl
python render_reel.py --mode ore-siege --seed 12017002 --theme glacier \
  --capture-garrison --output garrison.mp4
```
