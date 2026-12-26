# Home-fort reinforcements experiment

**Keep off by default.** `--home-muster` reroutes warrior births from ore
deliveries to the original home fort, or the longest continuously held
surviving site if home is lost. Workers still use their nearest owned
drop-off, every ore still creates one warrior, and capture bonuses and
passive worker spawns are unchanged.

## Paired trial

48 seeds, 12017100 through 12017147, run both ways on the same renderer
revision with the normal map and event settings. Timings below are in
simulation seconds, not edited playback time. These tests used the
portable runtime without the optional native bridge. The existing
showcase seed 12017002 was checked separately and not counted in the 48.

| Outcome | Current | Home muster |
| --- | ---: | ---: |
| Ran past the 150s cap, all 48 seeds | 4 | 6 |
| Median first enemy home capture, 39 common decided pairs | 23.1s | 34.7s |
| First enemy home captor won, same 39 pairs | 26 | 34 |
| First enemy home captor won without losing any held site afterward, same 39 pairs | 7 | 12 |
| Eventual winner trailed clearly at some point after 20s, same 39 pairs | 16 | 18 |
| Median duration, same 39 pairs | 77.7s | 78.8s |

The 39 paired comparisons are restricted to runs that finished and had
an enemy home capture in **both** settings. A clear trail means the largest
surviving army had at least 12 warriors, led by at least 6, and had at
least 1.5 times the eventual winner's warriors at a one-second snapshot.
The first capture is not necessarily the cause of the win, particularly
when the rule delays it.

The showcase seed kept the same winner; its first enemy home capture moved
from 18.1s to 49.0s, while the match grew from 70.4s to 74.3s. In the broader
sample the rule usually delayed the first home capture, but it did not
reduce clean roll-throughs by the first captor. The small comeback increase
does not justify switching on the option.

Reproduce the headless trial with:

```sh
python benchmark_home_muster.py --include 12017002 --count 48 --jobs 6 --output muster.jsonl
```

Render the showcase seed under the trial rule with:

```sh
python render_reel.py --mode ore-siege --seed 12017002 --home-muster --output muster.mp4
```
