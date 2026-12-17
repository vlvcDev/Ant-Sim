# Captured-fort ore cooldown trial

**On by default in standard Ore Siege renders.** Use
`--no-capture-ore-cooldown` to reproduce the original immediate drop-offs.
A newly taken fort or camp waits eight simulation seconds before
accepting ore. A recapture starts a new timer. If the site becomes that
colony's only remaining fort, it accepts ore immediately. Couriers keep
their cargo and reroute to an accepting site; when none can accept it
yet, they approach a friendly site without dropping the cargo. Fort
ownership, the camp's four-worker reward, passive workers, and the
one-ore-one-warrior rule are unchanged. The home-muster experiment was
off in both arms.

The cooldown was kept for pacing after reviewing the same-seed replay;
the trial did not establish a reduction in sweeps.

## Original trial results

48 matched seeds (12017100–12017147), with the usual Ore Siege map and
event rules. Forty seed pairs finished and had an enemy home capture
under both rules. The optional native bridge was not present on the
benchmark host.

| Outcome | Current | Eight-second cooldown |
| --- | ---: | ---: |
| Finished inside the 150s cap, out of 48 | 44 | 43 |
| Sweeps, all 48 | 9 | 9 |
| Sweeps, 40 comparable pairs | 8 | 9 |
| First home captor won, 40 comparable pairs | 27 | 29 |
| Winner was clearly behind at some point from 20s onward, 40 comparable pairs | 16 | 19 |
| Median duration, 40 comparable pairs | 77.8s | 78.9s |

A sweep means the first enemy home captor wins without losing an owned
site after that capture. Five benchmark pairs lost that pattern with the
cooldown, but six acquired it. A clear trail uses the original
home-muster trial's threshold: at least six warriors and a 1.5× army gap,
with the leader having at least twelve warriors.

Across the 46 seed pairs with a full ten-second window after the first
enemy home capture in both settings, the first captor's median haul in
that window fell only **32 → 31 ore**, and its median lead over the
highest-earning rival fell **8 → 6 ore**. These are paired seeds, not
necessarily the same captor or capture time. The rule restricted new
drop-offs but barely reduced actual income. That fits the observed
small outcome changes rather than a clear balance improvement.

The separately tracked showcase seed (12017002) still had the same
winner. Another colony temporarily took a home fort that the winner
would otherwise have taken directly. Simulation time grew from 70.4s
to 73.1s. That different story in one match is not a batch improvement.

Reproduce:

```sh
python benchmark_home_muster.py --experiment cooldown --include 12017002 --count 48 --jobs 6 --output cooldown.jsonl
python render_reel.py --mode ore-siege --seed 12017002 --capture-ore-cooldown --output cooldown.mp4
```
