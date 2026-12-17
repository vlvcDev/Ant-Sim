# Where Ore Siege's early leads come from

This is an observational audit of the current rules, not another balance
change. It covers the same 48 consecutive seeds as the home-muster trial
and reports the recent showcase match (12017002) separately. Default
layout, event, camp, and spawn rules were enabled. The optional native
bridge was not present.

## Before the first home fort falls

A sustained opening lead means at least 12 warriors, six more than the
runner-up, and at least 1.5 times the runner-up's army for three seconds
(start and three subsequent one-second samples). All samples must precede
the first home capture or trapped-home destruction. A post-opening
sweep means the first home captor won without losing a held site after
that capture.

The lead at onset is attributed by an exact headcount identity:
**extra ore-born warriors + extra event-born warriors + fewer combat
deaths + fewer non-combat losses**. A source is dominant if it accounts
for at least 60% of the positive contributions; otherwise the lead is
mixed. This accounting describes the proximate difference in armies, not
a causal estimate of game mechanics.

| Opening pattern | Matches | Leader won, where match resolved |
| --- | ---: | ---: |
| Mainly extra ore deliveries | 15 | 5 of 12 |
| Mainly fewer combat losses | 7 | 1 of 6 |
| Mixed | 3 | 2 of 3 |
| No qualifying opening lead | 23 | — |

- In ore-led openings the median ore advantage was 11 deliveries; in
  loss-led openings the median combat difference was 11 warriors.
- Only 8 of the 15 ore-led openings favored the leader on distance to
  its single closest initial vein. In 13 of those 15, a camp had already
  changed hands before the lead took hold; the leader took the first camp
  in 8. Neither number isolates cause. Pheromones, ore availability,
  drop-off routing and combat losses can all affect production.
- 44 matches finished within 150 seconds. Only 2 of 9 sweeps were won by
  the same team that held a qualifying opening lead. A lopsided opening
  and a late sweep are not interchangeable measures.

In the showcase match, at 15 simulation seconds Stapler had 35 living
warriors and Bill had one. The 34-unit gap was **25 extra ore deliveries
and nine fewer combat losses**. But Stapler and Toaster were still 35 to
33. Toaster was the eventual winner. The opening squeezed two colonies
out of contention well before it produced one clear winner.

## What changed after the first home capture

Eight of the nine sweeps had a conventional capture as their first home
loss and a full ten-second observation window. For each, compare the
first captor to the strongest rival still holding a site at capture +10s.
Compare that same opponent at the last one-second snapshot before the
capture. This is descriptive and selects the rival retrospectively.

| Measurement | Eight sweeps |
| --- | ---: |
| Gap widened during the window | 7 of 8 |
| Ore income difference exceeded the combat loss difference | 6 of 8 |
| Median living-warrior gap, before → after | 24 → 33.5 |
| Median extra ore deliveries by the captor | +22 |
| Median warrior attrition contribution to the captor's gap | −4 |

The last two medians are separately calculated and need not sum to the
change in median gap. Losing the first home did not necessarily wipe out
the defender: only one of these eight first captures immediately left
the defender with no site. The evidence describes total ore income, not
whether the added ore specifically came through the captured fort.

**Recommended next trial:** Give newly captured sites a short drop-off
cooldown (start with eight seconds), bypassed if it is the colony's only
remaining site. Workers can still deliver to other owned forts, and every
delivery still makes a warrior. This tests the income feedback directly,
rather than changing where a warrior spawns. Track marginal ore delivered,
sweeps, comeback rates, elapsed time and timeouts. Separately, stronger
opening balance could be tested with a small guaranteed home vein, but
do not treat the first army lead as proof of a likely sweep.

Reproduce:

```sh
python audit_ore_opening.py --include 12017002 --count 48 --jobs 6 --output opening.jsonl
```
