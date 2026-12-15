# Ore Siege: early warrior production and safer trails

## Setup

Preselected 64 consecutive seeds (12154000–12154063). Each seed ran once with current gameplay and once with the opt-in trail suppression rule. Both variants used the same default worker count, fort setup, territory damage, Last Stand, trapped nests and seeded truces. Hero and cave-in were enabled as in the reel batch renderer; floods used the normal seed roll and randomized pool placement. Simulations were unedited and ran to one remaining colony or the 150-second cap. The camera has no effect on the simulation.

**Early production** means cumulative ore-funded warrior births (not the number still alive). **Live** counts all live warriors at the checkpoint, including event reinforcements. Times below are simulation time. A unique leader was selected independently at each checkpoint; ties and unfinished matches are excluded from the win-rate denominator. Wilson intervals describe sampling uncertainty, not a causal effect of production.

| Checkpoint | Unique production leader won | Tied for production lead | Unique live-warrior leader won |
| --- | ---: | ---: | ---: |
| 10s | 15/55 (27%) | 7 | 16/57 (28%) |
| 15s | 18/57 (32%) | 5 | 26/56 (46%) |
| 20s | 25/58 (43%) | 4 | 26/58 (45%) |


At 15 seconds the production leader's 95% Wilson interval is 21%–44%. Production may help, but map access, attrition and reinforcements can influence both the lead and the outcome. The checkpoints are correlated looks at the same matches.

## Safer-trail A/B

Two nearby worker combat deaths within four seconds briefly suppress only that colony's established pheromone near the losses. Walls block the neighborhood. Returning carriers keep their route; scouts can choose other existing trails or resume exploring. This is trail suppression, not guaranteed navigation around danger.

- 64/64 treatment runs triggered suppression at least once (1434 triggers in all).
- 61/64 seeds produced decisive results in both variants. 2 control and 1 treatment runs hit the cap. 23 of the decisive pairs changed winner; changed winners alone aren't evidence of an improvement.
- Among 56 decisive pairs with a clear bottom half by 15-second control production, one of those same two teams won 20/56 controls and 14/56 treatments.

| Metric, averaged by match | Off | On | Paired change, 95% seed-bootstrap interval |
| --- | ---: | ---: | ---: |
| Ore home per simulation minute | 399.5 | 394.0 | -5.5 (-15.6 to +4.6) |
| Worker combat deaths per simulation minute | 135.1 | 136.3 | +1.2 (-2.7 to +4.9) |

Per-minute comparisons use only the decisive pairs. Altered routes can change later battles, so no single trajectory is a matched causal comparison for individual workers. Leave the prototype off unless a more selective route choice proves a benefit.

## Reproduce

From the branch on a configured Ant-Sim install:

```sh
python measure_ore_siege_balance.py --count 64 > baseline.jsonl
python measure_ore_siege_balance.py --count 64 --safer-trails > safer.jsonl
python summarize_ore_siege_balance.py baseline.jsonl safer.jsonl
```

The experiment is off in both the simulator and renderer by default. For an explicit review render, pass `--mode ore-siege --safer-trails`.
