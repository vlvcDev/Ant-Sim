# Ore Siege: fall back and regroup experiment

**Recommendation:** keep this opt-in. It makes a losing squad's withdrawal visible and saves some soldiers, but this version did not improve colony wins.

## Rule

After two nearby ordinary warriors fall within two simulation seconds, a group of 2–7 surviving ordinary warriors can withdraw if the local enemy-to-friendly ratio is at least two to one. The destination must be an uncontested friendly fort within nine path steps of every survivor, with no nearby hostile warrior. Heroes, fort guards, ants on Last Stand, and ants fleeing the Hero are excluded.

Survivors use their normal speed, remain vulnerable, and do not attack in transit. Once home, they can defend, briefly wait for a fresh delivery or for a short rest, then take their normal orders again. The order ends after at most three seconds and cannot repeat for that colony for eight seconds. No armor, speed, healing, new warriors, or other buffs are added.

## Test

Ran 48 predetermined seeds (12154000–12154047) on both settings. The control detects and observes eligible squads without moving them. Both sides use the same seeds and event settings as the baseline balance study. Compared the first qualifying squad only, to avoid comparing different ants after the variants diverge. All 47 qualifying first squads matched in contact tick, location, team, fort, troop count and enemy count. One seed had no eligible first squad.

| Outcome | Control | Regroup |
| --- | ---: | ---: |
| First-squad warriors alive three seconds later (127 starting warriors) | 3 | 50 |
| First-squad warriors alive six seconds later | 1 | 16 |
| Colony owning the first squad won (44 decisive paired matches with a qualifying first squad) | 6 | 4 |
| Average match length (45 decisive paired matches) | 69.67 s | 65.58 s |
| Reached 150-second cap (48 attempts each) | 2 | 2 |

- By six seconds 16 of the tracked warriors had reached their fallback fort, subsequently left it, and were still alive. In total 109 of 127 reached the fort, whether or not they survived.
- Paired gain at three seconds: +1.00 survivors per squad (95% seed-bootstrap interval +0.68 to +1.34). At six: +0.32 (+0.11 to +0.55).
- Paired mean length difference: −4.09 s (95% interval −9.88 to +1.54 s); no evidence that the rule makes matches drag. A winner changed in 19 of 45 decisive pairs, which does not establish an advantage for the retreating colony.
- The controls matched the previous balance batch for winner, length, scores and deliveries. The showcased treatment seed, 12154007, matched on the native and portable simulator for outcome and retreat telemetry. In that seed, four of five tracked warriors reached the fort, and two lived long enough to leave it again; their colony still lost in the treatment.

A next pass could test releasing the whole squad at once rather than allowing individually timed returns. That should be tested separately; these figures apply to the prototype as written.

## Reproduce

```sh
python measure_regroup.py --count 48 > control.jsonl
python measure_regroup.py --count 48 --regroup > regroup.jsonl
python summarize_regroup.py control.jsonl regroup.jsonl
python render_reel.py --mode ore-siege --seed 12154007 --theme moss --hero-event --cave-in-event --regroup --output regroup.mp4
```

Regular Ore Siege rendering is unchanged unless `--regroup` is supplied.
