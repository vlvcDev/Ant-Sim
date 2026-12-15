"""Paint-only Hero action timing from the replay's actual strikes."""
from bisect import bisect_right


def landed_strike(trial, old_hero, old_ready):
    """The Hero's combat cooldown is moved forward only when it attacks."""
    hero = trial.hero_unit
    if hero is not None and hero is old_hero and hero.ready != old_ready:
        return trial.tick
    return None


def hero_action(tick, strikes):
    """Signed motion: pull back, lunge on impact, then settle."""
    i = bisect_right(strikes, tick)
    age = tick-strikes[i-1] if i else 99
    wait = strikes[i]-tick if i < len(strikes) else 99
    if age < 2:
        return 1.-age*.30
    if 0 < wait <= 5:
        return -.88*(1.-wait/6.)
    if age < 6:
        return -.27*(1.-(age-2.)/4.)
    return 0.
