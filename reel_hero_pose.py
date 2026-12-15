"""Paint-only Hero action timing from the replay's actual strikes."""
from bisect import bisect_right


def landed_strike(trial, old_hero, old_ready):
    """The Hero's combat cooldown is moved forward only when it attacks."""
    hero = trial.hero_unit
    if hero is not None and hero is old_hero and hero.ready != old_ready:
        return trial.tick
    return None


def hero_action(tick, strikes):
    """Keep the anticipation readable and land on the real attack tick."""
    i = bisect_right(strikes, tick)
    age = tick-strikes[i-1] if i else 99
    wait = strikes[i]-tick if i < len(strikes) else 99
    if age < 2:
        # Two-frame extension also reads at ordinary playback speed.
        return 1.-age*.18
    if 0 < wait < 10:
        # Anticipation begins earlier; repeated swings coil back more quickly.
        brace = min(1., (10.-wait)/7.)
        if age < 3:
            return (-.98*brace)*(age-2.)
        return -.98*brace
    if age < 9:
        # Let the body ease back from a modest follow-through, without a
        # second forward snap that could look like an additional hit.
        if age < 3:
            return .52*(3.-age)
        return -.32*(1.-(age-3.)/6.)**2
    return 0.
