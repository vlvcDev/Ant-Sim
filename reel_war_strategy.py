"""Seeded opening squad orders. Strategies are never drawn in the reel."""

from dataclasses import dataclass
from random import Random

from reel_timing import FPS

OPENING_TICKS = 9 * FPS
COUNTER_WAIT = 3 * FPS
STRATEGIES = ("split", "camps", "rush", "counter", "two_fronts")


@dataclass(frozen=True)
class OpeningOrder:
    target: int
    wait: int = 0


def opening_styles(seed, teams):
    return tuple(Random(f"ant-arena/war/opening/v1/{seed}").sample(STRATEGIES, teams))


def opening_pattern(style, cave, forts, team, attack):
    """Return a repeating order pattern for the non-guard opening squads."""
    home = forts[team].center

    def route(i):
        return cave.path(home, forts[i].center)

    camps = sorted((i for i, f in enumerate(forts) if not f.home),
                   key=lambda i: len(route(i)))
    main = OpeningOrder(attack)
    if style == "split":
        # Favor a comparable camp approach that doesn't share the main lane.
        attack_lane = set(route(attack)[4:20])
        def overlap(i):
            p = route(i)
            return (len(attack_lane.intersection(p[4:20])), len(p))
        side = min(camps[:3], key=overlap)
        return main, OpeningOrder(side)
    if style == "camps":
        return tuple(OpeningOrder(i) for i in camps[:3])
    if style == "rush":
        return main, main, main, OpeningOrder(camps[0])
    if style == "counter":
        return OpeningOrder(attack, COUNTER_WAIT), OpeningOrder(camps[0])
    other = min((i for i, f in enumerate(forts) if f.home and i not in (team, attack)),
                key=lambda i: len(route(i)))
    return main, OpeningOrder(other)
