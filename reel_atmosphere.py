"""Seeded Ore Siege lighting and quiet cave motion. Drawn, never simulated."""
from dataclasses import dataclass
from math import cos, pi
from random import Random

from reel_timing import FPS

WALL_LIGHT = {
    "classic": (120, 156, 202),
    "copper": (230, 151, 88),
    "moss": (171, 188, 112),
    "amethyst": (197, 147, 226),
    "glacier": (125, 201, 227),
    "ember": (236, 147, 92),
}
GLINT_LEVELS = (.24, .48, .72, .9, 1, 1, 1, 1, .94, .82, .68, .54, .39, .25, .12)
GLINT_FRAMES = len(GLINT_LEVELS)
GLINT_INTERVAL = 42
GLINT_START = FPS//2


def mix(a, b, amount):
    return tuple(round(x+(y-x)*amount) for x, y in zip(a, b))


def wall_light_strength(seed, x, y):
    # Broad pockets of light, not a bright outline around every rock.
    phase = seed % 360 * pi/180
    return max(0, .48*cos(x*.23+y*.11+phase) + .43*cos(y*.19-x*.09-phase))


@dataclass(frozen=True)
class Mote:
    x: int
    y: int
    phase: int
    period: int
    span: int
    drift: int


def dust_sites(race, seed):
    """Choose a few roomy spots by ledges, outside forts and ore footprints."""
    cave = race.cave
    height, width = len(cave), len(cave[0])
    nearby = [(x, y, fort.radius+2) for fort in race.forts for x, y in (fort.center,)]
    nearby.extend((x+.5, y+.5, 2.4) for x, y in (v["position"] for v in race.food))
    candidates = []
    for y in range(23, height-3):
        for x in range(2, width-2):
            if cave[y][x]:
                continue
            open_count = sum(not cave[ny][nx] for ny in range(y-1, y+2) for nx in range(x-1, x+2))
            if not 5 <= open_count <= 8:
                continue
            if any((x+.5-a)**2+(y+.5-b)**2 < radius**2 for a, b, radius in nearby):
                continue
            candidates.append((x, y))
    rng = Random(f"ant-arena/cave-dust/v1/{seed}")
    rng.shuffle(candidates)
    sites = []
    for x, y in candidates:
        if any((x-m.x)**2+(y-m.y)**2 < 25 for m in sites):
            continue
        period = rng.randrange(120, 220)
        sites.append(Mote(x, y, rng.randrange(period), period,
                          rng.randrange(57, 100), rng.choice((-1, 1))))
        if len(sites) >= 24:
            break
    return tuple(sites)


def draw_dust(surface, race, trails, sites, cell, tint):
    """Only dim single pixels, never on a lit route or beside living ants."""
    occupied = {(int(ant.x), int(ant.y)) for ant in race.ants}
    for mote in sites:
        x, y = mote.x, mote.y
        age = (race.tick+mote.phase) % mote.period
        if age >= mote.span or race.cave[y][x]:
            continue
        if max(trails[x, y]) > 14 or any((x+dx, y+dy) in occupied
                                       for dx in (-1,0,1) for dy in (-1,0,1)):
            continue
        progress = age/mote.span
        fade = min(1, 4*progress, 4*(1-progress))
        px = round((x+.25+.50*progress)*cell) if mote.drift > 0 else round((x+.75-.50*progress)*cell)
        py = round((y+.24+.45*progress)*cell)
        surface.set_at((px,py), mix(surface.get_at((px,py))[:3], tint, .45*fade))


def glint_order(seed, deposits):
    positions = sorted(vein["position"] for vein in deposits)
    Random(f"ant-arena/ore-glints/v1/{seed}").shuffle(positions)
    return tuple(positions)


def active_glint(order, tick):
    """Stagger tiny facet catches and limit them to one at a time."""
    if not order or tick < GLINT_START:
        return None, 0
    slot, age = divmod(tick-GLINT_START, GLINT_INTERVAL)
    return (order[slot % len(order)], age) if age < GLINT_FRAMES else (None, 0)
