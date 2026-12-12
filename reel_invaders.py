"""Opt-in neutral cave visitors. Each showcase selects exactly one species."""

from collections import Counter
from importlib import import_module
from math import hypot

from reel_timing import FPS

NAMES = {
    "fire": ("FIRE ANTS", "WRONG MOUND.", (255, 151, 85)),
    "bullet": ("BULLET ANT", "ONE ANT. BIG PROBLEM.", (249, 180, 243)),
    "acid": ("ACID SPITTERS", "FLOOR IS SOUP.", (240, 232, 129)),
}
KINDS = tuple(NAMES)
FIRST = 11 * FPS
LAST = 28 * FPS
CHECK = FPS // 2


def species(kind):
    if kind not in NAMES:
        raise ValueError(f"Unknown Ore Siege invader: {kind!r}")
    return import_module(f"reel_invader_{kind}")


def contested_center(match):
    """Pick real colony traffic, not a scripted location or an arbitrary wall."""
    warriors = [a for a in match.ants if not a.worker]
    if not warriors:
        return None
    # A small window lets all three performances stay legible in a single shot.
    cells = sorted({(int(a.x), int(a.y)) for a in warriors})
    # Look for occupied floor and exclude fort interiors; favor opposing armies.
    best, venue = None, None
    for x, y in cells:
        px, py = x+.5, y+.5
        if not 5 <= x <= 48 or not 24 <= y <= 87 or not match.map.open(px, py):
            continue
        if any(hypot(px-f.center[0], py-f.center[1]) < f.radius+.5 for f in match.forts):
            continue
        local = [a for a in match.ants if (a.x-px)**2+(a.y-py)**2 < 4.5**2
                 and match.map.clear(px, py, a.x, a.y)]
        counts = Counter(a.colony["id"] for a in local)
        if len(counts) < 2 and match.tick < 21*FPS:
            continue
        exits = sum(match.map.open(px+dx, py+dy) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
        if exits < 2:
            continue
        rank = (len(counts) >= 2, min(6, len(local)-max(counts.values(), default=0)),
                min(15, len(local)), exits, -abs(x-27), -abs(y-55))
        if best is None or rank > best:
            best, venue = rank, (px, py)
    return venue


def sting(match, victim, damage, push, origin):
    """Contact with a neutral species never awards a colony a kill or ore."""
    if victim not in match.ants:
        return False
    x, y = victim.x, victim.y
    dx, dy = x-origin[0], y-origin[1]
    norm = hypot(dx, dy)
    if norm:
        dx, dy = dx/norm, dy/norm
    else:
        dx, dy = 1., 0.
    victim.hp -= damage
    victim.hit_at = match.tick
    if victim.hp <= 0:
        owner = victim.colony["id"]
        match.last_loss[owner] = match.tick
        match.noncombat_defeats.append((match.tick, x, y, owner))
        match.ants.remove(victim)
    elif push:
        # Substeps prevent a big comic strike from crossing a rock wall.
        for _ in range(4):
            tx, ty = match.map.shove(victim.x, victim.y, dx*push/4, dy*push/4)
            if (tx,ty) == (victim.x,victim.y):
                break
            victim.x, victim.y = tx, ty
        victim.recoil_x, victim.recoil_y = .14*dx, .14*dy
    match.invader_contacts.append((match.tick, x, y))
    return True


def advance(match):
    event = match.invader
    if event is None and FIRST <= match.tick <= LAST and match.tick % CHECK == 0:
        venue = contested_center(match)
        if venue is not None:
            event = match.invader_rules.create(match, venue, match.tick)
            match.invader = event
    if event is not None and match.tick <= event.end:
        match.invader_rules.step(match, event, lambda ant,damage,push,origin:
                                 sting(match, ant, damage, push, origin))
