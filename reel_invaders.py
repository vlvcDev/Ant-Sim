"""Opt-in colony reinforcements. Each showcase selects one species."""

from collections import Counter
from importlib import import_module
from math import hypot

from reel_timing import FPS

NAMES = {
    "fire": ("FIRE ANTS", 3),
    "bullet": ("BULLET ANT", 1),
    "acid": ("ACID SPITTERS", 5),
}
KINDS = tuple(NAMES)
FIRST = 11 * FPS
LAST = 28 * FPS
CHECK = FPS // 2


def species(kind):
    if kind not in NAMES:
        raise ValueError(f"Unknown Ore Siege invader: {kind!r}")
    return import_module(f"reel_invader_{kind}")


def hostile(match, team, other):
    return other != team and other != match._ally(team)


def contested_center(match):
    """Give the first outnumbered frontline a single reinforcement call."""
    warriors = [a for a in match.ants if not a.worker]
    armies = Counter(a.colony["id"] for a in warriors)
    live = set(match.leaders())
    if len(live) < 2 or not warriors:
        return None
    candidates = sorted({(a.colony["id"], int(a.x), int(a.y)) for a in warriors
                         if a.colony["id"] in live})
    best, venue = None, None
    for team, x, y in candidates:
        px, py = x+.5, y+.5
        if not 5 <= x <= 48 or not 24 <= y <= 87 or not match.map.open(px, py):
            continue
        if any(hypot(px-f.center[0], py-f.center[1]) < f.radius+.25
               and f.owner != team for f in match.forts):
            continue
        other = [a for a in warriors if hostile(match, team, a.colony["id"])
                 and (a.x-px)**2+(a.y-py)**2 < 5.5**2
                 and match.map.clear(px, py, a.x, a.y)]
        if not other:
            continue
        local = sum(a.colony["id"] == team and (a.x-px)**2+(a.y-py)**2 < 4.5**2
                    for a in warriors)
        exits = sum(match.map.open(px+dx, py+dy) for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)))
        if exits < 2:
            continue
        if match.tick < 20*FPS and len(other) < 2:
            continue
        rank = (match.fort_count(team) == 1, min(6, len(other)-local),
                min(10, len(other)), -armies[team], exits, -abs(x-27), -abs(y-55))
        if best is None or rank > best:
            best, venue = rank, (team, (px, py))
    return venue


def sting(match, victim, damage, push, origin):
    """Reinforcements can't affect their own team or an active truce partner."""
    if (victim not in match.ants or damage <= 0 or
            not hostile(match, match.invader.team, victim.colony["id"])):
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
    match.note_external_damage(victim, damage, (dx,dy))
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
            team, center = venue
            event = match.invader_rules.create(match, center, match.tick, team=team)
            match.invader = event
    if event is None:
        return
    if match.tick >= event.end or event.team not in match.leaders():
        if match.tick < event.end:
            event.end = match.tick
        if getattr(event, "slow_tiles", None):
            event.slow_tiles = frozenset()
        return
    match.invader_rules.step(match, event, lambda ant,damage,push,origin:
                             sting(match, ant, damage, push, origin))
