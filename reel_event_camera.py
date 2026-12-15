"""Edit a few readable close-ups from a completed match."""

from dataclasses import dataclass
from math import hypot

from reel_timing import FPS

GAP = 3*FPS
MAX_SHOTS = 2
SHOT_DURATION = 9*FPS//2
RAMP_IN = 2*FPS//5
RAMP_OUT = 4*FPS//5
LEAD = 3*FPS//4
CAVE_RELEASE = 5*FPS//2


def smoothstep(t):
    return t*t*(3-2*t)


@dataclass(frozen=True)
class Closeup:
    kind: str
    tick: int
    center: tuple[float, float]
    duration: int
    zoom: float
    priority: int
    intensity: int = 0
    beat: int | None = None
    payoff: int | None = None

    def zoom_at(self, tick):
        age = tick-self.tick
        if not 0 <= age < self.duration:
            return None
        if age < RAMP_IN:
            amount = smoothstep(age/RAMP_IN)
        elif age >= self.duration-RAMP_OUT:
            amount = 1-smoothstep((age-self.duration+RAMP_OUT)/(RAMP_OUT-1))
        else:
            amount = 1
        return 1+(self.zoom-1)*amount


def follow_center(previous, target):
    """Ease toward a moving Hero with a capped pan speed, in map tiles."""
    dx, dy = target[0]-previous[0], target[1]-previous[1]
    distance = hypot(dx, dy)
    amount = min(.16, .36/distance) if distance else 0
    return previous[0]+dx*amount, previous[1]+dy*amount


def event_closeups(match):
    """Use actual outcomes to frame the setup, action and aftermath."""
    candidates = []

    def add(kind, start, center, duration, zoom, priority, intensity=0,
            *, beat=None, payoff=None):
        if start+duration <= match.tick:
            candidates.append(Closeup(kind, start, center, duration, zoom,
                                      priority, intensity, beat, payoff))

    def at_site(kind, tick, site, zoom, priority, intensity=0, *, payoff=None):
        start = max(1, tick-LEAD)
        # Keep the complete original post-event hold, plus the new anticipation.
        end = max(tick+SHOT_DURATION, (payoff or tick)+FPS+RAMP_OUT)
        add(kind, start, match.forts[site].center, end-start, zoom, priority,
            intensity, beat=tick, payoff=payoff)

    collapse = getattr(match, "cave_in", None)
    if collapse is not None and collapse.fell_at is not None:
        start = max(1, collapse.warned_at-FPS//2)
        xs, ys = zip(*collapse.cells)
        center = ((min(xs)+max(xs)+1)/2, (min(ys)+max(ys)+1)/2)
        end = collapse.fell_at+CAVE_RELEASE+RAMP_OUT
        add("cave-in", start, center, end-start, 2.7, 3,
            len(collapse.losses), beat=collapse.warned_at, payoff=collapse.fell_at)

    flood = getattr(match, "flash_flood", None)
    if flood and flood.burst_at is not None:
        start = max(1, flood.warned_at-FPS//4)
        duration = min(9*FPS, match.tick-start)
        if duration >= SHOT_DURATION:
            add("flash-flood", start, flood.lane.center, duration,
                1.80, 2, 15, beat=flood.warned_at, payoff=flood.burst_at)

    bridge = getattr(match, "living_bridge", None)
    if bridge and bridge.opened_at is not None:
        start = max(bridge.called_at, bridge.opened_at-FPS//2)
        duration = min(6*FPS, match.tick-start)
        if duration >= SHOT_DURATION:
            add("living-bridge", start, bridge.gap.center, duration,
                2.65, 1, 12, beat=bridge.called_at, payoff=bridge.opened_at)

    invader = getattr(match, "invader", None)
    if invader is not None and invader.impact < match.tick:
        kind = match.invader_kind
        start = max(1, invader.start-FPS//3)
        payoff = (invader.impact if kind == "bullet" else
                  min(getattr(invader, "shots", ()) or [invader.impact]))
        stop = min(match.tick, invader.end+RAMP_OUT, payoff+4*FPS, start+8*FPS)
        add("invader-"+kind, start, invader.center, stop-start,
            {"fire":2.00, "bullet":2.30, "acid":1.95}[kind], 4,
            beat=invader.start, payoff=payoff)

    for event in getattr(match, "trapped_nests", ()):
        start = max(1, event.tick - LEAD)
        end = min(match.tick, event.tick + 3*FPS)
        if end >= event.tick + FPS:
            add("trapped-nest", start, match.forts[event.site].center, end-start,
                2.30, 5, event.losses, beat=event.tick, payoff=event.tick)

    arrival = getattr(match, "hero_arrival", None)
    if arrival is not None:
        tick, _, site, _, _ = arrival
        defeats = sorted({t for t, _, _ in getattr(match, "hero_defeats", ())
                          if tick <= t <= tick+4*FPS})
        at_site("hero-rises", tick, site, 2.35, 2, len(defeats),
                payoff=defeats[0] if defeats else tick)

    pushed = {(tick, site): (count, cleared)
              for tick, site, _, count, cleared in getattr(match, "stand_waves", ())}
    for tick, _, site, count in getattr(match, "last_stands", ()):
        moved, cleared = pushed.get((tick, site), (count, 0))
        # Extra room around the ring shows where the displaced ants land.
        at_site("last-stand", tick, site, 1.90, 2 if cleared >= 6 else 1,
                moved+2*cleared, payoff=tick)
    for rally in match.rallies:
        add("last-stand", rally.tick, match.forts[rally.fort].center,
            SHOT_DURATION, 2.15, 1, beat=rally.tick, payoff=rally.tick)

    selected, kinds = [], set()
    for shot in sorted(candidates, key=lambda s: (-s.priority, -s.intensity, s.tick)):
        if shot.kind not in kinds and all(shot.tick >= prior.tick+prior.duration+GAP
                                          or prior.tick >= shot.tick+shot.duration+GAP
                                          for prior in selected):
            selected.append(shot)
            kinds.add(shot.kind)
            if len(selected) == MAX_SHOTS:
                break
    return tuple(sorted(selected, key=lambda s: s.tick))


def active_closeup(shots, tick):
    return next((shot for shot in shots if shot.tick <= tick < shot.tick+shot.duration), None)
