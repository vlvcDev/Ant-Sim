"""Pick a few readable close-ups without changing a match's state."""

from dataclasses import dataclass
from math import hypot

from reel_timing import FPS

GAP = 3*FPS
MAX_SHOTS = 2
SHOT_DURATION = 9*FPS//2
RAMP_IN = 2*FPS//5
RAMP_OUT = 4*FPS//5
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

    def zoom_at(self, tick):
        age = tick-self.tick
        if not 0 <= age < self.duration:
            return None
        if age < RAMP_IN:
            amount = .15 + .85*smoothstep(age/RAMP_IN)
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
    """Spend the two-shot budget on the cave-in, Hero arrival, or a Last Stand."""
    candidates = []

    def add(kind, tick, site, zoom, priority, intensity=0):
        # Keep the full hold, including the pullback, before the winner reveal.
        if tick+SHOT_DURATION <= match.tick:
            candidates.append(Closeup(kind, tick, match.forts[site].center,
                                      SHOT_DURATION, zoom, priority, intensity))

    collapse = getattr(match, "cave_in", None)
    if collapse is not None:
        # Reserve the complete existing cave-in shot; its custom camera stays intact.
        end = (collapse.fell_at if collapse.fell_at is not None else match.tick)+CAVE_RELEASE
        candidates.append(Closeup("cave-in", collapse.warned_at, (0, 0),
                                  end-collapse.warned_at, 1, 3))
    flood = getattr(match, "flash_flood", None)
    if flood and flood.burst_at is not None:
        start = max(1, flood.warned_at-FPS//4)
        duration = min(8*FPS, match.tick-start)
        if duration >= SHOT_DURATION:
            candidates.append(Closeup("flash-flood", start, flood.lane.center,
                                      duration, 1.85, 2, 15))
    bridge = getattr(match, "living_bridge", None)
    if bridge and bridge.opened_at is not None:
        start = max(bridge.called_at, bridge.opened_at-FPS//2)
        duration = min(6*FPS, match.tick-start)
        if duration >= SHOT_DURATION:
            candidates.append(Closeup("living-bridge", start, bridge.gap.center,
                                      duration, 2.65, 1, 12))
    arrival = getattr(match, "hero_arrival", None)
    if arrival is not None:
        tick, _, site, _, _ = arrival
        add("hero-rises", tick, site, 2.4, 2)
    pushed = {(tick, site): count for tick, site, _, count, _ in getattr(match, "stand_waves", ())}
    for tick, _, site, count in getattr(match, "last_stands", ()):
        add("last-stand", tick, site, 2.15, 1, pushed.get((tick, site), count))
    for rally in match.rallies:
        add("last-stand", rally.tick, rally.fort, 2.15, 1)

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
