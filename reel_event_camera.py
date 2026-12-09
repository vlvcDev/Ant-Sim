"""Pick a few readable close-ups without changing a match's state."""

from dataclasses import dataclass

from reel_timing import FPS

GAP = FPS//2
CAVE_RELEASE = 5*FPS//2


@dataclass(frozen=True)
class Closeup:
    kind: str
    tick: int
    center: tuple[float, float]
    duration: int
    zoom: float
    priority: int
    team: int | None = None

    def zoom_at(self, tick):
        age = tick-self.tick
        if not 0 <= age < self.duration:
            return None
        if age < FPS//3:
            amount = .24 + .76 * age/(FPS//3)
        else:
            fade = min(1, max(0, (age-self.duration+FPS*.72)/(FPS*.72)))
            amount = 1-fade*fade*(3-2*fade)
        return 1+(self.zoom-1)*amount


def event_closeups(match):
    """Prefer the cave-in, hero and shockwave over less important footage."""
    candidates = []

    def add(kind, tick, point, seconds, zoom, priority, team=None):
        candidates.append(Closeup(kind, tick, point, round(seconds*FPS), zoom, priority, team))

    collapse = getattr(match, "cave_in", None)
    if collapse is not None:
        # Reserve the complete existing cave-in shot; its custom camera stays intact.
        end = (collapse.fell_at if collapse.fell_at is not None else match.tick) + CAVE_RELEASE
        candidates.append(Closeup("cave-in", collapse.warned_at, (0, 0),
                                  end-collapse.warned_at, 1, 5))
    arrival = getattr(match, "hero_arrival", None)
    if arrival is not None:
        tick, team, site, _, _ = arrival
        add("hero-rises", tick, match.forts[site].center, 1.9, 2.65, 4, team)
    for tick, team, site, _ in getattr(match, "last_stands", ()):
        add("last-stand", tick, match.forts[site].center, 2, 2.35, 3, team)
    for rally in match.rallies:
        add("last-stand", rally.tick, match.forts[rally.fort].center, 2, 2.35, 3, rally.team)
    exit_event = getattr(match, "hero_exit", None)
    if exit_event is not None:
        tick, team, point, _ = exit_event
        add("hero-exit", tick, point, 1.6, 2.4, 2, team)

    # Each defeated colony's last capture happened when its last fort fell.
    # On simultaneous losses, use the same first-site ordering as the simulation.
    finals = {}
    for tick, _, defender, site in match.taken:
        if defender in match.fallen and (defender not in finals or tick > finals[defender][0]):
            finals[defender] = tick, site
    for team, (tick, site) in finals.items():
        if match.tick-tick >= FPS:
            add("fort-falls", tick, match.forts[site].center, 1.55, 2.1, 1, team)

    selected = []
    for shot in sorted(candidates, key=lambda s: (-s.priority, s.tick, s.kind)):
        if all(shot.tick >= prior.tick+prior.duration+GAP
               or prior.tick >= shot.tick+shot.duration+GAP for prior in selected):
            selected.append(shot)
    return tuple(sorted(selected, key=lambda s: s.tick))


def active_closeup(shots, tick):
    return next((shot for shot in shots if shot.tick <= tick < shot.tick+shot.duration), None)
