"""Reserve time for overlapping commentary cues without changing game events."""
from dataclasses import dataclass

from reel_event_camera import CAVE_RELEASE
from reel_timing import FPS
from reel_war import OVERTIME_TICK

TRUCE_LABEL_FRAMES = 2*FPS
CUE_BREATH = FPS//5


@dataclass(frozen=True)
class TrucePresentation:
    start: int | None = None
    end: int | None = None


def _first_gap(earliest, limit, busy):
    start = earliest
    for a, b in busy:
        if start+TRUCE_LABEL_FRAMES <= a:
            break
        if start < b and start+TRUCE_LABEL_FRAMES > a:
            start = b
    return start if start+TRUCE_LABEL_FRAMES <= limit else None


def schedule_truce(match, closeups):
    """Keep label, fort pulse, and chime together in the next open edit beat."""
    truce = getattr(match, "truce", None)
    if truce is None:
        return TrucePresentation()
    # Real action is never moved. Reserve the cave-in, camera shots and
    # high-priority physical event headlines before placing the truce.
    busy = [(shot.tick, shot.tick+shot.duration+CUE_BREATH) for shot in closeups]
    cave = getattr(match, "cave_in", None)
    if cave is not None:
        end = match.tick if cave.fell_at is None else cave.fell_at+CAVE_RELEASE
        busy.append((cave.warned_at, end+CUE_BREATH))
    for event in (getattr(match, "hero_arrival", None), getattr(match, "hero_exit", None),
                  *getattr(match, "last_stands", ())):
        if event is not None:
            busy.append((event[0], event[0]+2*FPS+CUE_BREATH))
    busy.extend((event.tick, event.tick + 2*FPS+CUE_BREATH)
                for event in getattr(match, "trapped_nests", ()))
    if match.tick > OVERTIME_TICK:
        busy.append((OVERTIME_TICK+1, OVERTIME_TICK+2*FPS+1+CUE_BREATH))
    busy.sort()

    # Never announce a truce that has already ended or outlasts the match.
    ended = match.truce_ended
    start = _first_gap(truce.tick, ended if ended is not None else match.tick, busy)
    if start is None:
        return TrucePresentation()
    end = _first_gap(ended, match.tick, busy) if ended is not None else None
    return TrucePresentation(start, end)
