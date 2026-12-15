"""A rare cave breach that opens a real shortcut between existing corridors."""

from dataclasses import dataclass
from random import Random

from reel_timing import FPS
from reel_war_map import BOTTOM, LEFT, RIGHT, TOP

CRACK_TICKS = FPS
DUST_TICKS = FPS


@dataclass
class Tunnel:
    mouths: tuple[tuple[int, int], tuple[int, int]]
    rock: tuple[tuple[int, int], ...]
    warned_at: int
    opened_at: int | None = None


def scheduled_breach(seed):
    rng = Random(f"ant-arena/war/breach/v1/{seed}")
    return rng.randint(11, 19) * FPS if rng.random() < .30 else None


def _walls(cave):
    """Find short, two-wide rock seals with usable floor at both ends."""
    for y in range(TOP + 3, BOTTOM - 3):
        for x in range(LEFT + 3, RIGHT - 3):
            if not cave.open(x+.5, y+.5):
                continue
            for dx, dy in ((1, 0), (0, 1)):
                def lane(step, side=0):
                    return x+step*dx+side*dy, y+step*dy+side*dx

                def open_cell(cell):
                    a, b = cell
                    return cave.open(a+.5, b+.5)

                # Stop at the first floor on the other side rather than
                # tunneling through multiple unrelated wall segments.
                exit_step = next((s for s in range(1, 7) if open_cell(lane(s))), None)
                if exit_step is None or exit_step < 3:
                    continue
                if not open_cell(lane(0, 1)) or not open_cell(lane(exit_step, 1)):
                    continue
                wall = tuple(lane(s, side) for s in range(1, exit_step)
                             for side in (0, 1) if not open_cell(lane(s, side)))
                if len(wall) >= exit_step and all(LEFT <= a <= RIGHT and TOP <= b <= BOTTOM
                                                  for a, b in wall):
                    yield (lane(0), lane(exit_step)), wall


def choose_tunnel(cave, trips, tick):
    """Prefer a breach that materially shortens an ongoing route to a fort."""
    routes = [(origin, goal, cave.path_length(origin, goal))
              for origin, goal in trips if origin != goal]
    best = None
    best_score = 0
    for (a, b), rock in _walls(cave):
        gap = abs(a[0]-b[0]) + abs(a[1]-b[1])
        if cave.path_length(a, b) < gap + 9:
            continue
        score = 0
        for mouth, far in ((a, b), (b, a)):
            for origin, goal, old in routes:
                if abs(origin[0]-mouth[0]) + abs(origin[1]-mouth[1]) > 10:
                    continue
                if abs(goal[0]-far[0]) + abs(goal[1]-far[1]) > 18:
                    continue
                into = cave.path_length(origin, mouth)
                out = cave.path_length(far, goal)
                saving = old - into - gap - out
                if into <= 13 and saving >= 5:
                    score += min(20, saving) / (2 + into)
        if score > best_score:
            best_score = score
            best = Tunnel((a, b), rock, tick)
    return best
