"""Seeded cave geometry and wall-aware motion for Ant War."""

from collections import deque
from math import ceil, hypot
from random import Random

from reel_layout import HEIGHT, WIDTH

STARTS = ((16, 37), (38, 37), (16, 59), (38, 59))
CAMP_CENTERS = ((27, 34), (41, 48), (27, 62), (13, 48), (27, 48))
# The nine gameplay sites fit between the reel's top and bottom overlays.
LEFT, RIGHT, TOP, BOTTOM = 2, WIDTH - 3, 27, 69
SITES = STARTS + CAMP_CENTERS
# Clockwise nest-to-camp connections, plus spine and cross-cut candidates.
RIM = ((0, 4), (4, 1), (1, 5), (5, 3),
       (3, 6), (6, 2), (2, 7), (7, 0))
SPOKES = ((4, 8), (5, 8), (6, 8), (7, 8))
CUTS = ((0, 8), (1, 8), (2, 8), (3, 8),
        (0, 1), (2, 3), (0, 2), (1, 3))
# Each family favors different edges, room sizes, and tunnel shapes.
FAMILIES = {
    "Warren":   ((1.0, 1.3, 1.5), (1.45, 2.0),  (3.7, 4.8),  (3.3, 5.0), 2),
    "Rift":     ((1.6, .55, 1.6),  (1.75, 2.35), (4.2, 5.5),  (1.2, 2.7), 3),
    "Vaults":   ((.65, 1.65, 1.1), (2.1, 2.8),  (5.4, 7.0),  (2.4, 4.3), 4),
}


def _connections(rng, groups, weights, loops):
    candidates = [(rng.uniform(.35, 1.65) * weight, a, b)
                  for group, weight in zip(groups, weights)
                  for a, b in group]
    parent = list(range(len(SITES)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    selected, spare = [], []
    for _, a, b in sorted(candidates):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
            selected.append((a, b))
        else:
            spare.append((a, b))
    # A tree guarantees reachability; the extras give alternate approaches.
    return selected + spare[:loops]


class WarMap:
    def __init__(self, seed):
        rng = Random(f"ant-arena/war-cave/v2/{seed}")
        self.family = rng.choice(tuple(FAMILIES))
        weights, width, room, curve, loops = FAMILIES[self.family]
        # Swap the preferred direction of the Rift so it doesn't always run vertically.
        if self.family == "Rift":
            axis = rng.choice((0, 1))
            # Favor opposite outer camp-to-center spokes along the chosen axis.
            preferred = (RIM, tuple(edge for edge in SPOKES
                                    if SITES[edge[0]][axis] == SITES[8][axis]),
                         CUTS + tuple(edge for edge in SPOKES
                                      if SITES[edge[0]][axis] != SITES[8][axis]))
        else:
            preferred = (RIM, SPOKES, CUTS)
        self.tiles = [[1] * WIDTH for _ in range(HEIGHT)]
        self.routes = {}

        # Keep each site usable, then grow off-center lobes into the rock.
        for i, (x, y) in enumerate(SITES):
            r = 5.05 if i < len(STARTS) else 3.6
            self._carve(x, y, r, r)
            dx, dy = rng.uniform(-2.8, 2.8), rng.uniform(-2.8, 2.8)
            rx, ry = rng.uniform(*room), rng.uniform(*room)
            self._carve(x + dx, y + dy, rx, ry, rng)

        for a, b in _connections(rng, preferred, weights, loops):
            x, y = SITES[a]
            tx, ty = SITES[b]
            dx, dy = tx - x, ty - y
            length = hypot(dx, dy)
            bend = rng.choice((-1, 1)) * rng.uniform(*curve)
            points = [(x, y), (x + dx*.44 - dy/length*bend,
                              y + dy*.44 + dx/length*bend), (tx, ty)]
            radius = rng.uniform(*width)
            for (px, py), (qx, qy) in zip(points, points[1:]):
                steps = ceil(hypot(qx-px, qy-py) * 2)
                for k in range(steps + 1):
                    t = k/steps
                    self._carve(px + (qx-px)*t, py + (qy-py)*t, radius, radius)

        # In rough edges a floor tile can touch the cave only at a corner.
        # Close those pixels since a four-way route can't use them.
        connected = self._routes_to(STARTS[0])
        for y in range(TOP, BOTTOM + 1):
            for x in range(LEFT, RIGHT + 1):
                if (x, y) not in connected:
                    self.tiles[y][x] = 1

    def _carve(self, x, y, rx, ry, rng=None):
        for row in range(max(TOP, int(y-ry-1)), min(BOTTOM, ceil(y+ry+1)) + 1):
            for col in range(max(LEFT, int(x-rx-1)), min(RIGHT, ceil(x+rx+1)) + 1):
                edge = rng.uniform(.86, 1.15) if rng else 1
                if ((col+.5-x)/rx)**2 + ((row+.5-y)/ry)**2 <= edge:
                    self.tiles[row][col] = 0

    def open(self, x, y):
        return (LEFT <= x < RIGHT + 1 and TOP <= y < BOTTOM + 1
                and self.tiles[int(y)][int(x)] == 0)

    def clear(self, x, y, tx, ty):
        steps = max(1, ceil(hypot(tx-x, ty-y)*3))
        dx, dy = (tx-x)/steps, (ty-y)/steps
        return all(self.open(x+dx*i, y+dy*i) for i in range(1, steps+1))

    def slide(self, x, y, tx, ty):
        if self.clear(x, y, tx, ty):
            return tx, ty
        if self.clear(x, y, tx, y):
            return tx, y
        if self.clear(x, y, x, ty):
            return x, ty
        return x, y

    def shove(self, x, y, dx, dy):
        # Stop at the first wall; don't tunnel through a thin tile.
        for amount in (1, .75, .5, .25):
            tx, ty = x+dx*amount, y+dy*amount
            if self.clear(x, y, tx, ty):
                return tx, ty
        return x, y

    def _routes_to(self, goal):
        if goal not in self.routes:
            next_cell = {goal: goal}
            pending = deque([goal])
            while pending:
                x, y = pending.popleft()
                for nx, ny in ((x+1,y), (x,y+1), (x-1,y), (x,y-1)):
                    if (nx, ny) not in next_cell and self.open(nx+.5, ny+.5):
                        next_cell[nx, ny] = (x, y)
                        pending.append((nx, ny))
            self.routes[goal] = next_cell
        return self.routes[goal]

    def waypoint(self, x, y, tx, ty):
        if self.clear(x, y, tx, ty):
            return tx, ty
        parent = self._routes_to((int(tx), int(ty)))
        own = int(x), int(y)
        nx, ny = parent.get(own, own)
        if (nx, ny) == own:
            return nx+.5, ny+.5
        point = nx+.5, ny+.5
        return point if self.clear(x, y, *point) else (own[0]+.5, own[1]+.5)
