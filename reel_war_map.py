"""Seeded cave geometry and wall-aware motion for Ant War."""

from collections import deque
from math import ceil, hypot
from random import Random

from reel_layout import HEIGHT, WIDTH

STARTS = ((16, 37), (38, 37), (16, 59), (38, 59))
CAMP_CENTERS = ((27, 34), (41, 48), (27, 62), (13, 48), (27, 48))
X_MIN, X_MAX, Y_MIN, Y_MAX = 8.5, 45.5, 28.5, 67.5


class WarMap:
    def __init__(self, seed):
        rng = Random(f"ant-arena/war-cave/v1/{seed}")
        self.tiles = [[1] * WIDTH for _ in range(HEIGHT)]
        self.routes = {}
        for y in range(15, 83):
            fringe = min(8, max(0, 28-y, y-68))
            left, right = 4 + fringe + rng.randrange(3), 50 - fringe - rng.randrange(3)
            self.tiles[y][left:right] = [0] * (right-left)

        # Separate adjacent lanes with rough stone islands. Each island is
        # surrounded by several possible routes, not a single choke point.
        for cx, cy, w, h in ((27, 40, 3, 3), (21, 48, 3, 3), (33, 48, 3, 3),
                             (27, 56, 3, 3), (9, 33, 3, 2), (44, 65, 3, 2),
                             (9, 61, 3, 2), (45, 34, 2, 2)):
            for y in range(cy-h, cy+h+1):
                for x in range(cx-w, cx+w+1):
                    if abs(x-cx)/w + abs(y-cy)/h < rng.uniform(1.04, 1.55):
                        self.tiles[y][x] = 1

        # All capture circles and rally spots must be on open floor.
        for points, radius in ((STARTS, 5.05), (CAMP_CENTERS, 3.5)):
            for cx, cy in points:
                for y in range(cy-5, cy+6):
                    for x in range(cx-5, cx+6):
                        if hypot(x+.5-cx, y+.5-cy) <= radius:
                            self.tiles[y][x] = 0

    def open(self, x, y):
        return (X_MIN <= x <= X_MAX and Y_MIN <= y <= Y_MAX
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
