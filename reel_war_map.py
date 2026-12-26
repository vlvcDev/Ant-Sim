"""Seeded cave geometry and wall-aware motion for Ant War."""

from collections import deque
from functools import lru_cache, cached_property
from math import ceil, hypot
from random import Random

from map_gen import generate_cave_map
from reel_layout import HEIGHT, WIDTH
from reel_cave_layouts import CAVE_LAYOUTS, build_layout

LEFT, RIGHT, TOP, BOTTOM = 1, WIDTH - 2, 20, HEIGHT - 4
FORTRESS_CLEAR = 5.05
CAMP_CLEAR = 3.6
INFINITY = float("inf")
FORTRESS_LAYOUTS = ("compact", "wide", "staggered")


def _fortress_anchors(rng, style):
    if style == "wide":
        # Pull both pairs toward the outside edges and opposite ends.
        return [(x + rng.randint(-3, 3), y + rng.randint(-3, 3))
                for x, y in ((10, 28), (43, 29), (11, 80), (43, 81))]
    if style == "staggered":
        # Four separate levels, not two horizontal rows.
        flip = rng.randrange(2)
        tiers = ((13, 27), (40, 44), (13, 63), (40, 82))
        return [((WIDTH-x if flip else x) + rng.randint(-4, 4), y + rng.randint(-2, 2))
                for x, y in tiers]

    # Two silhouettes, with noticeably different placements within each.
    if rng.randrange(2):
        anchors = ((14, 33), (39, 33), (14, 67), (39, 67))
    else:
        anchors = ((27, 29), (12, 49), (42, 49), (27, 72))
    return [(x + rng.randint(-5, 5), y + rng.randint(-4, 4)) for x, y in anchors]


def _camp_anchors(rng):
    return [(rng.randint(a, b), rng.randint(c, d))
            for a, b, c, d in ((12, 23, 40, 59), (32, 43, 40, 59),
                               (19, 35, 32, 40), (19, 35, 58, 69),
                               (23, 31, 44, 55))]


@lru_cache(maxsize=16)
def _disk_offsets(radius):
    n = ceil(radius)
    return tuple((col, row) for row in range(-n, n) for col in range(-n, n)
                 if (col+.5)**2 + (row+.5)**2 <= radius**2)


def _disk(x, y, radius):
    for col, row in _disk_offsets(radius):
        yield x+col, y+row


class WarMap:
    def __init__(self, seed, fortress_layout="auto", *, cave_layout="classic"):
        if cave_layout not in CAVE_LAYOUTS:
            raise ValueError(f"Unknown cave layout: {cave_layout!r}")
        if cave_layout != "classic" and fortress_layout != "auto":
            raise ValueError("Experimental caves use their own fortress anchors.")
        if fortress_layout == "auto":
            fortress_layout = Random(f"ant-arena/war/fort-layout/v1/{seed}").choice(FORTRESS_LAYOUTS)
        elif fortress_layout not in FORTRESS_LAYOUTS:
            raise ValueError(f"Unknown fortress layout: {fortress_layout!r}")
        self.fortress_layout = fortress_layout
        self.elevation_seed = seed
        rng = Random(f"ant-arena/war-cave/v3/{seed}")
        self.revision = 0
        self.routes = {}
        self.distances = {}
        self.route_index = None
        if cave_layout != "classic":
            self.fortress_layout = cave_layout
            design_rng = Random(f"ant-arena/cave-layout/{cave_layout}/v1/{seed}")
            self.tiles, forts, camps = build_layout(
                cave_layout, WIDTH, HEIGHT, (LEFT, RIGHT, TOP, BOTTOM), design_rng)
            self.starts, self.camp_centers = tuple(forts), tuple(camps)
            floor = {(x,y) for y in range(TOP,BOTTOM+1) for x in range(LEFT,RIGHT+1)
                     if not self.tiles[y][x]}
            reachable = self._largest_component(floor)
            if not set(self.starts+self.camp_centers) <= reachable:
                raise ValueError(f"Disconnected {cave_layout} sites on seed {seed}")
            for y in range(TOP, BOTTOM+1):
                for x in range(LEFT, RIGHT+1):
                    if (x,y) not in reachable:
                        self.tiles[y][x] = 1
            return
        anchor_sets = (_fortress_anchors(rng, fortress_layout), _camp_anchors(rng))
        tries = 0
        while True:
            tries += 1
            if tries % 12 == 0 and fortress_layout != "compact":
                anchor_sets = (_fortress_anchors(rng, fortress_layout), _camp_anchors(rng))
            # Same cellular cave generator as the ore battles. Use a private
            # RNG so War still has no effect on the ore simulation's RNG.
            tiles = generate_cave_map(WIDTH, HEIGHT, rng.uniform(.418, .456), rng=rng)
            self.tiles = tiles
            floor = {(x, y) for y in range(TOP, BOTTOM + 1)
                     for x in range(LEFT, RIGHT + 1) if not tiles[y][x]}
            reachable = self._largest_component(floor)
            coverage = len(reachable) / ((RIGHT - LEFT + 1) * (BOTTOM - TOP + 1))
            if not .68 <= coverage <= .9:
                continue
            if self._place_sites(reachable, *anchor_sets):
                break

        # Drop disconnected pockets in the play area. Geometry behind the HUD
        # is still rendered, like Ore mode, but ants don't route through it.
        for y in range(TOP, BOTTOM + 1):
            for x in range(LEFT, RIGHT + 1):
                if (x, y) not in reachable:
                    tiles[y][x] = 1
        for centers, radius in ((self.starts, FORTRESS_CLEAR),
                                (self.camp_centers, CAMP_CLEAR)):
            for x, y in centers:
                for col, row in _disk(x, y, radius):
                    tiles[row][col] = 0

    @cached_property
    def floor_elevation(self):
        from reel_cave_elevation import cave_elevation
        return cave_elevation(self.tiles,self.elevation_seed)

    @staticmethod
    def _largest_component(floor):
        largest = set()
        while floor:
            first = floor.pop()
            component, todo = {first}, deque([first])
            while todo:
                x, y = todo.popleft()
                for cell in ((x-1, y), (x+1, y), (x, y-1), (x, y+1)):
                    if cell in floor:
                        floor.remove(cell)
                        component.add(cell)
                        todo.append(cell)
            if len(component) > len(largest):
                largest = component
        return largest

    def _place_sites(self, floor, fortress_anchors, camp_anchors):
        chosen = []
        def place(anchor, radius, is_fortress):
            ax, ay = anchor
            pad = ceil(radius)
            sites = ((x, y) for y in range(max(TOP + pad, ay-8), min(BOTTOM - pad, ay+8) + 1)
                     for x in range(max(LEFT + pad, ax-8), min(RIGHT - pad, ax+8) + 1)
                     if (x, y) in floor)
            # Favor usable floor near the anchor over cutting geometric rooms
            # into rock; keep enough room that neighboring captures don't overlap.
            scored = []
            offsets = _disk_offsets(radius)
            for x, y in sites:
                if any(hypot(x-u, y-v) < (17 if is_fortress else 8.6 if home else 7.8)
                       for u, v, home in chosen):
                    continue
                limit = int(len(offsets) * .30)
                missing = 0
                for dx, dy in offsets:
                    if (x+dx, y+dy) not in floor:
                        missing += 1
                        if missing > limit:
                            break
                if missing <= limit:
                    scored.append(((x-ax)**2 + (y-ay)**2 + missing * 2, y, x))
            if not scored:
                return False
            _, y, x = min(scored)
            chosen.append((x, y, is_fortress))
            return True

        if (not all(place(p, FORTRESS_CLEAR, True) for p in fortress_anchors)
                or not all(place(p, CAMP_CLEAR, False) for p in camp_anchors)):
            return False
        starts = tuple((x, y) for x, y, _ in chosen[:4])
        xs, ys = zip(*starts)
        if self.fortress_layout == "wide" and (max(xs)-min(xs) < 29 or max(ys)-min(ys) < 46):
            return False
        if self.fortress_layout == "staggered":
            levels = sorted(ys)
            if max(ys)-min(ys) < 49 or min(b-a for a, b in zip(levels, levels[1:])) < 11:
                return False
        self.starts = starts
        self.camp_centers = tuple((x, y) for x, y, _ in chosen[4:])
        return True

    def open(self, x, y):
        return (LEFT <= x < RIGHT + 1 and TOP <= y < BOTTOM + 1
                and self.tiles[int(y)][int(x)] == 0)

    def clear(self, x, y, tx, ty):
        steps = max(1, ceil(hypot(tx-x, ty-y)*3))
        dx, dy = (tx-x)/steps, (ty-y)/steps
        opened = self.open
        for i in range(1, steps+1):
            if not opened(x+dx*i, y+dy*i):
                return False
        return True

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
        if goal not in self.routes and self.route_index is not None:
            route = self.route_index.for_goal(goal)
            if route is not None:
                self.routes[goal], self.distances[goal] = route.as_dicts()
        if goal not in self.routes:
            next_cell = {goal: goal}
            distance = {goal: 0}
            pending = deque([goal])
            while pending:
                x, y = pending.popleft()
                depth = distance[x, y] + 1
                for nx, ny in ((x+1,y), (x,y+1), (x-1,y), (x,y-1)):
                    if (nx, ny) not in next_cell and self.open(nx+.5, ny+.5):
                        next_cell[nx, ny] = (x, y)
                        distance[nx, ny] = depth
                        pending.append((nx, ny))
            self.routes[goal] = next_cell
            self.distances[goal] = distance
        return self.routes[goal]

    def _freeze_elevation(self):
        # Art may request the bed at frame zero. Headless preplay must
        # preserve that same bed before any later obstacle changes.
        if hasattr(self,"elevation_seed"):
            _=self.floor_elevation

    def open_tunnel(self, rock):
        self._freeze_elevation()
        for x, y in rock:
            self.tiles[y][x] = 0
        # Every old distance field may include the sealed wall.
        self.clear_routes()

    def close_tunnel(self, floor):
        self._freeze_elevation()
        for x, y in floor:
            self.tiles[y][x] = 1
        self.clear_routes()

    def clear_routes(self):
        self.revision += 1
        self.routes.clear()
        self.distances.clear()

    def path(self, start, goal):
        """Return the walkable route between two fortress centers."""
        parent = self._routes_to(goal)
        if start not in parent:
            return ()
        route = [start]
        while route[-1] != goal:
            route.append(parent[route[-1]])
        return tuple(route)

    def path_length(self, start, goal):
        if self.route_index is not None:
            route = self.route_index.for_goal(goal)
            if route is not None:
                return route.distance(start)
        if goal not in self.routes:
            self._routes_to(goal)
        return self.distances[goal].get(start, INFINITY)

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
