"""Experimental local inhibition of a colony's unsafe pheromone routes."""

from collections import deque
from math import hypot

from reel_timing import FPS

LOSS_WINDOW = 4*FPS
SUPPRESSION = 4*FPS
RADIUS = 2.8
TRAIL_MIN = 7.
TRAIL_CAP = 1.


class TrailDanger:
    """Two nearby combat losses quiet an established route for four seconds.

    It changes only that colony's scent map. Returning carriers still head to
    their original home, scouts still use the existing exploration, and no
    new random draws, wall changes, or worker speed changes are introduced.
    """
    def __init__(self):
        self.recent = [deque() for _ in range(4)]
        self.zones = [{} for _ in range(4)]
        self.hotspots = [[] for _ in range(4)]
        self.activations = []

    @staticmethod
    def cells(world, grid, x, y):
        for ty in range(max(0,int(y)-3),min(grid.shape[0],int(y)+4)):
            for tx in range(max(0,int(x)-3),min(grid.shape[1],int(x)+4)):
                if (hypot(tx+.5-x,ty+.5-y)<=RADIUS and
                        world.open(tx+.5,ty+.5) and world.clear(x,y,tx+.5,ty+.5)):
                    yield ty,tx

    def loss(self, race, team, x, y):
        tick = race.tick
        recent = self.recent[team]
        while recent and tick-recent[0][0] > LOSS_WINDOW:
            recent.popleft()
        nearby = next(((xx,yy) for _,xx,yy in reversed(recent)
                       if hypot(x-xx,y-yy) <= RADIUS and race.map.clear(x,y,xx,yy)),None)
        recent.append((tick,x,y))
        if nearby is None:
            return
        self.hotspots[team][:] = [(end,xx,yy) for end,xx,yy in self.hotspots[team] if end>tick]
        if any(hypot(x-xx,y-yy)<=RADIUS for _,xx,yy in self.hotspots[team]):
            return
        grid = race.maps[team]
        tiles = tuple(self.cells(race.map,grid,x,y))
        if not any(grid[ty,tx] >= TRAIL_MIN for ty,tx in tiles):
            return
        end = tick+SUPPRESSION
        for tile in tiles:
            self.zones[team][tile] = end
        self.hotspots[team].append((end,x,y))
        self.activations.append((tick,team,x,y))

    def hush(self, race):
        for team,zone in enumerate(self.zones):
            if not zone:
                continue
            grid = race.maps[team]
            for (y,x),end in tuple(zone.items()):
                if race.tick >= end:
                    del zone[y,x]
                elif grid[y,x] > TRAIL_CAP:
                    grid[y,x] = TRAIL_CAP
