"""Ore Siege: each delivered shard creates exactly one attacking warrior."""

from collections import Counter
from dataclasses import dataclass, field
from math import cos, hypot, pi, sin
from random import Random

from reel_timing import FPS
from reel_war import MIN_STARTING_ANTS, SPAWN_FLASH, War, WarAnt

WORKERS = 4
ORE_PER_VEIN = 24
VEIN_REST = 5 * FPS
MINE_TICKS = FPS
DELIVERY_PULSE = 16


@dataclass(eq=False)
class Forager(WarAnt):
    worker: bool = field(default=True, init=False)
    cargo: bool = False
    site: int | None = None
    dig_ticks: int = 0


class OreSiege(War):
    ore_siege = True

    def __init__(self, seed, *, fortress_layout="auto"):
        super().__init__(seed, starting_ants=MIN_STARTING_ANTS, rally=False, strategies=False,
                         tunnels=False, lifesteal=.25, fortress_layout=fortress_layout)
        # Reuse the cave and home forts. No free warriors from camps,
        # regular reinforcements, or Last Stand in this mode.
        self.forts[:] = self.forts[:len(self.teams)]
        self.ants.clear()
        self.economy_rng = Random(f"ant-arena/ore-siege/v1/{seed}")
        self.food = self._place_veins()
        self.ore_delivered = [0] * len(self.teams)
        self.last_ore = [-DELIVERY_PULSE] * len(self.teams)
        self.births = []
        for team in self.leaders():
            for slot in range(WORKERS):
                self._spawn_worker(team, team, phase=slot * 2*pi / WORKERS)

    def warriors(self, team):
        return sum(a.colony["id"] == team and not a.worker for a in self.ants)

    def _place_veins(self):
        cells = sorted(self.map._routes_to(self.centers[0]))
        chosen = []
        for home in self.centers:
            available = [(x, y) for x, y in cells
                         if 5.5 <= hypot(x+.5-home[0], y+.5-home[1]) <= 10
                         and all(hypot(x+.5-hx, y+.5-hy) >= 5 for hx, hy in self.centers)
                         and all(hypot(x-px, y-py) >= 5 for px, py in chosen)]
            # These sites are in the same connected component as the forts.
            if not available:
                available = [(x, y) for x, y in cells if (x, y) not in chosen and
                             all(hypot(x+.5-hx, y+.5-hy) >= 4 for hx, hy in self.centers)]
            options = sorted(available, key=lambda p: self.map.path_length(p, home))
            chosen.append(self.economy_rng.choice(options[:8]))
        return [{"position": p, "size": 1, "value": ORE_PER_VEIN, "initial": ORE_PER_VEIN,
                 "restocks_at": None} for p in chosen]

    @staticmethod
    def _ore_point(vein):
        x, y = vein["position"]
        return x+.5, y+.5

    def _spawn_worker(self, team, fort, *, phase):
        x, y = self.forts[fort].center
        self.ants.append(Forager(x+1.2*cos(phase), y+1.2*sin(phase), self.nests[team],
                                False, phase, self.economy_rng.uniform(.135, .18), 0,
                                hp=3))

    def _home(self, ant):
        x, y = ant.x, ant.y
        team = ant.colony["id"]
        forts = [i for i, f in enumerate(self.forts) if f.owner == team]
        if len(forts) == 1:
            return forts[0]
        return min(forts, key=lambda i: self.map.path_length((int(x), int(y)), self.forts[i].center))

    def _destination(self, ant):
        if ant.cargo:
            return self.forts[self._home(ant)].center
        if ant.site is None or not self.food[ant.site]["value"]:
            cell = int(ant.x), int(ant.y)
            ant.site = min((i for i, d in enumerate(self.food) if d["value"]),
                           key=lambda i: self.map.path_length(cell, self.food[i]["position"]),
                           default=None)
            ant.dig_ticks = 0
        if ant.site is None:
            return self.forts[self._home(ant)].center
        x, y = self._ore_point(self.food[ant.site])
        return x+.22*cos(ant.angle), y+.22*sin(ant.angle)

    def _movement(self, ant, positions, duel=False):
        if not ant.worker:
            return super()._movement(ant, positions, duel)
        x, y = positions[ant]
        # Worker destinations depend only on previously known ownership/ore.
        gx, gy = self._destination(ant)
        tx, ty = self.map.waypoint(x, y, gx, gy)
        dx, dy = tx-x, ty-y
        pace = ant.speed / max(.35, hypot(dx, dy))
        point = self.map.slide(x, y, x + pace*dx + ant.recoil_x, y + pace*dy + ant.recoil_y)
        ant.recoil_x *= .42
        ant.recoil_y *= .42
        return point

    def _deliver(self, ant, fort_index):
        team = ant.colony["id"]
        fort = self.forts[fort_index]
        if not ant.cargo or fort.owner != team:
            return False
        ant.cargo, ant.site = False, None
        self.ore_delivered[team] += 1
        self.last_ore[team] = self.tick
        self._spawn(fort_index, guard=False)
        if fort.spawned_at != self.tick:
            fort.spawned_count = 0
        fort.spawned_at = self.tick
        fort.spawned_count += 1
        self.births.append((self.tick, team, fort_index))
        return True

    def _spawn_reinforcements(self):
        """The only warrior source is a successful delivery by a live worker."""
        for vein in self.food:
            if vein["restocks_at"] is not None and self.tick >= vein["restocks_at"]:
                vein["value"], vein["restocks_at"] = vein["initial"], None
        workers = [a for a in self.ants if a.worker]
        counts = Counter(a.colony["id"] for a in workers)
        for ant in workers:
            if ant.cargo:
                index = self._home(ant)
                hx, hy = self.forts[index].center
                if hypot(ant.x-hx, ant.y-hy) <= 1.25:
                    self._deliver(ant, index)
            elif ant.site is not None:
                vein = self.food[ant.site]
                x, y = self._ore_point(vein)
                if vein["value"] and hypot(ant.x-x, ant.y-y) <= .65:
                    ant.dig_ticks += 1
                    if ant.dig_ticks >= MINE_TICKS:
                        vein["value"] -= 1
                        ant.cargo, ant.dig_ticks = True, 0
                        if not vein["value"]:
                            vein["restocks_at"] = self.tick+VEIN_REST
                else:
                    ant.dig_ticks = 0
        # If a raiding party kills the whole mining crew, re-seed one
        # worker at a surviving fort. No free fighters or ore are awarded.
        if self.tick % (4*FPS) == 0:
            for team in self.leaders():
                if not counts[team]:
                    home = next(i for i, fort in enumerate(self.forts) if fort.owner == team)
                    self._spawn_worker(team, home, phase=self.economy_rng.random()*2*pi)
