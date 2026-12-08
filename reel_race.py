"""A seeded Ant-Sim match with variable arenas and monotonic delivery scores."""

from collections import deque
from dataclasses import dataclass
import math
import random

import numpy as np

from ant import SoldierAnt, WorkerAnt
from map_gen import (
    can_place_structure, carve_path, flood_fill_iterative, generate_cave_map, place_structure,
)
from pheromones import diffuse_pheromones_cpu
from reel_layout import CENTER, HEIGHT, WIDTH, make_layout
from reel_roster import make_roster
from reel_timing import FPS

SPEED = 5.0
MAX_POPULATION = 100
DELIVERY_FLASH = 22
CAPTURE_FLASH = FPS
LOSS_FLASH = FPS // 2


@dataclass(frozen=True)
class Capture:
    tick: int
    striker: tuple[float, float]
    victim: tuple[float, float]
    attacker_team: int
    victim_team: int


class Race:
    def __init__(self, seed, layout="auto"):
        random.seed(seed)
        self.teams = make_roster(seed)
        self.cave = generate_cave_map(WIDTH, HEIGHT, fill_prob=0.44)
        self.nests = []
        self.food = []
        self.ants = []
        self.scores = [0] * len(self.teams)
        self.maps = [np.zeros((HEIGHT, WIDTH), dtype=np.float32) for _ in self.teams]
        self.last_delivery = [-DELIVERY_FLASH] * len(self.teams)
        self.delivery_batch = [0] * len(self.teams)
        self.tick = 0
        self.capture_marks = deque()
        self.last_loss = [-LOSS_FLASH] * len(self.teams)
        self.event = None
        self.lead_changes = 0
        self.previous_leader = None
        self.layout, starts, deposits = make_layout(seed, layout)
        motherlode = self.layout == "motherlode"
        for i, (team, (x, y)) in enumerate(zip(self.teams, starts)):
            position = (x, y) if motherlode else self._site(x, y, 3)
            place_structure(self.cave, *position, 3, 2)
            self.nests.append({
                "id": i, "position": position, "size": 3, "color": team.color,
                "resources_returned": 0, "ants_captured": 0, "ants": [],
                "parameters": {"sensor_angle": 55, "sensor_distance": 2.75,
                               "deposit_amount": 44, "can_steal": True,
                               "resources_stolen": 0},
            })
        for x, y, size, value in deposits:
            self._add_food(x, y, size, value, exact=motherlode)
        if motherlode:
            # Give every starting nest an open approach to the only resource.
            cx, cy = CENTER
            for nest in self.nests:
                x, y = nest["position"]
                for offset in (-1, 0, 1):
                    carve_path(self.cave, (x + 1, y + 1 + offset), (cx, cy + offset))
        else:
            self._connect_sites()
        self.rivals = [[n for n in self.nests if n is not nest] for nest in self.nests]
        for colony in self.nests:
            for i in range(16):
                self._spawn(colony, soldier=i >= 12)

    def _site(self, x, y, size):
        options = [(px, py) for py in range(3, HEIGHT - size - 2)
                   for px in range(3, WIDTH - size - 2)
                   if can_place_structure(self.cave, px, py, size)]
        if not options:
            raise RuntimeError("No place for a nest or ore deposit in this cave")
        return min(options, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2)

    def _connect_sites(self):
        """Make nests and ore mutually reachable without flattening the cave."""
        base_x, base_y = self.nests[0]["position"]
        for site in self.nests[1:] + self.food:
            x, y = site["position"]
            reached = [row[:] for row in self.cave]
            flood_fill_iterative(reached, base_x, base_y, (0, 2, 3), -1)
            if reached[y][x] != -1:
                carve_path(self.cave, (x, y), (base_x, base_y))

    def _add_food(self, x, y, size, value, *, exact=False):
        position = (x, y) if exact else self._site(x, y, size)
        place_structure(self.cave, *position, size, 3)
        self.food.append({"position": position, "size": size,
                          "value": value, "initial": value})

    def _spawn(self, colony, *, soldier):
        x, y = colony["position"]
        angle = random.uniform(0, 360)
        if self.layout == "motherlode" and self.tick == 0:
            cx, cy = CENTER
            facing = math.degrees(math.atan2(cy - y - 1.5, cx - x - 1.5))
            angle = facing + (angle / 6 - 30)
        args = (x + 1.5, y + 1.5, angle)
        if soldier:
            ant = SoldierAnt(*args, colony=colony, speed=SPEED, ants=self.ants,
                             on_capture=self._record_capture)
        else:
            ant = WorkerAnt(*args, colony=colony, speed=SPEED)
            if self.layout == "motherlode":
                ant.sensor_distance = 6.0
        self.ants.append(ant)
        colony["ants"].append(ant)

    def _record_capture(self, soldier, victim):
        attacker_id, victim_id = soldier.colony["id"], victim.colony["id"]
        self.capture_marks.append(Capture(
            self.tick, (soldier.x, soldier.y), (victim.x, victim.y), attacker_id, victim_id))
        self.last_loss[victim_id] = self.tick

    def population(self, team):
        return len(self.nests[team]["ants"])

    def recent_loss(self, team):
        return self.tick - self.last_loss[team] < LOSS_FLASH

    def leaders(self):
        best = max(self.scores)
        return tuple(i for i, score in enumerate(self.scores) if score == best)

    def lead_margin(self):
        """Unique leader's advantage over second place, or zero for a tie."""
        first, second, *_ = sorted(self.scores, reverse=True)
        return first - second

    def delivery_flash(self, team):
        age = self.tick - self.last_delivery[team]
        return (self.delivery_batch[team], age) if age < DELIVERY_FLASH else (0, age)

    def step(self):
        self.tick += 1
        while self.capture_marks and self.tick - self.capture_marks[0].tick >= CAPTURE_FLASH:
            self.capture_marks.popleft()
        old_combat = [c["ants_captured"] for c in self.nests]
        old_thefts = [c["parameters"]["resources_stolen"] for c in self.nests]
        for ant in tuple(self.ants):
            if ant not in self.ants:  # A soldier may capture an ant before its turn.
                continue
            nest = ant.colony
            i = nest["id"]
            before = nest["resources_returned"]
            ant.update(self.cave, self.maps[i], self.food, self.rivals[i])
            if isinstance(ant, WorkerAnt) and nest["resources_returned"] > before:
                # Captured ants give the nest a growth bonus, but not a Reel point.
                # Raided food counts when a worker carries it home.
                self.scores[i] += 1
                if self.tick - self.last_delivery[i] >= 9:
                    self.delivery_batch[i] = 0
                self.delivery_batch[i] += 1
                self.last_delivery[i] = self.tick

        for i, nest in enumerate(self.nests):
            while nest["resources_returned"] >= 5 and len(nest["ants"]) < MAX_POPULATION:
                nest["resources_returned"] -= 5
                self._spawn(nest, soldier=random.random() >= .76)
            np.maximum(diffuse_pheromones_cpu(self.maps[i], .032) - 1.0, 0, out=self.maps[i])

        leaders = self.leaders()
        if len(leaders) == 1 and leaders[0] != self.previous_leader:
            if self.previous_leader is not None:
                self.lead_changes += 1
            self.previous_leader = leaders[0]
            self.event = (self.tick, "TAKES THE LEAD", leaders[0])
        elif self.event is None or self.tick - self.event[0] >= 30:
            for i, nest in enumerate(self.nests):
                if nest["ants_captured"] > old_combat[i]:
                    self.event = (self.tick, "RIVAL CAPTURED", i)
                    break
                if nest["parameters"]["resources_stolen"] > old_thefts[i]:
                    self.event = (self.tick, "RAID", i)
                    break
