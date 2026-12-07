"""A seeded Ant-Sim match with a fixed arena and monotonic delivery scores."""

import random

import numpy as np

from ant import SoldierAnt, WorkerAnt
from map_gen import can_place_structure, ensure_connectivity, generate_cave_map, place_structure
from pheromones import diffuse_pheromones_cpu

WIDTH, HEIGHT = 54, 96
TEAMS = (
    ("CYAN", (63, 235, 249)),
    ("CORAL", (255, 106, 108)),
    ("GOLD", (255, 218, 90)),
    ("VIOLET", (195, 160, 255)),
)
SPEED = 5.0
MAX_POPULATION = 100
DELIVERY_FLASH = 22


class Race:
    def __init__(self, seed):
        random.seed(seed)
        self.cave = generate_cave_map(WIDTH, HEIGHT, fill_prob=0.44)
        self.nests = []
        self.food = []
        self.ants = []
        self.scores = [0] * len(TEAMS)
        self.maps = [np.zeros((HEIGHT, WIDTH), dtype=np.float32) for _ in TEAMS]
        self.last_delivery = [-DELIVERY_FLASH] * len(TEAMS)
        self.delivery_batch = [0] * len(TEAMS)
        self.tick = 0
        self.event = None
        self.lead_changes = 0
        self.previous_leader = None
        corners = [(10, 23), (42, 23), (10, 73), (42, 73)]
        for i, ((_, color), (x, y)) in enumerate(zip(TEAMS, corners)):
            position = self._site(x, y, 3)
            place_structure(self.cave, *position, 3, 2)
            self.nests.append({
                "id": i, "position": position, "size": 3, "color": color,
                "resources_returned": 0, "ants_captured": 0, "ants": [],
                "parameters": {"sensor_angle": 55, "sensor_distance": 2.75,
                               "deposit_amount": 44, "can_steal": True,
                               "resources_stolen": 0},
            })
        for x, y in corners:
            self._add_food(x + (5 if x < WIDTH / 2 else -5), y, 2, 35)
        # Keep nests and their closest ore away from the overlay areas.
        for x, y in [(23, 24), (28, 36), (12, 39), (43, 43), (22, 49),
                     (32, 57), (19, 73), (34, 75), (26, 82)]:
            self._add_food(x, y, 3, 48)
        ensure_connectivity(self.cave, self.nests, self.food)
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

    def _add_food(self, x, y, size, value):
        position = self._site(x, y, size)
        place_structure(self.cave, *position, size, 3)
        self.food.append({"position": position, "size": size,
                          "value": value, "initial": value})

    def _spawn(self, colony, *, soldier):
        x, y = colony["position"]
        args = (x + 1.5, y + 1.5, random.uniform(0, 360))
        if soldier:
            ant = SoldierAnt(*args, colony=colony, speed=SPEED, ants=self.ants)
        else:
            ant = WorkerAnt(*args, colony=colony, speed=SPEED)
        self.ants.append(ant)
        colony["ants"].append(ant)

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
