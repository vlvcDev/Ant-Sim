"""Ant Arena's seeded, resource-free Last Nest Standing mode."""

from collections import deque
from dataclasses import dataclass
from math import cos, hypot, pi, sin
from random import Random

from reel_layout import HEIGHT, WIDTH
from reel_race import CAPTURE_FLASH, Capture, LOSS_FLASH
from reel_roster import make_roster
from reel_timing import FPS

HOLD_TICKS = 3 * FPS
RING_RADIUS = 3.8
STARTING_ANTS = 14
GUARDS = 4
STARTS = ((16, 37), (38, 37), (16, 59), (38, 59))
MAX_HP = 4
HIT_FLASH = 8
HEALTH_VISIBLE = 34


def bound(x, y):
    return min(45.5, max(8.5, x)), min(66.5, max(29.5, y))


@dataclass(eq=False)
class WarAnt:
    x: float
    y: float
    colony: dict
    guard: bool
    angle: float
    speed: float
    ready: int
    hp: int = MAX_HP
    hit_at: int = -HEALTH_VISIBLE
    recoil_x: float = 0
    recoil_y: float = 0


@dataclass(frozen=True)
class Hit:
    tick: int
    contact: tuple[float, float]
    displaced: tuple[float, float]
    team: int


@dataclass
class Siege:
    owner: int | None = None
    ticks: int = 0
    contested: bool = False

    def update(self, occupants, defender):
        self.contested = len(occupants) > 1
        attacker = next(iter(occupants)) if len(occupants) == 1 and defender not in occupants else None
        if attacker is None:
            self.owner, self.ticks = None, 0
        else:
            self.ticks = self.ticks + 1 if self.owner == attacker else 1
            self.owner = attacker
        return self.owner if self.ticks >= HOLD_TICKS else None


class War:
    layout = "war"

    def __init__(self, seed):
        self.rng = Random(f"ant-arena/war/v1/{seed}")
        self.teams = make_roster(seed)
        self.food = ()
        self.maps = ()
        self.tick = 0
        self.scores = [0] * len(self.teams)
        self.capture_marks = deque()
        self.hit_marks = deque()
        self.first_hit = None
        self.knockback_breaks = []
        self.duel_at = None
        self.last_loss = [-LOSS_FLASH] * len(self.teams)
        self.sieges = [Siege() for _ in self.teams]
        self.fallen = set()
        self.taken = []
        self.ants = []
        # A wide arena keeps the four fronts visible at phone size. Outside
        # the battle floor, broken edges give it the look of a carved cave.
        self.cave = [[1] * WIDTH for _ in range(HEIGHT)]
        for y in range(17, 81):
            fringe = 9 if not 26 <= y <= 70 else 0
            l, r = 5 + fringe + self.rng.randrange(3), 49 - fringe - self.rng.randrange(3)
            for x in range(l, r):
                self.cave[y][x] = 0
        positions = list(STARTS)
        self.rng.shuffle(positions)
        self.centers = tuple(positions)
        self.nests = [{"id": i, "position": (x - 1, y - 1), "size": 2,
                       "color": team.color}
                      for i, ((x, y), team) in enumerate(zip(self.centers, self.teams))]
        for team, (x, y) in enumerate(self.centers):
            phase = self.rng.random() * 2 * pi
            for unit in range(STARTING_ANTS):
                guard = unit < GUARDS
                a = phase + 2 * pi * unit / (GUARDS if guard else STARTING_ANTS - GUARDS)
                r = 1.35 if guard else 2.9
                self.ants.append(WarAnt(x + r*cos(a), y + r*sin(a), self.nests[team], guard,
                                        a, self.rng.uniform(.14, .215), self.rng.randrange(14)))
        self.targets = {}
        self._choose_targets()

    @property
    def finished(self):
        return len(self.leaders()) <= 1

    def leaders(self):
        return tuple(i for i in range(len(self.teams)) if i not in self.fallen)

    def population(self, team):
        return sum(ant.colony["id"] == team for ant in self.ants)

    def recent_loss(self, team):
        return self.tick - self.last_loss[team] < LOSS_FLASH

    def delivery_flash(self, team):
        return 0, 0

    def _choose_targets(self):
        alive = self.leaders()
        for team in alive:
            if self.targets.get(team) in alive:
                continue
            x, y = self.centers[team]
            # Teams commit to a target until it falls. Distance is only a
            # preference: sometimes two teams converge on the same nest.
            options = [other for other in alive if other != team]
            if options:
                self.targets[team] = min(options, key=lambda other: hypot(
                    x-self.centers[other][0], y-self.centers[other][1]) + self.rng.uniform(0, 17))

    def _movement(self, ant, positions, duel=False):
        x, y = positions[ant]
        team = ant.colony["id"]
        hx, hy = self.centers[team]
        enemies = [(hypot(x-ex, y-ey), enemy)
                   for enemy, (ex, ey) in positions.items()
                   if enemy.colony is not ant.colony
                   and (not ant.guard or hypot(ex-hx, ey-hy) <= RING_RADIUS + .65)]
        near, rival = min(enemies, default=(float("inf"), None), key=lambda e: e[0])
        pursuit = 4.4
        if duel and not ant.guard:
            gx, gy = self.centers[self.targets[team]]
            # In a final duel, raiders don't peel off to chase stragglers.
            # They still fight at contact and clear defenders at the ring.
            pursuit = 3.3 if hypot(x-gx, y-gy) <= RING_RADIUS + 1 else 1.05
        if near < pursuit:
            tx, ty = positions[rival]
        elif ant.guard:
            tx, ty = hx + 1.6*cos(ant.angle), hy + 1.6*sin(ant.angle)
        else:
            tx, ty = self.centers[self.targets[team]]
            tx, ty = tx + 1.65*cos(ant.angle), ty + 1.65*sin(ant.angle)
        dx, dy = tx-x, ty-y
        distance = hypot(dx, dy)
        scale = 1 / max(distance, .55)
        vx, vy = dx * scale, dy * scale
        # Keep units readable as individuals instead of a single stacked dot.
        for ally, (ox, oy) in positions.items():
            if ally is ant or ally.colony is not ant.colony:
                continue
            d = hypot(x-ox, y-oy)
            if 0 < d < .95:
                vx += (x-ox) / d * (.95-d)
                vy += (y-oy) / d * (.95-d)
        pace = ant.speed * (1.16 if duel and not ant.guard else 1) / max(1, hypot(vx, vy))
        position = bound(x + vx*pace + ant.recoil_x, y + vy*pace + ant.recoil_y)
        ant.recoil_x *= .42
        ant.recoil_y *= .42
        return position

    def _fight(self):
        strikes = {}
        for ant in self.ants:
            if self.tick < ant.ready:
                continue
            reach = [(hypot(ant.x-enemy.x, ant.y-enemy.y), enemy)
                     for enemy in self.ants if ant.colony is not enemy.colony]
            near, rival = min(reach, default=(float("inf"), None), key=lambda hit: hit[0])
            if near <= .9:
                strikes.setdefault(rival, []).append(ant)
                ant.ready = self.tick + self.rng.randrange(10, 17)
        if strikes and self.first_hit is None:
            self.first_hit = self.tick
        dead = set()
        # Resolve simultaneous hits from the contact positions, not from
        # iteratively displaced positions.
        positions = {ant: (ant.x, ant.y) for ant in self.ants}
        for victim, attackers in strikes.items():
            victim.hp -= len(attackers)
            victim.hit_at = self.tick
            x, y = positions[victim]
            attacker = attackers[-1]
            ax, ay = positions[attacker]
            i, j = attacker.colony["id"], victim.colony["id"]
            if victim.hp <= 0:
                dead.add(victim)
                self.capture_marks.append(Capture(self.tick, (ax, ay), (x, y), i, j))
                self.last_loss[j] = self.tick
            else:
                distance = hypot(x-ax, y-ay)
                dx, dy = ((x-ax)/distance, (y-ay)/distance) if distance else (cos(victim.angle), sin(victim.angle))
                victim.x, victim.y = bound(x + .83*dx, y + .83*dy)
                victim.recoil_x, victim.recoil_y = .24*dx, .24*dy
                self.hit_marks.append(Hit(self.tick, (x, y), (victim.x, victim.y), j))
        self.ants[:] = [ant for ant in self.ants if ant not in dead]

    def _sieges(self):
        completed = []
        for team in self.leaders():
            x, y = self.centers[team]
            occupants = {a.colony["id"] for a in self.ants
                         if hypot(a.x-x, a.y-y) <= RING_RADIUS}
            siege = self.sieges[team]
            previous_attacker, previous_hold = siege.owner, siege.ticks
            winner = siege.update(occupants, team)
            if previous_hold >= FPS and previous_attacker not in occupants and any(
                h.tick == self.tick and h.team == previous_attacker
                and hypot(h.contact[0]-x, h.contact[1]-y) <= RING_RADIUS
                and hypot(h.displaced[0]-x, h.displaced[1]-y) > RING_RADIUS
                for h in reversed(self.hit_marks)
            ):
                self.knockback_breaks.append((self.tick, team, previous_hold))
            if winner is not None:
                completed.append((team, winner))
        # Apply same-tick results together rather than favoring roster order.
        for defender, winner in completed:
            self.fallen.add(defender)
            self.scores[winner] += 1
            self.taken.append((self.tick, winner, defender))
        if completed:
            self.ants[:] = [ant for ant in self.ants if ant.colony["id"] not in self.fallen]
            self._choose_targets()
            if len(self.leaders()) == 2 and self.duel_at is None:
                self.duel_at = self.tick

    def step(self):
        self.tick += 1
        while self.capture_marks and self.tick - self.capture_marks[0].tick >= CAPTURE_FLASH:
            self.capture_marks.popleft()
        while self.hit_marks and self.tick - self.hit_marks[0].tick >= HIT_FLASH:
            self.hit_marks.popleft()
        if self.finished:
            return
        positions = {a: (a.x, a.y) for a in self.ants}
        duel = len(self.leaders()) == 2
        for ant in self.ants:
            ant.x, ant.y = self._movement(ant, positions, duel)
        self._fight()
        self._sieges()
